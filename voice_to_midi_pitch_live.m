function voice_to_midi_pitch_live()
%VOICE_TO_MIDI_PITCH_LIVE Real-time monophonic pitch detection from a microphone.
%
% Pipeline:
%   microphone -> low-order Butterworth bandpass (causal SOS filtering)
%   -> YIN -> causal Hampel filter (rolling window, in cents)
%   -> hysteresis pitch/voicing state machine -> quantization -> MIDI
%
% Displays three live panels:
%   1) Spectrogram of the bandpass-filtered microphone signal
%   2) Raw YIN f0 estimates
%   3) Final f0 after Hampel + hysteresis
%
% Stop by closing the figure or pressing Ctrl+C in the Command Window.
%
% Requirements:
%   - Audio Toolbox: audioDeviceReader
%   - Signal Processing Toolbox: butter and zp2sos
%
% The values in the USER SETTINGS section are starting points for voice.
% Tune the passband and f0 limits for the source you want to track.

%% USER SETTINGS
note_prev = NaN;

Fs                  = 48000;       % Microphone sample rate (Hz)
blockSize           = 720;         % Samples acquired per device read
bandHz              = [70 1000];   % Butterworth passband (Hz)
butterPrototypeN    = 1;           % Bandpass order is 2*N (here: 2nd order)

frameLength         = 2048;        % YIN/STFT analysis frame
hopSamples          = 480;         % 10 ms update interval
nfftSpec            = 4096;        % Zero-padded FFT for display spectrogram
minF0               = 70;          % Lowest pitch to search (Hz)
maxF0               = 1000;        % Highest pitch to search (Hz)
yinThreshold        = 0.15;        % Classic YIN cumulative-mean threshold
yinConfidenceFloor  = 0.35;        % Reject weak YIN candidates before Hampel

historySeconds      = 6;           % Rolling plot duration
plotEveryBlocks     = 6;           % Refresh figures every N device reads

% Causal Hampel filter. Values are stored in cents = 1200*log2(f/1 Hz).
hampelWindowFrames  = 6;           % Includes current frame; ~70 ms at 10 ms hop
hampelSigma         = 3.0;
hampelFloorCents    = 80;          % Prevents zero-MAD from rejecting every change

% Hysteresis / note-transition settings.
voiceOnConfidence   = 0.80;        % Enter voiced state above this confidence
voiceOffConfidence  = 0.65;        % Leave voiced state below this confidence
voiceOnFrames       = 2;           % Consecutive frames to begin voicing
voiceOffFrames      = 3;           % Consecutive frames to end voicing
pitchSwitchCents    = 90;          % Candidate must move this far from current pitch ref
switchConfirmFrames = 3;           % Consecutive consistent frames to accept a change
switchToleranceCents= 55;          % Maximum spread allowed within switch confirmation

% midi settings for audio output
% using midi channel 2
midiDeviceName = "";

%% Validate settings
assert(Fs > 2*bandHz(2), 'Sample rate must be greater than twice the upper band edge.');
assert(minF0 > 0 && maxF0 > minF0, 'Require 0 < minF0 < maxF0.');
assert(frameLength > ceil(Fs/minF0)+2, ...
    'frameLength is too short for the selected minimum pitch.');
assert(hopSamples > 0 && hopSamples <= frameLength, ...
    'Require 0 < hopSamples <= frameLength.');

%% Design the bandpass as second-order sections (numerically robust)
% butter(N, ..., 'bandpass') produces a filter of order 2*N.
[z,p,k] = butter(butterPrototypeN, bandHz/(Fs/2), 'bandpass');
[sos, filterGain] = zp2sos(z,p,k);
ziSOS = zeros(size(sos,1),2);

%% Open microphone input
reader = audioDeviceReader( ...
    'SampleRate', Fs, ...
    'SamplesPerFrame', blockSize, ...
    'NumChannels', 1);
setup(reader);  % Keep one-time initialization out of the streaming loop
readerCleanup = onCleanup(@() safeRelease(reader)); %#ok<NASGU>

%% Open MIDI output for audio
%using midi channel 2

if strlength(string(midiDeviceName)) == 0
    info = mididevinfo;
    
    if isempty(info.output)
        error('no midi output devices found')
    end

    midiDeviceName = string(info.output(1).Name);
    fprintf('Using MIDI output: %s\n', midiDeviceName);

end

midiDev = mididevice("Output", midiDeviceName);
% Output corresponding MIDI note
midiCleanup = onCleanup(@() midiAllNotesOff(midiDev, 2)); %#ok<NASGU>

%% Analysis state
sampleBuffer = zeros(0,1);
frameStartSample = 0;

% Circular spectrogram history
freqAxis = (0:nfftSpec/2)' * (Fs/nfftSpec);
numFreqBins = numel(freqAxis);
maxSpecColumns = ceil(historySeconds*Fs/hopSamples) + 2;
specRing = nan(numFreqBins,maxSpecColumns);
specTimeRing = nan(1,maxSpecColumns);
specWrite = 0;
numSpecStored = 0;

% Rolling pitch histories (trimmed to historySeconds during plotting)
pitchTimes = zeros(0,1);
yinHistory = zeros(0,1);
hysteresisHistory = zeros(0,1);
midiHistory = zeros(0,1);

% Causal Hampel history, in cents
hampelHistory = nan(0,1);

% Hysteresis state
hState.active = false;
hState.pitchReferenceCents = NaN;
hState.outputCents = NaN;
hState.pendingCents = NaN;
hState.pendingCount = 0;
hState.voicedCount = 0;
hState.unvoicedCount = 0;

% Windows (constructed explicitly so hann() is not needed)
specWindow = 0.5 - 0.5*cos(2*pi*(0:frameLength-1)'/(frameLength-1));

%% Create live plots
fig = figure( ...
    'Name','Live Voice Pitch Detection', ...
    'NumberTitle','off', ...
    'Color','w', ...
    'CloseRequestFcn',@requestStop);
setappdata(fig,'StopRequested',false);

layout = tiledlayout(fig,4,1,'TileSpacing','compact','Padding','compact');

axSpec = nexttile(layout,1);
initialSpec = nan(numFreqBins,2);
hSpec = imagesc(axSpec,[0 0.02],[freqAxis(1) freqAxis(end)],initialSpec);
axis(axSpec,'xy');
ylim(axSpec,[0 min(4000,Fs/2)]);
xlim(axSpec,[0 historySeconds]);
colormap(axSpec,turbo(256));
caxis(axSpec,[-100 0]);
colorbar(axSpec);
title(axSpec,'Bandpass-filtered audio spectrogram');
xlabel(axSpec,'Time (s)');
ylabel(axSpec,'Frequency (Hz)');

axYin = nexttile(layout,2);
hYin = plot(axYin,nan,nan,'-','LineWidth',1.0);
grid(axYin,'on');
set(axYin,'YScale','log');
xlim(axYin,[0 historySeconds]);
ylim(axYin,[minF0 maxF0]);
title(axYin,'Raw YIN pitch estimates');
xlabel(axYin,'Time (s)');
ylabel(axYin,'Estimated f_0 (Hz)');

axFinal = nexttile(layout,3);
hFinal = plot(axFinal,nan,nan,'-','LineWidth',1.4);
grid(axFinal,'on');
set(axFinal,'YScale','log');
xlim(axFinal,[0 historySeconds]);
ylim(axFinal,[minF0 maxF0]);
title(axFinal,'Final pitch after causal Hampel + hysteresis');
xlabel(axFinal,'Time (s)');
ylabel(axFinal,'Estimated f_0 (Hz)');

axMIDI = nexttile(layout,4);
hMIDI = plot(axMIDI,nan,nan,'-','LineWidth',1.4);
grid(axMIDI,'on');
set(axMIDI,'YScale', 'linear');
xlim(axMIDI,[0 historySeconds]);
ylim(axMIDI,[21 108]);
title(axMIDI,'Quantized output');
xlabel(axMIDI,'Time (s)');
ylabel(axMIDI,'MIDI number');

%% Real-time loop
fprintf('Listening at %g Hz. Speak/sing into the selected microphone.\n',Fs);
fprintf('Close the figure or press Ctrl+C to stop.\n');
plotCounter = 0;
totalOverrun = 0;

while isgraphics(fig) && ~getappdata(fig,'StopRequested')
    [audioIn,numOverrun] = reader();
    totalOverrun = totalOverrun + double(numOverrun);
    audioIn = double(audioIn(:,1));

    % Causal Butterworth bandpass, maintaining filter state across blocks.
    filteredBlock = audioIn;
    for section = 1:size(sos,1)
        zi = ziSOS(section,:).';
        [filteredBlock,ziNew] = filter( ...
            sos(section,1:3),sos(section,4:6),filteredBlock,zi);
        ziSOS(section,:) = ziNew(:).';
    end
    filteredBlock = filterGain*filteredBlock;
    sampleBuffer = [sampleBuffer; filteredBlock]; %#ok<AGROW>

    % Process every complete overlapping analysis frame currently available.
    while numel(sampleBuffer) >= frameLength
        frame = sampleBuffer(1:frameLength);

        % STFT column for the first (audio spectrogram) panel.
        X = fft(frame.*specWindow,nfftSpec);
        mag = abs(X(1:nfftSpec/2+1))/(sum(specWindow)/2);
        mag(1) = mag(1)/2;
        mag(end) = mag(end)/2;
        specDb = 20*log10(max(mag,1e-7));

        frameTime = (frameStartSample + (frameLength-1)/2)/Fs;
        specWrite = mod(specWrite,maxSpecColumns)+1;
        specRing(:,specWrite) = specDb;
        specTimeRing(specWrite) = frameTime;
        numSpecStored = min(numSpecStored+1,maxSpecColumns);

        % YIN pitch and periodicity confidence.
        [yinHz,yinConfidence] = yinEstimate( ...
            frame,Fs,minF0,maxF0,yinThreshold);
        if yinConfidence < yinConfidenceFloor || ~isfinite(yinHz)
            yinHzForPlot = NaN;
            yinCandidateHz = NaN;
        else
            yinHzForPlot = yinHz;
            yinCandidateHz = yinHz;
        end

        % Causal Hampel filter, applied to log-frequency (cents). Append a
        % NaN on unvoiced frames so the rolling window remains frame-based.
        if isfinite(yinCandidateHz)
            rawCents = 1200*log2(yinCandidateHz);
        else
            rawCents = NaN;
        end
        [hampelCents,hampelHistory] = causalHampel( ...
            rawCents,hampelHistory,hampelWindowFrames, ...
            hampelSigma,hampelFloorCents);

        % Confidence hysteresis + persistent pitch-change confirmation.
        [finalHz,hState] = pitchHysteresis( ...
            hampelCents,yinConfidence,hState, ...
            voiceOnConfidence,voiceOffConfidence, ...
            voiceOnFrames,voiceOffFrames, ...
            pitchSwitchCents,switchConfirmFrames,switchToleranceCents);

        % Quantize the predicted frequency and send
        note_val = MIDI_quantize(finalHz, hState);
        %MIDI_send(note_val, note_prev, 70);
        MIDI_send(midiDev, note_val, note_prev, 70, 2)
        note_prev = note_val;

        % Send to MIDI
        

        pitchTimes(end+1,1) = frameTime; %#ok<AGROW>
        yinHistory(end+1,1) = yinHzForPlot; %#ok<AGROW>
        hysteresisHistory(end+1,1) = finalHz; %#ok<AGROW>
        midiHistory(end+1,1) = note_val; %#ok<AGROW>

        % Advance by one hop, retaining the overlap for the next YIN frame.
        sampleBuffer(1:hopSamples) = [];
        frameStartSample = frameStartSample + hopSamples;
    end

    plotCounter = plotCounter + 1;
    if plotCounter >= plotEveryBlocks && isgraphics(fig)
        plotCounter = 0;

        % Reorder circular spectrogram storage from oldest to newest.
        if numSpecStored < maxSpecColumns
            specOrder = 1:numSpecStored;
        else
            specOrder = [specWrite+1:maxSpecColumns,1:specWrite];
        end

        if ~isempty(specOrder)
            specData = specRing(:,specOrder);
            specTimes = specTimeRing(specOrder);
            dt = hopSamples/Fs;
            xLeft = specTimes(1)-dt/2;
            xRight = specTimes(end)+dt/2;
            if xRight <= xLeft
                xRight = xLeft+dt;
            end
            set(hSpec,'CData',specData,'XData',[xLeft xRight]);
        end

        % Trim pitch histories to the visible time window.
        if ~isempty(pitchTimes)
            tNow = pitchTimes(end);
            keep = pitchTimes >= max(0,tNow-historySeconds);
            tPlot = pitchTimes(keep);
            yinPlot = yinHistory(keep);
            finalPlot = hysteresisHistory(keep);
            midiPlot = midiHistory(keep);
            set(hYin,'XData',tPlot,'YData',yinPlot);
            set(hFinal,'XData',tPlot,'YData',finalPlot);
            set(hMIDI,'XData',tPlot,'YData',midiPlot);
            leftEdge = max(0,tNow-historySeconds);
            rightEdge = max(historySeconds,tNow);
            xlim(axSpec,[leftEdge rightEdge]);
            xlim(axFinal, [leftEdge rightEdge]);
            xlim(axYin,[leftEdge rightEdge]);
            xlim(axMIDI,[leftEdge rightEdge]);
        end
        drawnow;
    end
end

if isgraphics(fig)
    delete(fig);
end
% Explicitly release the microphone before returning to the MATLAB prompt.
clear readerCleanup;
clear midiCleanup;
fprintf('Stopped. Audio-device overruns reported: %d samples.\n',totalOverrun);
end

%% ------------------------------------------------------------------------
function requestStop(src,~)
% Closing the plot immediately removes the figure so the loop can terminate.
setappdata(src,'StopRequested',true);
delete(src);
end

%% ------------------------------------------------------------------------
function [f0,confidence] = yinEstimate(x,Fs,minF0,maxF0,yinThreshold)
% YIN difference function and cumulative mean normalized difference.
x = double(x(:));
x = x-mean(x);
N = numel(x);

f0 = NaN;
confidence = 0;

if norm(x) < 1e-8
    return;
end

tauMin = max(2,floor(Fs/maxF0));
tauMax = min(N-2,ceil(Fs/minF0));
if tauMax <= tauMin
    return;
end

% Autocorrelation via FFT; zero padding avoids circular correlation.
nfftCorr = 2^nextpow2(2*N-1);
X = fft(x,nfftCorr);
autocorr = real(ifft(X.*conj(X)));

% d(tau) = sum_j (x(j)-x(j+tau))^2, evaluated from prefix sums + autocorrelation.
tauVec = (1:tauMax)';
prefixEnergy = [0;cumsum(x.^2)];
leftEnergy = prefixEnergy(N-tauVec+1);
rightEnergy = prefixEnergy(N+1)-prefixEnergy(tauVec+1);
difference = leftEnergy+rightEnergy-2*autocorr(tauVec+1);
difference = max(difference,0);

% Cumulative mean normalized difference function.
cmndf = ones(tauMax,1);
cmndf = difference.*tauVec ./ max(cumsum(difference),eps);

searchLags = (tauMin:tauMax)';
firstBelow = find(cmndf(searchLags) < yinThreshold,1,'first');
if ~isempty(firstBelow)
    tau = searchLags(firstBelow);
    % Move to the bottom of the first trough.
    while tau < tauMax && cmndf(tau+1) < cmndf(tau)
        tau = tau+1;
    end
else
    % If no trough reaches the classic threshold, use the best available lag;
    % its confidence will determine whether later stages accept it.
    [~,bestIndex] = min(cmndf(searchLags));
    tau = searchLags(bestIndex);
end

% Parabolic interpolation around the selected CMNDF minimum.
tauHat = double(tau);
if tau > 1 && tau < tauMax
    y1 = cmndf(tau-1);
    y2 = cmndf(tau);
    y3 = cmndf(tau+1);
    denominator = y1-2*y2+y3;
    if abs(denominator) > eps
        delta = 0.5*(y1-y3)/denominator;
        tauHat = tau + max(-1,min(1,delta));
    end
end

confidence = max(0,min(1,1-cmndf(tau)));
if tauHat > 0
    candidateHz = Fs/tauHat;
    if candidateHz >= minF0 && candidateHz <= maxF0
        f0 = candidateHz;
    end
end
end

%% ------------------------------------------------------------------------
function [filteredCents,history] = causalHampel( ...
    currentCents,history,windowLength,nSigma,floorCents)
% Causal rolling Hampel filter. History stores RAW observations so a real
% sustained pitch change can eventually replace the old window median.

history = [history(:);currentCents];
if numel(history) > windowLength
    history = history(end-windowLength+1:end);
end

if ~isfinite(currentCents)
    filteredCents = NaN;
    return;
end

valid = history(isfinite(history));
if isempty(valid)
    filteredCents = NaN;
    return;
end

localMedian = median(valid);
localMAD = median(abs(valid-localMedian));
robustSigma = 1.4826*localMAD;
outlierThreshold = max(floorCents,nSigma*robustSigma);

if abs(currentCents-localMedian) > outlierThreshold
    filteredCents = localMedian;
else
    filteredCents = currentCents;
end
end

%% ------------------------------------------------------------------------
function [outHz,state] = pitchHysteresis( ...
    pitchCents,confidence,state,onThreshold,offThreshold, ...
    onFrames,offFrames,switchCents,switchFrames,switchToleranceCents)
% Hysteresis has two parts:
%   1) Different confidence thresholds for entering/leaving voiced state.
%   2) A pitch-change deadband plus consecutive-frame confirmation.

validPitch = isfinite(pitchCents);

if ~state.active
    if validPitch && confidence >= onThreshold
        if state.voicedCount == 0 || ...
                abs(pitchCents-state.pendingCents) > switchToleranceCents
            state.pendingCents = pitchCents;
            state.voicedCount = 1;
        else
            state.voicedCount = state.voicedCount+1;
            state.pendingCents = state.pendingCents + ...
                (pitchCents-state.pendingCents)/state.voicedCount;
        end

        if state.voicedCount >= onFrames
            state.active = true;
            state.pitchReferenceCents = state.pendingCents;
            state.outputCents = state.pendingCents;
            state.pendingCents = NaN;
            state.pendingCount = 0;
            state.unvoicedCount = 0;
        end
    else
        state.voicedCount = 0;
        state.pendingCents = NaN;
    end
else
    if ~validPitch || confidence < offThreshold
        state.unvoicedCount = state.unvoicedCount+1;
        state.pendingCount = 0;
        state.pendingCents = NaN;
        if state.unvoicedCount >= offFrames
            state.active = false;
            state.outputCents = NaN;
            state.pitchReferenceCents = NaN;
            state.voicedCount = 0;
        end
    else
        state.unvoicedCount = 0;
        pitchDelta = pitchCents-state.pitchReferenceCents;

        if abs(pitchDelta) < switchCents
            % Same pitch region: pass the measured contour (including vibrato).
            state.outputCents = pitchCents;
            state.pendingCount = 0;
            state.pendingCents = NaN;
        else
            % A new pitch must remain reasonably consistent for several frames.
            if state.pendingCount == 0 || ...
                    abs(pitchCents-state.pendingCents) > switchToleranceCents
                state.pendingCents = pitchCents;
                state.pendingCount = 1;
            else
                state.pendingCount = state.pendingCount+1;
                state.pendingCents = state.pendingCents + ...
                    (pitchCents-state.pendingCents)/state.pendingCount;
            end

            if state.pendingCount >= switchFrames
                state.pitchReferenceCents = state.pendingCents;
                state.outputCents = state.pendingCents;
                state.pendingCents = NaN;
                state.pendingCount = 0;
            end
            % Until confirmed, hold the last accepted output pitch.
        end
    end
end

if state.active && isfinite(state.outputCents)
    outHz = 2^(state.outputCents/1200);
else
    outHz = NaN;
end
end

%% ------------------------------------------------------------------------
function safeRelease(reader)
% Ensure the audio device is unlocked even if the user interrupts the loop.
try
    release(reader);
catch
    % Ignore cleanup errors (for example, if setup failed before acquisition).
end
end

%% ------------------------------------------------------------------------

function [MIDI_num] = MIDI_quantize(frequency, state)
    if ~state.active
        MIDI_num = NaN; % set to NaN show silence
        return
    end

    %{
    % Global variables
    miditable = readmatrix("note-frequency-chart-A440-all-88.csv");
    midi_freq = miditable(:, 5);
    midi_num = miditable(:, 1);

    i=1;
    while frequency > midi_freq(i)
        i=i+1;
    end
    lower_f = midi_freq(i);
    upper_f = midi_freq(i+1);

    l_diff = frequency-lower_f;
    h_diff = upper_f-frequency;
    if l_diff<h_diff
        MIDI_num = midi_num(i);
        return;
    end
    if l_diff>h_diff
        i = i+1;
        MIDI_num = midi_num(i);
        return;
    end
    %}

    if ~isfinite(frequency) || frequency <= 0
        MIDI_num = NaN;
        return
    end

    MIDI_num = round(69 + 12 * log2(frequency/440));
    MIDI_num = max(0, min(127, MIDI_num));

end

function MIDI_send(dev, midi_num, midi_num_prev, velocity, channel)
    prevOn = ~isnan(midi_num_prev);
    nowOn = ~isnan(midi_num);
    changedNote = (prevOn ~= nowOn) || (prevOn && nowOn && midi_num ~= midi_num_prev);

    if ~changedNote
        return
    end

    if prevOn
        midisend(dev, midimsg('NoteOff', channel, midi_num_prev, 0));
    end

    if nowOn
        midisend(dev, midimsg('NoteOn', channel, midi_num, velocity));
    end

end

%{
function MIDI_send(midi_num, midi_num_prev, velocity)
    if ~isnan(midi_num_prev)
        if isnan(midi_num)
            midimsg('NoteOff', 2, midi_num_prev, 0)
        end
        if midi_num~=midi_num_prev
            midimsg('NoteOn', 2, midi_num, velocity)
        end
    end
end
%}

function midiAllNotesOff(dev, channel)
    try
        midisend(dev, midimsg('ControlChange', channel, 123, 0));
    catch
    end
end
