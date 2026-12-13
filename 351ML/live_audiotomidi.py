"""
This code uses the trained model's outputs and converts them into a MIDI file.
"""
import argparse
import threading
import time
import librosa
import torch
import mido
import sounddevice as sd
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import data_loader.data_loaders as module_data
import model.loss as module_loss
import model.metric as module_metric
import model.model as module_arch
import pretty_midi
from parse_config import ConfigParser
from download import process_single_wav

#weird math to get the dimensions right for the input (7 STFT frames = 2048 + 6*225 samples)
SAMPLE_RATE = 22050
CHUNK_SAMPLES = SAMPLE_RATE // 14
N_FFT = 2048
HOP_LENGTH = 225
STFT_SPAN = N_FFT + 6 * HOP_LENGTH




class LiveAudioBuffer:
    def __init__(self, seconds=1.0, sample_rate=SAMPLE_RATE):
        self.data = np.zeros(int(seconds * sample_rate), dtype=np.float32)
        self.lock = threading.Lock()

    def write(self, samples):
        samples = np.asarray(samples, dtype=np.float32)[-len(self.data):]
        with self.lock:
            self.data = np.roll(self.data, -len(samples))
            self.data[-len(samples):] = samples

    def callback(self, indata, frames, time_info, status):
        self.write(indata[:, 0])

    def latest(self, n_samples):
        with self.lock:
            return self.data[-n_samples:].copy()


def get_live_audio_data(audio_buffer, n_samples=STFT_SPAN):
    #Gets the latest audio input for processing
    return audio_buffer.latest(n_samples)


def process_live_chunk(audio_data):
    #this basically just gets the last 1/14 second of audio and returns 7 STFT frames that
    #matches the shape of the model input
    spectrum = librosa.stft(audio_data, n_fft=N_FFT, hop_length=HOP_LENGTH, center=False)
    db = librosa.amplitude_to_db(np.abs(spectrum), amin=1e-05, ref=1.0)
    return db.astype(np.float32)

def main(config):

    #midi channel stuff
    audio_buffer = LiveAudioBuffer()

    logger = config.get_logger('test')

    # build model architecture
    model = config.init_obj('arch', module_arch)
    logger.info(model)


    logger.info('Loading checkpoint: {} ...'.format(config.resume))
    checkpoint = torch.load(config.resume, weights_only=False)
    state_dict = checkpoint['state_dict']
    if config['n_gpu'] > 1:
        model = torch.nn.DataParallel(model)
    model.load_state_dict(state_dict)

    # prepare model for testing
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()

    input_array = np.full((100, 1, 1025, 7), -100.0, dtype=np.float32)



    last_note = 0
    ongoing_note = False
    note_start = 0
    seconds_per_step = 1/14
    
    with torch.no_grad():
        
        with mido.open_output() as outport, sd.InputStream(
                samplerate=SAMPLE_RATE, channels=1, dtype='float32',
                callback=audio_buffer.callback):
            next_step = time.monotonic()
            ###########display stuff##############
            fig, ax = plt.subplots(figsize=(10, 5))
            img = ax.imshow(
                input_array[:, 0, :, -1].T,          # (1025 freq, 100 time)
                origin="lower", aspect="auto", cmap="magma",
                vmin=-80, vmax=0,                    # dB range
                extent=(-100 / 14, 0, 0, SAMPLE_RATE / 2),
            )
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Frequency (Hz)")
            ax.set_ylim(0, 4000)
            fig.colorbar(img, label="dB")

            def update(_frame):
                nonlocal input_array
                nonlocal model
                nonlocal last_note
                nonlocal ongoing_note
                nonlocal note_start
                nonlocal seconds_per_step
                nonlocal next_step
                live_chunk = process_live_chunk(get_live_audio_data(audio_buffer))
                input_array = np.roll(input_array, -1, axis=0)
                input_array[-1, 0] = live_chunk
                img.set_data(input_array[:, 0, :, -1].T)

                ##########actual voice to midi stuff###########
                next_step += seconds_per_step

                model_input = torch.from_numpy(input_array).unsqueeze(0).to(device)
                output = model(model_input)
                predall = torch.argmax(output, dim=1)
                pred = predall[-1]

                #turn live predictions into live midi outputs
                print(pred)
                if pred.item() != last_note:
                    if ongoing_note:
                        outport.send(mido.Message('note_off', note=last_note))
                        ongoing_note = False
                    if pred.item() != 0:
                        outport.send(mido.Message('note_on', note=pred.item()))
                        ongoing_note = True
                    last_note = pred.item()

                # model inference and MIDI output go here, same as in your current loop
                return (img,)

            anim = animation.FuncAnimation(
                        fig, update, interval=1000 / 14, blit=False, cache_frame_data=False)
             
            #######################################


            plt.show() 

    outport.close()



if __name__ == '__main__':
    args = argparse.ArgumentParser(description='PyTorch Template')
    args.add_argument('-c', '--config', default=None, type=str,
                      help='config file path (default: None)')
    args.add_argument('-r', '--resume', default=None, type=str,
                      help='path to latest checkpoint (default: None)')
    args.add_argument('-d', '--device', default=None, type=str,
                      help='indices of GPUs to enable (default: all)')

    config = ConfigParser.from_args(args)
    main(config)