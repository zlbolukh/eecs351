"""
This download's the dataset and processes the files into tensor arrays

"""


from pathlib import Path #* This class like tells the computer how to look for something, doesn't actually create stuff
import requests #* allows communication with the url
import zipfile
import torch  #* allows opening of the zip file
import librosa
import numpy as np
import pretty_midi
from scipy.ndimage import shift as scipy_shift

#TODO: make the >30 configurable 
#ensure that hop_length, sample rate and such are configurable and the same in both
#process midi and process wav
URL = "https://zenodo.org/records/4916302/files/CSD.zip?download=1"  #*This is the url that j downloads the whole folder I think

data_dir = Path("data") #* points to data folder after 351ML folder

zip_path = data_dir / "CSD.zip" #* puts the zip file into the data folder

#downloads the CSD dataset from the URL and extracts it to the data_dir
def download_csd(data_dir=data_dir, zip_path=zip_path, url=URL):
    data_dir.mkdir(exist_ok=True) #*make data folder if theres not already one.

    if not zip_path.exists():
        print("Downloading ") #* downloading if not alr downloaded

        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()  #* this part i don't rly understand i had chat write it, but the idea is that youre slowing down the download because the zipfile is large and you don't want to overwhelm it:? Idk will learn this part if it doesnt work and is necessary

            with open(zip_path, "wb") as file:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        file.write(chunk) #* actually saves downloads

    print("Extracting CSD...")

    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(data_dir) 

    print("Dataset ready!")

def process_csd(data_dir=data_dir):
    """
    Processes the CSD dataset and saves it as a .pt file for later use.
    This function should be called after the CSD dataset has been downloaded and extracted.
    should use process_csd_wav() and process_csd_midi() and combine them

    """
    wav_data = process_csd_wav(data_dir)
    midi_data = process_csd_midi(data_dir)
    #sometimes the total number of sequences can vary, so if the length vary, remove the last sequence to match

    for i in range(len(wav_data)):
        if len(wav_data[i]) != len(midi_data[i]):
            min_len = min(len(wav_data[i]), len(midi_data[i]))
            wav_data[i] = wav_data[i][:min_len]
            midi_data[i] = midi_data[i][:min_len]

    #flatten the first two dimensions (file and sequence) because the number of sequences per file
    #varies (can only convert lists of equal length to numpy arrays)
    wav_data = [seq for file in wav_data for seq in file]
    midi_data = [seq for file in midi_data for seq in file]

    #apparently converting to np.array first works much faster,
    #it does.
    wav_data = np.array(wav_data, dtype=np.float32)
    midi_data = np.array(midi_data, dtype=np.float32)

    #The data needs to be shape (num_sequences,sequence_length, channels, height, width):
    #the current shape is (num_sequences, sequence_length, height, width)
    #convert to tensor
    wav_data = torch.tensor(wav_data)
    midi_data = torch.tensor(midi_data)

    #add a channel dimension to match the expected shape for a CNN (channels, height, width)
    #so we get (num_sequences, sequence_length, channels, height, width)
    wav_data = wav_data.unsqueeze(2)

    
    print("wav_data shape:", wav_data.shape)
    print("midi_data shape:", midi_data.shape)


    torch.save((wav_data, midi_data), Path(data_dir) / "CSD_dataset.pt")

def process_csd_wav(data_dir=data_dir, sequence_length=100):
    """
    Returns (tensor?) array of STFT data. I don't know what dimensions the dataset needs to be
    so we gotta figure that out
    Should incorporate the code from generate-stfts.py
    
    The dimensions need to be (batch size, sequence_length, channels, height, width):

    batch size is handled elsewhere in the dataloader, we don't need to worry about it
    sequence length is the number of chunks (time steps) in a sequence
    channels is usually set to 3 for images for R + G + B but we only need 1 here (maybe 2 for magnitude+phase later)
    height is the number of frequency bins (should be 1025 if n_fft = 2048)
    width is the number of time frames in a single chunk (time step)

    """
    wav_data = []
    #TODO: read the korean wav files too
    #for subdir in ["english", "korean"]:
    for subdir in ["english"]:
        print("Processing ", subdir, "files:")
        wav_path = Path(data_dir) / f"CSD/{subdir}/wav"
        files = [f.name for f in wav_path.iterdir() if f.glob("*.wav")]
        #sort the files alphabetically to ensure consistent order
        files.sort()
        for filename in files:
            print("Processing wav file:", filename)
            # Load audio
            y, sr = librosa.load(wav_path / filename)

            #generate the spectrogram for the whole file, and divide it into chunks of seconds_per_chunk length, and divide those
            #chunks into sequences of 100 chunks
            #TODO: make these configurable parameters instead of hardcoding them
            n_fft = 2048 #number of samples in a single window
            seconds_per_chunk = 1/14;
            #hop_length = n_fft // 4
            hop_length = 225
            seconds_per_frame = hop_length / sr

            shifts = [-22, -11, 0, 11]
            for shift in shifts:
                y_shifted = librosa.effects.pitch_shift(y, sr=sr, n_steps=shift)
                D_complex = librosa.stft(y_shifted, n_fft = n_fft, hop_length=hop_length)

                #tooo slow
                #D_complex = librosa.cqt(y, sr=sr, hop_length=hop_length, n_bins = 1025, bins_per_octave=125)
                
                #We only need the amplitude data for now, but in the future we could try adding phase data
                amin = 1e-05 #minimum amplitude (so we don't get -inf or NaN and such)
                dbmin = -100.0 #minimum dB value given our amin and ref=1.0
                D = librosa.amplitude_to_db(np.abs(D_complex), amin=amin, ref=1.0)

                D_chunk = []
                columns_per_chunk = int(seconds_per_chunk * sr // hop_length)  # number of columns in D that correspond to 5 seconds

                #each chunk is seconds_per_chunk long, so we need to split the D into chunks of n_fft/4 * seconds_per_chunk seconds, which is 5*sr samples, or 5*sr/hop_length columns in D
                song_sequences = []
                for j in range(0, len(D[0]), columns_per_chunk):
                    if j + columns_per_chunk >= len(D[0]):
                        #fancy math to add minimum db values (dbmin) to the last chunk
                        #so that it is the same size as the other chunks
                        D_chunk.append(np.full((D.shape[0], columns_per_chunk), dbmin))
                        D_chunk[-1][:, :D[:, j:].shape[1]] = D[:, j:]

                    else:
                        D_chunk.append(D[:, j:j+columns_per_chunk])

                    #if D_chunk reaches the sequence length, add it to the data
                    if len(D_chunk) == sequence_length:
                        song_sequences.append(D_chunk)
                        D_chunk = []

                #we've reached the end of the file, so pad the rest of the current sequence with 0
                #we can assume that a very short sequence isn't going to be very useful so I ended it there
                if(len(D_chunk) >= 30):
                    D_chunk.extend([np.full(D_chunk[0].shape, dbmin)] * (sequence_length - len(D_chunk)))
                    song_sequences.append(D_chunk)

                wav_data.append(song_sequences)

    return wav_data


def process_single_wav(file_path, seconds_per_chunk=1/14, sr=22050, sequence_length=100):
    y, sr = librosa.load(file_path, sr=sr)
    n_fft = 2048
    hop_length = 225
    seconds_per_frame = hop_length / sr
    D_complex = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)

    amin = 1e-05
    dbmin = -100.0

    D = librosa.amplitude_to_db(np.abs(D_complex), amin=amin, ref=1.0)

    D_chunk = []
    columns_per_chunk = int(seconds_per_chunk * sr // hop_length)
    song_sequences = []
    for j in range(0, len(D[0]), columns_per_chunk):
        if j + columns_per_chunk >= len(D[0]):
            D_chunk.append(np.full((D.shape[0], columns_per_chunk), dbmin))
            D_chunk[-1][:, :D[:, j:].shape[1]] = D[:, j:]
        else:
            D_chunk.append(D[:, j:j+columns_per_chunk])

        if len(D_chunk) == sequence_length:
            song_sequences.append(D_chunk)
            D_chunk = []

    if(len(D_chunk) >= 30):
        D_chunk.extend([np.full(D_chunk[0].shape, dbmin)] * (sequence_length - len(D_chunk)))
        song_sequences.append(D_chunk)

    return song_sequences


def process_csd_midi(data_dir=data_dir):
    """
    Returns matching array of midi data (1 label per STFT data point).
    Will likely be a 1 hot vector of length 128 (number of midi notes) for each STFT data point.
    something something else for velocity
    Look into https://craffel.github.io/pretty-midi/ which we'll probably use.
    We're in luck because pretty-midi's get_piano_roll() function does almost exactly what we need.
    """
    midi_data = []
    #adding korean and english now
    #for subdir in ["english", "korean"]:
    for subdir in ["english"]:
        midi_path = Path(data_dir) / f"CSD/{subdir}/mid"
        #TODO: make this a configurable parameter
        seconds_per_chunk = 1/14
        sr = 22050
        frames_per_chunk = sr / 225
        hop_length = 225
        # hop length of 225 and frames per chunk of 7 would mean seconds per chunk is 1/14 or 14 chunks per second
        frames_per_chunk = int(seconds_per_chunk * sr // hop_length)
        seconds_per_chunk_actual = frames_per_chunk * hop_length / sr
        midi_files = list(midi_path.glob("*.mid"))
        midi_files.sort()
        shifts = [-22, -11, 0, 11]
        for midi_file in midi_files:
            
            pm = pretty_midi.PrettyMIDI(str(midi_file))
            piano_roll2 = pm.get_piano_roll(fs=1./seconds_per_chunk_actual)
            for shift in shifts:
                #shift padding with 0s
                piano_roll = scipy_shift(piano_roll2, shift=(shift, 0), cval=0)

                #convert each empty column (all zeros) to a [1 0 0 ...] vector
                zero_cols = np.all(piano_roll == 0, axis=0)
                piano_roll[0, zero_cols] = 100.

                #separate the piano roll into sequences of 100 samples
                song_data = []
                for i in range(0, piano_roll.shape[1], 100):
                    
                    #transpose to get it into shape (time frame, notes) instead of (notes, time)
                    #to match the shape of the wav data (time frame, frequency data)
                    chunk = np.transpose(np.array(piano_roll[:, i:i+100]))
                    if chunk.shape[0] == 100:
                        song_data.append(chunk)
                    elif (chunk.shape[0] > 30):
                        #pad the chunk with zeros to make it 100 samples long
                        padded_chunk = np.pad(chunk, ((0, 100 - chunk.shape[0]), (0, 0)), mode='constant')
                        song_data.append(padded_chunk)

                #add the sequences of each song to the midi_data
                midi_data.append(song_data)

    return midi_data
    
if __name__ == "__main__":
    """
    for testing
    """
    #download_csd()
    #process_csd_midi()
    #process_csd_wav()
    process_csd()