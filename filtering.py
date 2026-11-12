import librosa
import librosa.display
import matplotlib.pyplot as plt

# Load audio
y, sr = librosa.load('sample1.wav')

# Create a figure with two plots
plt.figure(figsize=(12, 8))

# 1. Plot the waveform
plt.subplot(2, 1, 1)
librosa.display.waveshow(y, sr=sr, alpha=0.7)
plt.title('Audio Waveform')
plt.xlabel('Time (seconds)')
plt.ylabel('Amplitude')

# 2. Plot the spectrogram
plt.subplot(2, 1, 2)
# Compute the spectrogram
D = librosa.amplitude_to_db(librosa.stft(y), ref=np.max)
librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='log')
plt.colorbar(format='%+2.0f dB')
plt.title('Spectrogram (Frequency over Time)')

plt.tight_layout()
plt.savefig('audio_visualization.png')
plt.show()