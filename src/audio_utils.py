# This library is for working with audio (loading, extracting features, reconstructing, etc.)
import librosa

# This library is for saving audio files.
import soundfile as sf

# This library is for playing audio.
import sounddevice as sd


# Load an audio file from disk.
def load_audio(path):  # Path of the target audio file.

    # librosa loads the audio file and returns:
    # audio -> array of audio samples
    # sr -> sample rate (number of samples per second)
    audio, sr = librosa.load(
        path,
        sr=22050,   # Convert the audio to 22050 samples per second.
        mono=True   # Convert stereo audio to a single channel (mono).
    )

    return audio, sr


# Extract MFCC (Mel-Frequency Cepstral Coefficients) from the audio.
def extract_mfcc(
        audio,      # Audio samples.
        sr,         # Sample rate.
        n_mfcc=20   # Number of MFCC coefficients (20 features for each time frame).
):

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=n_mfcc
    )

    return mfcc


# Convert the MFCC matrix back to an audio signal.
def mfcc_to_audio(
        mfcc,   # MFCC matrix.
        sr      
):

    audio = librosa.feature.inverse.mfcc_to_audio(
        mfcc,
        sr=sr
    )

    return audio


# Save the generated audio to a file.
def save_audio(
        audio,  
        sr,     
        path    # Output file path.
):

    sf.write(
        path,
        audio,
        sr
    )


# Play the audio through the speakers.
def play_audio(
        audio,  
        sr      
):

    # Start playing the audio.
    sd.play(
        audio,
        sr
    )

    # Wait until the audio finishes playing.
    sd.wait()