from audio_utils import (
    load_audio,
    extract_mfcc
)

audio, sr = load_audio(
    "../data/original.wav"
)

mfcc = extract_mfcc(
    audio,
    sr
)

print("Shape:", mfcc.shape)

print("Min:", mfcc.min())
print("Max:", mfcc.max())
print("Mean:", mfcc.mean())