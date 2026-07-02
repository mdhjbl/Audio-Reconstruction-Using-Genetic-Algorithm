from audio_utils import (
    load_audio,
    extract_mel_spectrogram
)

audio, sr = load_audio(
    "../data/original.wav"
)

mel = extract_mel_spectrogram(
    audio,
    sr
)

print("Min:", mel.min())
print("Max:", mel.max())
print("Mean:", mel.mean())