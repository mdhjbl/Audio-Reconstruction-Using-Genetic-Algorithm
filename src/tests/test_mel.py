from audio_utils import (
    load_audio,
    extract_mel_spectrogram,
    mel_to_audio,
    save_audio
)

audio, sr = load_audio(
    "../data/original.wav"
)

mel = extract_mel_spectrogram(
    audio,
    sr
)

print("Mel Shape:", mel.shape)

reconstructed = mel_to_audio(
    mel,
    sr
)

save_audio(
    reconstructed,
    sr,
    "../outputs/reconstructed.wav"
)

print("Audio Saved!")