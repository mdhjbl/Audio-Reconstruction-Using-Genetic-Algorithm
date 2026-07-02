from audio_utils import (
    load_audio,
    extract_mel_spectrogram,
    mel_to_audio,
    save_audio
)

from genetic_algorithm import GeneticAlgorithm


audio, sr = load_audio(
    "../data/original.wav"
)

target_mel = extract_mel_spectrogram(
    audio,
    sr
)

ga = GeneticAlgorithm(
    target_mel=target_mel,
    population_size=50,
    generations=100
)

best = ga.evolve()

best_audio = mel_to_audio(
    best.genes,
    sr
)

save_audio(
    best_audio,
    sr,
    "../outputs/best_generation.wav"
)

print("Saved!")
print("Fitness:", best.fitness)