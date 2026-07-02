from audio_utils import (
    load_audio,
    extract_mel_spectrogram
)

from genetic_algorithm import GeneticAlgorithm


audio, sr = load_audio(
    "../data/original.wav"
)

target_mel = extract_mel_spectrogram(
    audio,
    sr
)

print(
    "Target Shape:",
    target_mel.shape
)

ga = GeneticAlgorithm(
    target_mel=target_mel,
    population_size=50,
    generations=100
)

best = ga.evolve()

print()

print(
    "Final Fitness:",
    best.fitness
)

print(
    "Genes Shape:",
    best.genes.shape
)