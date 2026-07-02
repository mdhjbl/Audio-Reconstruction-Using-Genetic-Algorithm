from audio_utils import load_audio
from audio_utils import extract_mfcc

from genetic_algorithm import GeneticAlgorithm


audio, sr = load_audio(
    "../data/original.wav"
)

target_mfcc = extract_mfcc(
    audio,
    sr
)

ga = GeneticAlgorithm(
    target_mfcc=target_mfcc,
    population_size=50,
    generations=100
)

best = ga.evolve()

print("\nFinished")

print(
    "Final Fitness:",
    best.fitness
)

print(
    "Genes Shape:",
    best.genes.shape
)