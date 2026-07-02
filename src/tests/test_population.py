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
    population_size=50
)

ga.initialize_population()

ga.evaluate_population()

best = ga.get_best_individual()

print(
    "Best Fitness:",
    best.fitness
)

print(
    "Genes Shape:",
    best.genes.shape
)