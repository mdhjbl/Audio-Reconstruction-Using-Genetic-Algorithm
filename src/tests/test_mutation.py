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
    target_mfcc,
    population_size=50
)

ga.initialize_population()

ga.evaluate_population()

parent1 = ga.tournament_selection()
parent2 = ga.tournament_selection()

child = ga.crossover(
    parent1,
    parent2
)

before = child.genes.copy()

ga.mutate(
    child,
    mutation_rate=0.05
)

difference = (
    before != child.genes
).sum()

print(
    "Changed Genes:",
    difference
)

print(
    child.genes.shape
)