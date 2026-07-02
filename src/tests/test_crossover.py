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

print("Parent 1 Shape:")
print(parent1.genes.shape)

print("Parent 2 Shape:")
print(parent2.genes.shape)

print("Child Shape:")
print(child.genes.shape)