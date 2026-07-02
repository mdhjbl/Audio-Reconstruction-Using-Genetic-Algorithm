# this library is used for generating random numbers and selecting random individuals
# (we use it for Tournament Selection)
import random

# we use it to create random matrices and perform matrix operations
# like addition multiplication and other mathematical calculations
import numpy as np

# importing the Chromosome class and the fitness function from other files
from chromosome import Chromosome
from fitness import calculate_fitness

from audio_utils import (
    mfcc_to_audio,
    save_audio,
    play_audio
)

class GeneticAlgorithm:
    # It runs only one time when the object is created (constructor).
    def __init__(
            self,
            target_mfcc,
            population_size=100,
            generations=20000,
            elitism_count=2,
            tournament_size=3,
            initial_mutation_rate=0.1,
            final_mutation_rate=0.01,
            initial_mutation_scale=10,
            final_mutation_scale=0.1
    ):

        # self -> this object (this GeneticAlgorithm object)
        self.target_mfcc = target_mfcc
        self.population_size = population_size
        self.generations = generations
        self.elitism_count = elitism_count
        self.tournament_size = tournament_size

        # Mutation parameters for adaptive mutation.
        self.initial_mutation_rate = initial_mutation_rate
        self.final_mutation_rate = final_mutation_rate
        self.initial_mutation_scale = initial_mutation_scale
        self.final_mutation_scale = final_mutation_scale

        # Empty list for storing all chromosomes in the population.
        self.population = []

        # After each generation the best fitness is saved here.
        # Later we use this list to draw the fitness plot.
        self.best_fitness_history = []

        # Calculating the minimum and maximum values of the target MFCC.
        # These values will be used to create the initial random population.
        self.mfcc_min = np.min(target_mfcc)
        self.mfcc_max = np.max(target_mfcc)

    # this function is used to generate the first population (here it contains 100 chromosomes)
    def initialize_population(self):
        # get the shape of the target MFCC matrix (all chromosomes must have the same shape to calculate the fitness)
        shape = self.target_mfcc.shape

        # filling the population with random chromosomes Each chromosome contains a random matrix with values
        # between the min and max values of the target MFCC.
        self.population = [

            # generating a random matrix and store it inside a Chromosome object.
            Chromosome.random(
                shape,
                self.mfcc_min,
                self.mfcc_max
            )

            # repeating this process for the population size (100 chromosomes)
            for _ in range(
                self.population_size
            )
        ]

    #Evaluate fitness for all chromosomes in the population.
    def evaluate_population(self):
        for chromosome in self.population:
            chromosome.fitness = calculate_fitness(
                chromosome,
                self.target_mfcc
            )

    #Get the chromosome with the highest fitness.
    def get_best_individual(self):
        return max(
            self.population,
            key=lambda x: x.fitness
        )
    
    #Get the top N elite chromosomes (highest fitness)-> here is 2 
    def get_elites(self):
        sorted_population = sorted(
            self.population,
            key=lambda x: x.fitness,
            reverse=True
        )
        #it means get 2 elements first of the list
        return sorted_population[:self.elitism_count]

    # Select a parent using tournament selection.
    # Randomly selects tournament_size chromosomes and returns the one with the highest fitness.
    def tournament_selection(self):

        # Select 3 chromosomes randomly from the population.
        candidates = random.sample(
            self.population,
            self.tournament_size
        )

        # Compare the fitness of these 3 chromosomes and choose the best one.
        winner = max(
            candidates,
            key=lambda x: x.fitness
        )

        return winner

    #Perform arithmetic crossover between two parents.
    #Creates a child that's a weighted average of the two parents.
    def crossover(self, parent1, parent2):
        alpha = np.random.random()
        child_genes = (alpha * parent1.genes+(1 - alpha) * parent2.genes)

        return Chromosome(child_genes)

    def mutate(self, chromosome, generation):

        # Calculate how much of the algorithm has finished We use this value to change the mutation parameters
        progress = generation / self.generations

        # Calculate the mutation rate -> At the beginning it is high, and it decreases gradually.
        mutation_rate = (
            self.initial_mutation_rate * (1 - progress) +
            self.final_mutation_rate * progress
        )

        # Calculate the mutation scale. -> At the beginning the changes are larger and at the end they become smaller.
        mutation_scale = (
            self.initial_mutation_scale * (1 - progress) +
            self.final_mutation_scale * progress
        )

        # Create a mutation mask
        # True means this gene will mutate
        # False means this gene will stay unchanged
        mutation_mask = (
            np.random.random(
                chromosome.genes.shape
            ) < mutation_rate
        )

        # Generate Gaussian (normal) random noise with the calculated mutation scale
        noise = np.random.normal(
            0,
            mutation_scale,
            chromosome.genes.shape
        )

        # Apply the mutation only to the selected genes
        chromosome.genes += (
            mutation_mask * noise
        )

        # Keep all gene values within a reasonable MFCC range.
        # This prevents extremely large or small values.
        chromosome.genes = np.clip(
            chromosome.genes,
            self.mfcc_min - 50,   # Allow a little below the minimum
            self.mfcc_max + 50    # Allow a little above the maximum
        )

        # Return the mutated chromosome.
        return chromosome

    #gives one input (sr = sample rate) for converting MFCC back to audio
    def evolve(self, sr):

        print(
            "Total Generations =",
            self.generations
        )

        #generate the first population (100 random chromosomes)
        self.initialize_population()

        #calculate the fitness for all chromosomes in the first population
        self.evaluate_population()

        #main evolution loop (runs for 20000 generations)
        for generation in range(
                1,
                self.generations + 1
        ):

            #find the best chromosome in the current population
            best = self.get_best_individual()

            #save the best fitness for drawing the fitness plot later
            self.best_fitness_history.append(
                best.fitness
            )

            #save and play the reconstructed audio every 2000 generations
            if generation % 2000 == 0:

                print(
                    f"\nSaving Generation {generation}..."
                )

                #convert the best MFCC matrix to audio
                audio = mfcc_to_audio(
                    best.genes,
                    sr
                )

                #save the generated audio
                save_audio(
                    audio,
                    sr,
                    f"../outputs/generation_{generation}.wav"
                )

                print(
                    f"Playing Generation {generation}..."
                )

                #play the generated audio
                play_audio(
                    audio,
                    sr
                )

            #copy the elite chromosomes to the new population
            elites = self.get_elites()
            new_population = [elite.copy() for elite in elites]

            #keep generating children until the population becomes full
            while len(
                    new_population
            ) < self.population_size:

                #select the first parent using tournament selection
                parent1 = self.tournament_selection()

                #select the second parent using tournament selection
                parent2 = self.tournament_selection()

                #generate a child from the two parents
                child = self.crossover(
                    parent1,
                    parent2
                )

                #apply mutation to the child
                child = self.mutate(
                    child,
                    generation
                )

                #add the child to the new population
                new_population.append(
                    child
                )

            #replace the old population with the new one
            self.population = new_population

            #calculate the fitness of the new population
            self.evaluate_population()

            #print the current fitness every 500 generations
            if generation % 500 == 0:

                print(
                    f"Generation {generation} | "
                    f"Fitness = {best.fitness:.8f}"
                )

        #return the best chromosome after all generations
        return self.get_best_individual()

