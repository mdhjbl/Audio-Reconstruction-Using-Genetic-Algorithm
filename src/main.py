#this library helps that we count the time of the running (end of the time - begging of the time)
import time

#importing some functions from files
from audio_utils import (
    #reading the wav file
    load_audio,
    #converting the voice to propeties that ga can works with that(to MFCC matrix)
    extract_mfcc,
    #conveting the propeties to voice after ga worked with that
    mfcc_to_audio,
    #saving the voice 
    save_audio
)


from genetic_algorithm import (
    #ga class -> for creating the new ga class 
    GeneticAlgorithm
)

from plot_utils import (
    #function for creating the table?
    plot_fitness
)

from results_utils import (
    #func for creating the result.txt file for saving the datas like duration and ...
    save_results
)


# --------------------------
# Configuration Parameters
# --------------------------
# How many individuals we have in one generation.(MFCC matrix)
# A larger population usually gives better results but it also increases the execution time.
POPULATION_SIZE = 100
# How many generations the algorithm should run.
# In each generation it performs (selection - crossover - mutation - fitness) evaluation.
GENERATIONS = 20000
# Transfer the 2 best chromosomes from the current generation to the next generation without any changes.
ELITISM_COUNT = 2
# Select 3 random individuals and choose the one(with the highest fitness as the paren)
TOURNAMENT_SIZE = 3
# Probability of changing each gene at the beginning.-> We use a higher mutation rate because the
# solution is still far from the target.
INITIAL_MUTATION_RATE = 0.1
# Probability of changing each gene at the end. -> We use a lower mutation rate because the solution
# is already improved.
FINAL_MUTATION_RATE = 0.01
# Amount of change applied to each mutated gene at the beginning.
INITIAL_MUTATION_SCALE = 10.0
# Amount of change applied to each mutated gene at the end.
FINAL_MUTATION_SCALE = 0.1

def main():
    """
    Steps:
    1. Load audio file
    2. Extract MFCC features
    3. Run Genetic Algorithm to reconstruct MFCC
    4. Convert reconstructed MFCC back to audio
    5. Save results and plot
    """
    # for Calculating the execution time from the beginning to the end of the program
    start_time = time.time()
    print("Loading audio...")

    # load_audio() returns two values:
    # audio -> an array of numbers. Each number is the amplitude of the sound at one moment in time
    # sr -> the sample rate (number of samples per second)
    audio, sr = load_audio("../data/original.wav")

    # if we have 200 samples in one second and the audio is 3 seconds long the GA would have 
    # to work on 200 * 3 numbers.
    # MFCC makes this easier -> the GA only works on the important features of the audio
    # MFCC returns a matrix -> the rows represent the audio features, and the columns represent different
    # time frames of the audio (this matrix is our target)
    target_mfcc = extract_mfcc(audio, sr)

    # shape -> the dimensions of the target matrix.
    # Every chromosome must have the same shape
    # so that we can calculate the fitness.
    print("Target MFCC Shape:", target_mfcc.shape)

    print("Starting Genetic Algorithm...")

    # creating a GA object with these configurations
    ga = GeneticAlgorithm(
        target_mfcc=target_mfcc,
        population_size=POPULATION_SIZE,
        generations=GENERATIONS,
        elitism_count=ELITISM_COUNT,
        tournament_size=TOURNAMENT_SIZE,
        initial_mutation_rate=INITIAL_MUTATION_RATE,
        final_mutation_rate=FINAL_MUTATION_RATE,
        initial_mutation_scale=INITIAL_MUTATION_SCALE,
        final_mutation_scale=FINAL_MUTATION_SCALE
    )

    # running the Genetic Algorithm and return the best chromosome
    # (including its genes and fitness value)
    best = ga.evolve(sr)

    print("\nGenerating final audio...")

    # converting the best MFCC matrix back to an audio signal
    best_audio = mfcc_to_audio(
        best.genes,
        sr
    )

    # saving the reconstructed audio
    save_audio(
        best_audio,
        sr,
        "../outputs/best_reconstructed.wav"
    )

    print("Saving fitness plot...")

    # drawing the fitness plot using the best fitness value from every generation
    plot_fitness(
        ga.best_fitness_history
    )

    # recording the ending time of the program.
    end_time = time.time()

    # calculating the total execution time.
    execution_time = (
        end_time - start_time
    )

    print("Saving results...")

    # saving the final results in a text file
    save_results(
        filepath="../outputs/results.txt",
        audio_filename="original.wav",
        mfcc_shape=target_mfcc.shape,
        population_size=POPULATION_SIZE,
        generations=GENERATIONS,
        elitism_count=ELITISM_COUNT,
        tournament_size=TOURNAMENT_SIZE,
        initial_mutation_rate=INITIAL_MUTATION_RATE,
        final_mutation_rate=FINAL_MUTATION_RATE,
        initial_mutation_scale=INITIAL_MUTATION_SCALE,
        final_mutation_scale=FINAL_MUTATION_SCALE,
        initial_fitness=ga.best_fitness_history[0],
        best_fitness=best.fitness,
        execution_time=execution_time
    )

    print()
    print("=" * 50)
    print("Finished")
    print("=" * 50)

    print(
        "Best Fitness:",
        best.fitness
    )

    print(
        "Execution Time:",
        round(execution_time, 2),
        "seconds"
    )

    print("=" * 50)


if __name__ == "__main__":
    main()

