
import os
from datetime import datetime


def save_results(
        filepath,
        audio_filename,
        mfcc_shape,
        population_size,
        generations,
        elitism_count,
        tournament_size,
        initial_mutation_rate,
        final_mutation_rate,
        initial_mutation_scale,
        final_mutation_scale,
        best_fitness,
        initial_fitness,
        execution_time
):
    """
    Save a detailed execution report to a text file.
    
    Automatically creates the output directory if it doesn't exist.
    
    Args:
        filepath (str): Path to save the results file
        audio_filename (str): Name of the original audio file
        mfcc_shape (tuple): Shape of the MFCC matrix (n_mfcc, n_frames)
        population_size (int): Number of chromosomes in the population
        generations (int): Total number of evolution generations
        elitism_count (int): Number of elite chromosomes preserved
        tournament_size (int): Size of tournament for parent selection
        initial_mutation_rate (float): Starting mutation probability
        final_mutation_rate (float): Ending mutation probability
        initial_mutation_scale (float): Starting Gaussian noise scale
        final_mutation_scale (float): Ending Gaussian noise scale
        best_fitness (float): Best fitness value achieved (full precision)
        initial_fitness (float): Fitness of the best individual in generation 1
        execution_time (float): Total execution time in seconds
    """
    # Create the output directory if it doesn't exist
    outputs_dir = os.path.dirname(filepath)
    if outputs_dir and not os.path.exists(outputs_dir):
        os.makedirs(outputs_dir, exist_ok=True)

    # Calculate average time per generation
    avg_time_per_gen = execution_time / generations if generations > 0 else 0.0

    # Get current execution date and time
    execution_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Write the report
    with open(filepath, "w", encoding="utf-8") as file:
        file.write("=" * 40 + "\n")
        file.write("AI Audio Reconstruction Project\n")
        file.write("=" * 40 + "\n\n")

        file.write("Execution Date:\n")
        file.write(f"{execution_date}\n\n")

        file.write("Audio File:\n")
        file.write(f"{audio_filename}\n\n")

        file.write("Feature Encoding:\n")
        file.write("MFCC\n\n")

        file.write("Algorithm:\n")
        file.write("Genetic Algorithm\n\n")

        file.write("Population Size:\n")
        file.write(f"{population_size}\n\n")

        file.write("Generations:\n")
        file.write(f"{generations}\n\n")

        file.write("Elitism Count:\n")
        file.write(f"{elitism_count}\n\n")

        file.write("Tournament Size:\n")
        file.write(f"{tournament_size}\n\n")

        file.write("Initial Mutation Rate:\n")
        file.write(f"{initial_mutation_rate:.6f}\n\n")

        file.write("Final Mutation Rate:\n")
        file.write(f"{final_mutation_rate:.6f}\n\n")

        file.write("Initial Mutation Scale:\n")
        file.write(f"{initial_mutation_scale:.6f}\n\n")

        file.write("Final Mutation Scale:\n")
        file.write(f"{final_mutation_scale:.6f}\n\n")

        file.write("MFCC Shape:\n")
        file.write(f"{mfcc_shape}\n\n")

        file.write("Best Fitness:\n")
        file.write(f"{best_fitness}\n\n")

        file.write("Execution Time:\n")
        file.write(f"{execution_time:.6f} seconds\n\n")

        file.write("Average Time Per Generation:\n")
        file.write(f"{avg_time_per_gen:.6f} seconds\n\n")

        file.write("Fitness Improvement:\n")
        file.write(f"Initial Fitness : {initial_fitness:.6f}\n")
        file.write(f"Final Fitness   : {best_fitness:.6f}\n\n")

        file.write("=" * 40 + "\n")
        file.write("End of Report\n")
        file.write("=" * 40 + "\n")

