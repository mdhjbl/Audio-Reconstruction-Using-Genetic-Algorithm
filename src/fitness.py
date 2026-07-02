# We use NumPy for mathematical calculations.
import numpy as np

# Calculate the fitness of a chromosome by comparing it with the target MFCC.
def calculate_fitness(
        chromosome,   # The chromosome (individual) that we want to evaluate.
        target_mfcc   # The target MFCC matrix.
):

    # Get the MFCC matrix (genes) from the chromosome.
    predicted_mfcc = chromosome.genes

    # Calculate Mean Squared Error (MSE).
    # We subtract the two matrices, square the differences,
    # and then calculate the average.
    # Lower MSE means the chromosome is closer to the target.
    mse = np.mean((predicted_mfcc - target_mfcc) ** 2)

    # Calculate Euclidean Distance.
    # It measures the overall distance between the two MFCC matrices.
    # Lower distance means the chromosome is more similar to the target.
    euclidean_dist = np.sqrt(np.sum((predicted_mfcc - target_mfcc) ** 2))

    # Flatten both matrices because Cosine Similarity works with vectors.
    pred_flat = predicted_mfcc.flatten()
    target_flat = target_mfcc.flatten()

    # Calculate the dot product of the two vectors.
    dot_product = np.dot(
        pred_flat,
        target_flat
    )

    # Calculate the length (norm) of each vector.
    norm_pred = np.linalg.norm(pred_flat)
    norm_target = np.linalg.norm(target_flat)

    # Calculate Cosine Similarity.
    # +1e-10 prevents division by zero.
    # Higher cosine similarity means the two matrices have a more similar pattern.
    cosine_sim = (
        dot_product /
        (norm_pred * norm_target + 1e-10)
    )

    # Normalize all metrics to the range [0, 1]
    # so they can be combined together.
    normalized_mse = 1 / (1 + mse)
    normalized_euclidean = 1 / (1 + euclidean_dist)
    normalized_cosine = (cosine_sim + 1) / 2

    # Set the importance (weight) of each metric.
    # MSE has the highest effect on the final fitness.
    weight_mse = 0.4
    weight_euclidean = 0.3
    weight_cosine = 0.3

    # Calculate the final fitness using the weighted sum.
    fitness = (
        weight_mse * normalized_mse +
        weight_euclidean * normalized_euclidean +
        weight_cosine * normalized_cosine
    )

    return fitness