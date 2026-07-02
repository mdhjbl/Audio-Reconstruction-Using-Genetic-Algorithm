# We use NumPy to create random matrices and perform matrix operations
# such as addition, multiplication, and other mathematical calculations.
import numpy as np

class Chromosome:

    def __init__(self, genes):

        # Store the MFCC matrix as the genetic material (genes) of this chromosome.
        self.genes = genes

        # Fitness will be calculated later, so initialize it to None.
        self.fitness = None


    # Create a new chromosome with random genes between min_value and max_value.
    @classmethod
    def random(
            cls,        # Reference to the Chromosome class.
            shape,      # Shape of the MFCC matrix (n_mfcc, n_frames).
            min_value,  # Minimum value for random gene initialization.
            max_value   # Maximum value for random gene initialization.
    ):

        # Generate a random matrix with the given shape.
        # The values are uniformly distributed between min_value and max_value.
        genes = np.random.uniform(
            low=min_value,
            high=max_value,
            size=shape
        )

        # Create and return a new Chromosome object with these random genes.
        return cls(genes)


    # Create an exact deep copy of this chromosome.
    def copy(self):

        # We need a deep copy so changes to the copied chromosome don't affect the original chromosome.

        # Create a new Chromosome with a copied genes matrix.
        # np.copy() creates a completely new array in memory.
        copied = Chromosome(
            np.copy(self.genes)
        )

        # Copy the fitness value to the new chromosome.
        copied.fitness = self.fitness

        return copied