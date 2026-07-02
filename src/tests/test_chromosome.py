from chromosome import Chromosome


chromosome = Chromosome.random((20,155))

print(chromosome.genes.shape)
print(chromosome.fitness)