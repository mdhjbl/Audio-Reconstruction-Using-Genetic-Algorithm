from chromosome import Chromosome

chromosome = Chromosome.random(
    (40, 155)
)

print(
    "Min:",
    chromosome.genes.min()
)

print(
    "Max:",
    chromosome.genes.max()
)

print(
    "Shape:",
    chromosome.genes.shape
)