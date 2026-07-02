# We use matplotlib for drawing plots and charts.
import matplotlib.pyplot as plt


# Draw and save the fitness convergence plot.
def plot_fitness(history):

    # Create a new figure with width=10 and height=5.
    plt.figure(figsize=(10, 5))

    # Draw the fitness values.
    # X-axis = Generation number
    # Y-axis = Best fitness of each generation
    plt.plot(history)

    # Set the title of the plot.
    plt.title(
        "Fitness Convergence"
    )

    # Label the X-axis.
    plt.xlabel(
        "Generation"
    )

    # Label the Y-axis.
    plt.ylabel(
        "Fitness"
    )

    # Show grid lines to make the plot easier to read.
    plt.grid(True)

    # Save the plot as an image.
    plt.savefig(
        "../outputs/fitness_plot.png"
    )

    # Close the figure and free the memory.
    plt.close()