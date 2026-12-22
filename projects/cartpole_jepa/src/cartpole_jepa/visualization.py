def plot_loss(history, path="jepa_cartpole_visual_loss.png"):
    """Save the training loss curve."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    try:
        ax.plot(range(1, len(history) + 1), history)
        ax.set(xlabel="Epoch", ylabel="Loss")
        ax.grid(True)
        fig.savefig(path)
    finally:
        plt.close(fig)
