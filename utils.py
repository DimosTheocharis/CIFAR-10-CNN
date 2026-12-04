import matplotlib.pyplot as plt


def save_accuracy_plot(history, path):
    """Plot train (and test) accuracy per epoch and save it as an image."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["epoch"], [a * 100 for a in history["train_accuracy"]],
            marker="o", label="Train accuracy")
    ax.plot(history["epoch"], [a * 100 for a in history["test_accuracy"]],
            marker="o", label="Test accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("CIFAR-10 accuracy per epoch")
    ax.xaxis.get_major_locator().set_params(integer=True)  # whole-number epochs only
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)  # free memory; we redraw every epoch