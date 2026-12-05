import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from argparse import Namespace
from pathlib import Path
from datetime import datetime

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


def augment(x):                       # x: (B, 3, 32, 32)
    B = x.size(0)

    # 1. Flip: one coin per image
    flip = torch.rand(B, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)   # flip(3) = reverse the width axis

    # 2. Crop: pad by 4, then a random offset (0..8) per image
    padded = F.pad(x, (4, 4, 4, 4))
    i = torch.randint(0, 9, (B,), device=x.device)   # top
    j = torch.randint(0, 9, (B,), device=x.device)   # left
    ar = torch.arange(32, device=x.device)
    rows = (i[:, None] + ar)[:, None, :, None]       # (B,1,32,1)
    cols = (j[:, None] + ar)[:, None, None, :]       # (B,1,1,32)
    b = torch.arange(B, device=x.device)[:, None, None, None]
    c = torch.arange(3, device=x.device)[None, :, None, None]
    return padded[b, c, rows, cols]                  # (B,3,32,32)



def create_experiment_folder(args: Namespace) -> Path:
    '''
    Create the folder where one experiment's outputs are saved (model weights, accuracy plot, config).

    The folder is created inside args.output_dir and is named
    "<YYYY-MM-DD_HH_MM_SS> <args.experiment_name>", e.g. "2026-12-05_14_30_12 augment".

    Args:
        args: the parsed command-line arguments. Must contain output_dir and experiment_name.

    Returns:
        The path of the created experiment folder.
    '''
    if args.prepend_timestamp == True:
        experiment_name = datetime.now().strftime("%Y-%m-%d_%H_%M_%S") + " " + args.experiment_name
    else:
        experiment_name = args.experiment_name


    # Create experiment folder. Also make sure output directory exsts
    experiment_folder = Path(args.output_dir, experiment_name)
    experiment_folder.mkdir(parents=True, exist_ok=True)
    print(f"Experiment's directory: {experiment_folder}")

    return experiment_folder
    
    