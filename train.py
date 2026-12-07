
import argparse
import os
import time
import math
from pathlib import Path
from dataclasses import asdict
from config import load_config, Config

import yaml

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

from architectures.cnn import cnn_model
from architectures.cnn_bn import cnn_model as cnn_bn_model
from architectures.cnn_bn_dropout import cnn_bn_dropout_model
from architectures.big_cnn_bn_dropout import big_cnn_bn_dropout_model

# Maps the value of --architecture to the model it trains
ARCHITECTURES = {
    "cnn": cnn_model,
    "cnn_bn": cnn_bn_model,   # cnn with batch normalization,
    "cnn_bn_dropout": cnn_bn_dropout_model,   # cnn with batch normalization and dropout layer
    "big_cnn_bn_dropout": big_cnn_bn_dropout_model,   # cnn with batch normalization and dropout layer
}
from utils import save_accuracy_plot, augment, create_experiment_folder
from components.logger import Logger

device = "cuda" if torch.cuda.is_available() else "cpu"

def train(model: nn.Module, x_train, y_train, x_test, y_test,
          config: Config, logger: Logger | None = None
    ):
    '''
    Train the model (in place) and evaluate it on the test set after every epoch.
    Saves nothing to disk: the caller decides what to keep.

    Args:
        logger: prints the progress and (if enabled) writes it to the log file.
            None = only print, e.g. when train() is called from a notebook.

    Returns:
        history: {"epoch": [...], "train_accuracy": [...], "test_accuracy": [...]}
    '''
    if logger is None:
        logger = Logger(log=False)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    
    history = {"epoch": [], "train_accuracy": [], "test_accuracy": [], "lr": []}
    
    n = x_train.shape[0]
    steps_per_epoch = math.ceil(n / config.batch_size)
    one_tenth = max(1, steps_per_epoch // 10)


    # Create learning-rate scheduler
    if config.scheduler == "onecycle":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer=optimizer,
            max_lr=config.lr,
            epochs=config.epochs,
            steps_per_epoch=steps_per_epoch
        )
    elif config.scheduler == "none":
        scheduler = None
    else:
        raise ValueError(f"Unknown scheduler: {config.scheduler}")

    time_start = time.time()
    for epoch in range(1, config.epochs + 1):
        # Activates training mode
        model.train()
        correct =  torch.tensor(0, device=device)
        total = 0
        # correct, total = 0, 0

        # Shuffle the indices of train set, in order to force generalization
        perm = torch.randperm(n, device=device)

        for step in range(steps_per_epoch):
            # Compute the batch's indices
            batch_start_index = step * config.batch_size
            batch_end_index = (step + 1) * config.batch_size
            if batch_end_index > n:
                batch_end_index = n

            # Form batch
            idx = perm[batch_start_index : batch_end_index]
            x_batch = x_train[idx]
            y_batch = y_train[idx]

            # Random flip + crop, per image. A new random version every time (train set only, never test)
            if config.augment:
                x_batch = augment(x_batch)

            outputs = model(x_batch)             # 1. Predict. Here we get raw logits!
            loss = criterion(outputs, y_batch)   # 2. How wrong they are
            optimizer.zero_grad()                # 3. Clear old gradients
            loss.backward()                      # 4. Compute new gradients
            optimizer.step()                     # 5. Update the weights (back propagation)
            if scheduler is not None:
                scheduler.step()                 # 6. Update the learning rate {once per batch}

            # Find how many images are classified to the right class
            correct += (outputs.argmax(1) == y_batch).sum() # No item() here, because CPU would have to wait GPU to pass the input through the model, before preparing the next batch
            total += y_batch.size(0)

            if step % one_tenth == 0:
                logger.print(f"step {step:2d}/{steps_per_epoch} ({(step/steps_per_epoch*100):.1f}%)", log=False)

        train_accuracy = correct.item() / total # Now get item()
        history["train_accuracy"].append(train_accuracy)

        # Evaluate model on test set. No training here. No gradients needed
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            test_size = x_test.shape[0]
            total_steps = math.ceil(test_size / config.batch_size)

            for step in range(total_steps):
                # Compute the batch's indices
                batch_start_index = step * config.batch_size
                batch_end_index = (step + 1) * config.batch_size
                if batch_end_index > test_size:
                    batch_end_index = test_size

                # Form batch
                x_batch = x_test[batch_start_index : batch_end_index]
                y_batch = y_test[batch_start_index : batch_end_index]

                outputs = model(x_batch)
                correct += (outputs.argmax(1) == y_batch).sum().item()
                total += y_batch.size(0)
        test_accuracy = correct / total
        history["test_accuracy"].append(test_accuracy)
        history["epoch"].append(epoch)

        logger.print(f"Epoch {epoch}/{config.epochs} | train accuracy = {train_accuracy:.3f} | test accuracy = {test_accuracy:.3f} | lr = {optimizer.param_groups[0]["lr"]:.5f}")

    time_end = time.time()
    logger.print(f"Total training time: {(time_end - time_start) / 60:.1f} min")

    return history

def load_data(data_dir):
    # data_dir must contain the folder "cifar-10-batches-py". If it is missing, it gets downloaded there
    train_set = torchvision.datasets.CIFAR10(data_dir, download=True, train=True)
    test_set = torchvision.datasets.CIFAR10(data_dir, download=True, train=False)

    def dataset_to_tensors(dataset):
        x = torch.from_numpy(dataset.data).permute(0, 3, 1, 2).contiguous()
        y = torch.tensor(dataset.targets, dtype=torch.long)

        return x, y

    # '*' decouples a tuple into its members
    return (*dataset_to_tensors(train_set), *dataset_to_tensors(test_set))


def normalize(x, mean, std):
    return (x - mean) / std


def main():
    config = load_config()


    experiment_folder = create_experiment_folder(config)
    logger = Logger(log=config.log, output_dir=experiment_folder)
    logger.print(f"Logging = {config.log}", log=False)
    if config.log:
        logger.print(f"Logs file: {logger.file}", log=False)
    logger.print([f"Device = {device}", f"Architecture = {config.architecture}"])

    # Save the final settings (defaults + yaml + command-line overrides) before training,
    # so the folder documents the run even if it crashes
    with open(Path(experiment_folder, "config.yaml"), "w") as f:
        yaml.safe_dump(asdict(config), f, sort_keys=False)

    torch.set_num_threads(4)

    x_train, y_train, x_test, y_test = load_data(config.data_dir)

    x_train = x_train.float() / 255.0
    x_test = x_test.float() / 255.0

    mean = x_train.mean(dim=(0, 2, 3)).view(1, 3, 1, 1)
    std = x_train.std(dim=(0, 2, 3)).view(1, 3, 1, 1)

    x_train = normalize(x_train, mean, std)
    x_test = normalize(x_test, mean, std)

    model = ARCHITECTURES[config.architecture]
    model.to(device)

    # Move tensors to device
    x_train = x_train.to(device)
    y_train = y_train.to(device)
    x_test = x_test.to(device)
    y_test = y_test.to(device)

    # Use the first n images. Out-of-range values (too big or negative) mean "use all of them"
    if config.n_train > x_train.shape[0] or config.n_train < 0:
        n_train = x_train.shape[0]
    else:
        n_train = config.n_train

    if config.n_test > x_test.shape[0] or config.n_test < 0:
        n_test = x_test.shape[0]
    else:
        n_test = config.n_test

    history = train(model, x_train[:n_train], y_train[:n_train], x_test[:n_test], y_test[:n_test],
          config, logger
    )

    # Save the experiment's outputs. All writing to the experiment folder happens here
    model_path = Path(experiment_folder, "model.pt")
    torch.save(model.state_dict(), model_path)
    logger.print(f"Saved weights to {model_path}")
    save_accuracy_plot(history, Path(experiment_folder, "accuracy.png"))
    


if __name__ == "__main__":
    main()