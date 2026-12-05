
import argparse
import os
import time
import math
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

from architectures.cnn import cnn_model
from architectures.cnn_bn import cnn_model as cnn_bn_model

# Maps the value of --architecture to the model it trains
ARCHITECTURES = {
    "cnn": cnn_model,
    "cnn_bn": cnn_bn_model,   # cnn with batch normalization
}
from utils import save_accuracy_plot, augment, create_experiment_folder

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device = {device}")

def train(x_train, y_train, x_test, y_test, model: nn.Module, output_directory, 
          epochs, batch_size, criterion, optimizer,
          use_augmentation
    ):
    history = {"epoch": [], "train_accuracy": [], "test_accuracy": []}
    
    n = x_train.shape[0]
    steps_per_epoch = math.ceil(n / batch_size)
    one_tenth = max(1, steps_per_epoch // 10)

    time_start = time.time()
    for epoch in range(1, epochs + 1):
        # Activates training mode
        model.train()
        correct =  torch.tensor(0, device=device)
        total = 0
        # correct, total = 0, 0

        # Shuffle the indices of train set, in order to force generalization
        perm = torch.randperm(n, device=device)

        for step in range(steps_per_epoch):
            # Compute the batch's indices
            batch_start_index = step * batch_size
            batch_end_index = (step + 1) * batch_size
            if batch_end_index > n:
                batch_end_index = n

            # Form batch
            idx = perm[batch_start_index : batch_end_index]
            x_batch = x_train[idx]
            y_batch = y_train[idx]

            # Random flip + crop, per image. A new random version every time (train set only, never test)
            if use_augmentation:
                x_batch = augment(x_batch)

            outputs = model(x_batch)             # 1. Predict. Here we get raw logits!
            loss = criterion(outputs, y_batch)   # 2. How wrong they are
            optimizer.zero_grad()                # 3. Clear old gradients
            loss.backward()                      # 4. Compute new gradients
            optimizer.step()                     # 5. Update the weights (back propagation)

            # Find how many images are classified to the right class
            correct += (outputs.argmax(1) == y_batch).sum() # No item() here, because CPU would have to wait GPU to pass the input through the model, before preparing the next batch
            total += y_batch.size(0)

            if step % one_tenth == 0:
                print(f"step {step:2d}/{steps_per_epoch} ({(step/steps_per_epoch*100):.1f}%)")

        train_accuracy = correct.item() / total # Now get item()
        history["train_accuracy"].append(train_accuracy)

        # Evaluate model on test set. No training here. No gradients needed
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            test_size = x_test.shape[0]
            total_steps = math.ceil(test_size / batch_size)

            for step in range(total_steps):
                # Compute the batch's indices
                batch_start_index = step * batch_size
                batch_end_index = (step + 1) * batch_size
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

        print(f"Epoch {epoch}/{epochs} | train accuracy = {train_accuracy:.3f} | test accuracy = {test_accuracy:.3f}")

    time_end = time.time()
    print(f"Total training time: {(time_end - time_start) / 60:.1f} min")    
    torch.save(model.state_dict(), Path(output_directory, "model.pt"))
    print(f"Saved weights to {Path(output_directory, "model.pt")}")
    save_accuracy_plot(history, Path(output_directory, "accuracy.png"))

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
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--n_train", type=int, default=50000, help="number of training images to use (max 50000)")
    parser.add_argument("--n_test", type=int, default=10000, help="number of test images to use (max 10000)")
    parser.add_argument("--augment", action="store_true", help="random flip + crop on training batches")
    parser.add_argument("--output_dir", default="./experiments")
    parser.add_argument("--experiment", default="experiment")
    parser.add_argument("--prepend_timestamp", default=True)
    parser.add_argument("--architecture", default="cnn", choices=ARCHITECTURES.keys(),
                        help="cnn = plain CNN, cnn_bn = CNN with batch normalization")

    args = parser.parse_args()
    experiment_folder = create_experiment_folder(args)

    torch.set_num_threads(4)

    x_train, y_train, x_test, y_test = load_data(args.data_dir)

    x_train = x_train.float() / 255.0
    x_test = x_test.float() / 255.0

    mean = x_train.mean(dim=(0, 2, 3)).view(1, 3, 1, 1)
    std = x_train.std(dim=(0, 2, 3)).view(1, 3, 1, 1)

    x_train = normalize(x_train, mean, std)
    x_test = normalize(x_test, mean, std)

    model = ARCHITECTURES[args.architecture]
    print(f"Architecture = {args.architecture}")
    model.to(device)

    # Move tensors to device
    x_train = x_train.to(device)
    y_train = y_train.to(device)
    x_test = x_test.to(device)
    y_test = y_test.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # Use the first n images. Out-of-range values (too big or negative) mean "use all of them"
    if args.n_train > x_train.shape[0] or args.n_train < 0:
        n_train = x_train.shape[0]
    else:
        n_train = args.n_train

    if args.n_test > x_test.shape[0] or args.n_test < 0:
        n_test = x_test.shape[0]
    else:
        n_test = args.n_test

    train(x_train[:n_train], y_train[:n_train], x_test[:n_test], y_test[:n_test], model, experiment_folder,
        args.epochs, args.batch_size, criterion, optimizer, 
        args.augment
    )
    


if __name__ == "__main__":
    main()