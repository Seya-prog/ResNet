"""
train.py
--------
Trains PlainCNN and ResNetCIFAR (from models.py) on CIFAR-10 with an
identical experimental setup for both, then produces all the deliverables
requested in the assignment:

  - loss curves (train/val) for both models
  - accuracy curves (train/val) for both models
  - final test accuracy for both models
  - trainable parameter counts for both models
  - training time for both models
  - confusion matrix for both models
  - a comparison table (saved as CSV + printed)

Usage:
    python train.py --epochs 20 --batch-size 128 --lr 0.1

All outputs are written to ./outputs/
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from models import PlainCNN, ResNetCIFAR, count_parameters

CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                    "dog", "frog", "horse", "ship", "truck"]


def get_dataloaders(data_dir, batch_size, num_workers=2):
    # Same preprocessing + augmentation for BOTH models -> fair comparison.
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_set = torchvision.datasets.CIFAR10(root=data_dir, train=True,
                                              download=True, transform=train_transform)
    test_set = torchvision.datasets.CIFAR10(root=data_dir, train=False,
                                             download=True, transform=test_transform)

    # Hold out a validation split from the training set.
    val_size = 5000
    train_size = len(train_set) - val_size
    train_subset, val_subset = torch.utils.data.random_split(
        train_set, [train_size, val_size],
        generator=torch.Generator().manual_seed(42))
    # Validation subset should use test-time transform (no augmentation).
    val_subset.dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=False, transform=test_transform)

    train_loader = torch.utils.data.DataLoader(
        train_subset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(
        val_subset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True)
    test_loader = torch.utils.data.DataLoader(
        test_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader


def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()
    total_loss, total_correct, total_samples = 0.0, 0, 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            if train:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            total_correct += (outputs.argmax(1) == labels).sum().item()
            total_samples += images.size(0)

    return total_loss / total_samples, total_correct / total_samples


@torch.no_grad()
def evaluate_with_predictions(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        preds = outputs.argmax(1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())
    return np.array(all_labels), np.array(all_preds)


def train_model(name, model, train_loader, val_loader, device, epochs, lr, momentum, weight_decay):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum,
                           weight_decay=weight_decay, nesterov=True)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    start_time = time.time()
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(val_acc)

        print(f"[{name}] epoch {epoch:03d}/{epochs} | "
              f"train_loss {tr_loss:.4f} train_acc {tr_acc:.4f} | "
              f"val_loss {val_loss:.4f} val_acc {val_acc:.4f}")

    training_time = time.time() - start_time
    return history, training_time


def plot_curves(histories, out_dir):
    for metric, title, fname in [("loss", "Loss", "loss_curves.png"),
                                  ("acc", "Accuracy", "accuracy_curves.png")]:
        plt.figure(figsize=(7, 5))
        for name, h in histories.items():
            epochs = range(1, len(h[f"train_{metric}"]) + 1)
            plt.plot(epochs, h[f"train_{metric}"], label=f"{name} train")
            plt.plot(epochs, h[f"val_{metric}"], linestyle="--", label=f"{name} val")
        plt.xlabel("Epoch")
        plt.ylabel(title)
        plt.title(f"Training/Validation {title}: Plain CNN vs ResNet")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, fname), dpi=150)
        plt.close()


def plot_confusion_matrix(cm, class_names, title, out_path):
    plt.figure(figsize=(6.2, 5.4))
    plt.imshow(cm, cmap="Blues")
    plt.title(title)
    plt.colorbar()
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=45, ha="right")
    plt.yticks(ticks, class_names)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center",
                      color="white" if cm[i, j] > thresh else "black", fontsize=7)
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--out-dir", default="./outputs")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--blocks-per-stage", type=int, nargs=3, default=[3, 3, 3],
                         help="blocks per stage; depth = 6n+2, default n=3 -> 20 layers")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_loader, val_loader, test_loader = get_dataloaders(args.data_dir, args.batch_size)

    models = {
        "PlainCNN": PlainCNN(tuple(args.blocks_per_stage)),
        "ResNet": ResNetCIFAR(tuple(args.blocks_per_stage)),
    }

    histories, timings, param_counts, test_accs, cms = {}, {}, {}, {}, {}

    for name, model in models.items():
        print(f"\n===== Training {name} ({count_parameters(model):,} trainable params) =====")
        param_counts[name] = count_parameters(model)

        history, train_time = train_model(
            name, model, train_loader, val_loader, device,
            args.epochs, args.lr, args.momentum, args.weight_decay)
        histories[name] = history
        timings[name] = train_time

        test_loss, test_acc = run_epoch(model, test_loader, nn.CrossEntropyLoss(), None, device, train=False)
        test_accs[name] = test_acc
        print(f"[{name}] FINAL TEST accuracy: {test_acc:.4f} | training time: {train_time/60:.1f} min")

        y_true, y_pred = evaluate_with_predictions(model, test_loader, device)
        cm = confusion_matrix(y_true, y_pred)
        cms[name] = cm
        plot_confusion_matrix(cm, CIFAR10_CLASSES, f"{name} Confusion Matrix (CIFAR-10 test set)",
                               os.path.join(args.out_dir, f"confusion_matrix_{name}.png"))

        torch.save(model.state_dict(), os.path.join(args.out_dir, f"{name}_weights.pt"))

    plot_curves(histories, args.out_dir)

    # ---- comparison table ----
    import csv
    comparison_path = os.path.join(args.out_dir, "comparison_table.csv")
    with open(comparison_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "Trainable Params", "Final Test Accuracy",
                          "Training Time (min)", "Best Val Accuracy"])
        for name in models:
            writer.writerow([
                name,
                param_counts[name],
                f"{test_accs[name]:.4f}",
                f"{timings[name]/60:.2f}",
                f"{max(histories[name]['val_acc']):.4f}",
            ])

    print("\n===== COMPARISON TABLE =====")
    with open(comparison_path) as f:
        print(f.read())

    # ---- raw history / metadata dump, useful for the report ----
    with open(os.path.join(args.out_dir, "run_summary.json"), "w") as f:
        json.dump({
            "args": vars(args),
            "param_counts": param_counts,
            "test_accs": test_accs,
            "training_time_sec": timings,
            "histories": histories,
        }, f, indent=2)

    print(f"\nAll outputs written to: {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
