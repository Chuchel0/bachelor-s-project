# baseline_densenet121.py
import argparse
import os
import random
import sys
import time # Retained as it was explicitly imported, though not directly used for timing calculation if baseline_training handles it

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.models as models
import torchvision.transforms as transforms

# Path setup for train_utils
current = os.path.dirname(os.path.realpath(__file__))
parent = os.path.dirname(current)
sys.path.append(parent)
from train_utils import baseline_training, save_results_to_csv

# --- Constants for Reproducibility ---
SEED = 42

def set_seed(seed_value=SEED):
    """Sets the random seed for reproducibility across different libraries."""
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)
    np.random.seed(seed_value)
    random.seed(seed_value)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def main(args):
    """
    Main function to train a DenseNet-121 model on CIFAR-10 with baseline training.
    Hyperparameters are configured via command line arguments.
    """
    set_seed(SEED)

    # --- Hyperparameters from Command Line Arguments ---
    num_baseline_epochs = args.baseline_epochs
    learning_rate = args.learning_rate
    weight_decay = args.weight_decay
    batch_size = args.batch_size

    # --- Baseline Training Parameters (Fixed for Baseline) ---
    method_name = "Baseline"
    model_name = "DenseNet-121"
    num_pruning_iterations = 0
    pruning_rate = 0.0
    num_fine_tune_epochs = 0
    num_epochs = num_baseline_epochs # Total epochs for baseline training

    print("--- Baseline Training Configuration ---")
    print(f"Method: {method_name}")
    print(f"Model: {model_name}")
    print(f"Epochs: {num_epochs}")
    print(f"Learning Rate: {learning_rate}")
    print(f"Weight Decay: {weight_decay}")
    print(f"Batch Size: {batch_size}")
    print("---------------------------------------")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # --- Data Loading and Preprocessing ---
    print("Loading CIFAR-10 dataset...")
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    current_file_path = os.path.dirname(os.path.realpath(__file__))
    parent_dir = os.path.dirname(current_file_path)
    data_path = os.path.join(parent_dir, "data")

    train_dataset = torchvision.datasets.CIFAR10(root=data_path, train=True, download=True, transform=transform_train)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_dataset = torchvision.datasets.CIFAR10(root=data_path, train=False, download=True, transform=transform_test)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=100, shuffle=False, num_workers=2)
    print("CIFAR-10 dataset loaded.")
    print("---------------------------------------")

    # --- Model Initialization ---
    print(f"Initializing {model_name} model...")
    model = models.densenet121(weights=None, num_classes=10)
    # DenseNet for CIFAR-10 typically doesn't require the same conv1/maxpool modifications as ResNet
    model = model.to(device)
    print(f"{model_name} model initialized.")
    print("---------------------------------------")

    # --- Loss Function and Optimizer ---
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    print("Optimizer (Adam) and Loss (CrossEntropyLoss) initialized.")
    print("---------------------------------------")

    # --- Baseline Training ---
    print("Starting baseline training...")
    # The `baseline_training` function is assumed to return the training duration.
    model, training_duration, final_loss, final_acc = baseline_training(
        model, device, train_loader, test_loader, optimizer, criterion, num_epochs
    )
    print("Baseline training finished.")
    print(f"Total Training Time: {training_duration:.2f} seconds")
    print("---------------------------------------")

    # --- Save Results to CSV ---
    print("Saving results...")
    save_results_to_csv(
        method_name=method_name,
        model_name=model_name,
        num_baseline_epochs=num_baseline_epochs,
        num_pruning_iterations=num_pruning_iterations,
        pruning_rate=pruning_rate,
        num_fine_tune_epochs=num_fine_tune_epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        batch_size=batch_size,
        final_acc=final_acc,
        final_loss=final_loss,
        total_time=training_duration, # Use the time returned by baseline_training
        final_sparsity=0.0 # Sparsity is 0 for baseline
    )
    print("Results saved to all_results.csv.")
    print("---------------------------------------")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train DenseNet-121 on CIFAR-10 (Baseline)")
    parser.add_argument("--baseline_epochs", type=int, default=5, help="Number of baseline training epochs.")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="Learning rate for Adam optimizer.")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay for Adam optimizer.")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size for training and testing.")
    args = parser.parse_args()
    main(args)