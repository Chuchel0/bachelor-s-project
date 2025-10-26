# imp_resnet18.py
import argparse
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.models as models
import torchvision.transforms as transforms

# Path setup for local imports
current = os.path.dirname(os.path.realpath(__file__))
parent = os.path.dirname(current)
sys.path.append(parent)
from pruning_methods import imp
from train_utils import baseline_training, compute_sparsity, evaluate, save_results_to_csv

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
    Main function to perform Iterative Magnitude Pruning (IMP) on ResNet-18.
    Trains on CIFAR-10 with hyperparameters from command line arguments and logs results.
    """
    set_seed(SEED)

    # --- Hyperparameters from Command Line Arguments ---
    method_name = "IMP"
    model_name = "ResNet-18"
    num_baseline_epochs = args.baseline_epochs
    num_pruning_iterations = args.pruning_iterations
    pruning_rate = args.pruning_rate
    num_fine_tune_epochs = args.fine_tune_epochs
    learning_rate = args.learning_rate
    weight_decay = args.weight_decay
    batch_size = args.batch_size

    print("--- Pruning Configuration ---")
    print(f"Method: {method_name}")
    print(f"Model: {model_name}")
    print(f"Baseline Epochs: {num_baseline_epochs}")
    print(f"Pruning Iterations: {num_pruning_iterations}")
    print(f"Pruning Rate (per iteration): {pruning_rate}")
    print(f"Fine-tune Epochs (per iteration): {num_fine_tune_epochs}")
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
    model = models.resnet18(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False) # Modified conv1 for CIFAR-10
    model.maxpool = nn.Identity() # Removed maxpool for CIFAR-10
    model = model.to(device)
    print(f"{model_name} model initialized.")

    # --- Loss, Optimizer, and Tracking ---
    criterion = nn.CrossEntropyLoss()
    # Note: Optimizer is re-initialized in the `imp` function if weights are reset.
    # Here, it's for the initial baseline training.
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    # initial_state_dict = model.state_dict() # Saved if needed for specific LTH variants, not directly used in standard IMP
    total_epochs_counter = [0]  # Mutable container to track total epochs across phases
    overall_start_time = time.time()
    print("Optimizer (Adam) and Loss (CrossEntropyLoss) initialized.")
    print("---------------------------------------")

    # --- Baseline Training (Optional) ---
    if num_baseline_epochs > 0:
        print("Starting baseline training...")
        model, baseline_time, _, _ = baseline_training(
            model, device, train_loader, test_loader, optimizer, criterion, num_baseline_epochs
        )
        total_epochs_counter[0] += num_baseline_epochs
        print(f"Baseline training finished in {baseline_time:.2f}s.")
    else:
        print("Skipping baseline training as num_baseline_epochs is 0.")
    print("---------------------------------------")

    # --- Iterative Magnitude Pruning (IMP) ---
    print(f"Starting {method_name} process...")
    # The `imp` function handles pruning and fine-tuning iterations
    model = imp(
        model=model,
        device=device,
        train_loader=train_loader,
        test_loader=test_loader,
        optimizer_class=optim.Adam, # Pass optimizer class
        initial_lr=learning_rate,   # Pass initial LR
        weight_decay_val=weight_decay, # Pass weight decay
        criterion=criterion,
        pruning_iterations=num_pruning_iterations,
        fine_tune_epochs=num_fine_tune_epochs,
        prune_rate=pruning_rate,
        total_epochs_counter=total_epochs_counter
    )
    print(f"{method_name} process finished.")
    print("---------------------------------------")

    overall_total_time = time.time() - overall_start_time

    # --- Final Evaluation and Logging ---
    print("Performing final evaluation...")
    final_loss, final_acc = evaluate(model, device, test_loader, criterion)
    final_sparsity = compute_sparsity(model) # Assumes compute_sparsity works with PyTorch Pruning masks or direct zeroing

    print("\n--- Final Results ---")
    print(f"Final Test Loss: {final_loss:.4f}")
    print(f"Final Test Accuracy: {final_acc:.2f}%")
    print(f"Final Sparsity: {final_sparsity*100:.2f}%")
    print(f"Total Training Epochs (Baseline + Fine-tuning): {total_epochs_counter[0]}")
    print(f"Total Runtime: {overall_total_time:.2f} seconds")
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
        learning_rate=learning_rate, # This is the initial LR
        weight_decay=weight_decay,
        batch_size=batch_size,
        final_acc=final_acc,
        final_loss=final_loss,
        total_time=overall_total_time,
        final_sparsity=final_sparsity
    )
    print("Results saved to all_results.csv.")
    print("---------------------------------------")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train and prune ResNet-18 with IMP on CIFAR-10")
    parser.add_argument("--baseline_epochs", type=int, default=5, help="Number of baseline training epochs before pruning starts.")
    parser.add_argument("--pruning_iterations", type=int, default=5, help="Number of pruning iterations (prune + fine-tune cycles).")
    parser.add_argument("--pruning_rate", type=float, default=0.1, help="Fraction of weights to prune per iteration.")
    parser.add_argument("--fine_tune_epochs", type=int, default=2, help="Number of fine-tuning epochs after each pruning step.")
    parser.add_argument("--learning_rate", type=float, default=0.0001, help="Initial learning rate for Adam optimizer.")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay for Adam optimizer.")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size for training and testing.")
    args = parser.parse_args()
    main(args)