# set_resnet18.py
import argparse
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import torch.optim as optim
import torchvision
import torchvision.models as models
import torchvision.transforms as transforms

# Path setup for local imports
current = os.path.dirname(os.path.realpath(__file__))
parent = os.path.dirname(current)
sys.path.append(parent)
from pruning_methods import set_fn
from train_utils import compute_sparsity, evaluate, save_results_to_csv, train_epoch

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

def apply_initial_sparsity(model, sparsity_level, verbose=False):
    """
    Applies initial sparsity to Conv2d and Linear layers by zeroing out
    the smallest magnitude weights and making this pruning permanent.
    Then, re-applies identity pruning to prepare for SET.
    """
    print(f"Applying initial sparsity of {sparsity_level*100:.2f}%...")
    device = next(model.parameters()).device
    for module_name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            if hasattr(module, 'weight') and module.weight is not None:
                if verbose: print(f"  - Processing module: {module_name} ({type(module).__name__})")
                # 1. Make pruning permanent by magnitude
                prune.l1_unstructured(module, name='weight', amount=sparsity_level)
                prune.remove(module, 'weight') # Make it permanent
                if verbose: print(f"    - Initial L1 unstructured pruning applied and made permanent.")

                # 2. Re-apply identity pruning to re-introduce mask and weight_orig for SET
                # This is crucial if set_fn expects a masked module
                prune.identity(module, name='weight')
                if verbose: print(f"    - Identity pruning re-applied for SET compatibility.")
            elif verbose:
                print(f"  - Skipping module {module_name}: No 'weight' attribute or weight is None.")
    current_sparsity = compute_sparsity(model, use_mask=True) # Check sparsity based on current mask
    print(f"Initial sparsity application finished. Current sparsity (from mask): {current_sparsity*100:.2f}%")


def main(args):
    """
    Main function to perform Iterative Sparse Evolutionary Training (SET) on ResNet-18.
    Model is initialized sparse. SET is applied in iterations, each followed by fine-tuning.
    Trains on CIFAR-10 with hyperparameters from command line arguments.
    """
    set_seed(SEED)

    # --- Hyperparameters from Command Line Arguments ---
    method_name = "SET"
    model_name = "ResNet-18"
    num_pruning_iterations = args.pruning_iterations # SET iterations
    pruning_rate = args.pruning_rate # Rate for initial sparsity and SET's internal mechanism
    num_fine_tune_epochs_per_iteration = args.fine_tune_epochs
    learning_rate = args.learning_rate
    weight_decay = args.weight_decay
    batch_size = args.batch_size

    print("--- Pruning Configuration ---")
    print(f"Method: {method_name}")
    print(f"Model: {model_name}")
    print(f"SET Iterations: {num_pruning_iterations}")
    print(f"Pruning Rate (for initial sparsity & SET function): {pruning_rate}")
    print(f"Fine-tune Epochs (per SET iteration): {num_fine_tune_epochs_per_iteration}")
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

    # --- Model Initialization and Initial Sparsity ---
    print(f"Initializing {model_name} model...")
    model = models.resnet18(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False) # CIFAR-10 adjustment
    model.maxpool = nn.Identity() # CIFAR-10 adjustment
    model = model.to(device)
    print(f"{model_name} model initialized.")

    apply_initial_sparsity(model, pruning_rate, verbose=True) # Apply and re-mask for SET
    print("---------------------------------------")

    # --- Loss, Optimizer, and Tracking ---
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    total_epochs_trained_counter = [0]  # Mutable container for total fine-tuning epochs
    overall_start_time = time.time()
    print("Optimizer (Adam) and Loss (CrossEntropyLoss) initialized.")
    print("---------------------------------------")

    # --- Iterative Sparse Evolutionary Training (SET) ---
    print(f"Starting {method_name} iterative process...")
    for iteration in range(1, num_pruning_iterations + 1):
        print(f"\n--- SET Iteration {iteration}/{num_pruning_iterations} ---")

        # Apply SET function (prunes some, regrows some, maintaining overall sparsity)
        # The `pruning_rate` here is used by `set_fn` for its internal mechanism of how many connections to change.
        model = set_fn(
            model=model,
            zeta=pruning_rate, # Fraction of connections to change (prune and regrow)
            epsilon=1e-8, # Small value for topology update
            device=device # Pass device to set_fn
        )
        sparsity_after_set_step = compute_sparsity(model, use_mask=True)
        print(f"Sparsity after SET step {iteration}: {sparsity_after_set_step*100:.2f}%")

        # Fine-tune the model for a number of epochs
        print(f"Fine-tuning after SET Iteration {iteration} for {num_fine_tune_epochs_per_iteration} epochs...")
        for epoch in range(1, num_fine_tune_epochs_per_iteration + 1):
            train_loss, train_acc = train_epoch(model, device, train_loader, optimizer, criterion)
            test_loss, test_acc = evaluate(model, device, test_loader, criterion)
            total_epochs_trained_counter[0] += 1
            print(f'  Fine-tune Epoch [{epoch}/{num_fine_tune_epochs_per_iteration}]: Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}% | Test Loss: {test_loss:.4f}, Acc: {test_acc:.2f}%')

    print(f"{method_name} iterative process finished.")
    print("---------------------------------------")

    overall_total_time = time.time() - overall_start_time

    # --- Final Evaluation and Logging ---
    print("Performing final evaluation...")
    final_loss, final_acc = evaluate(model, device, test_loader, criterion)
    # For SET, sparsity is usually computed based on the mask, as masks are actively managed.
    final_sparsity = compute_sparsity(model, use_mask=True)

    print("\n--- Final Results ---")
    print(f"Final Test Loss: {final_loss:.4f}")
    print(f"Final Test Accuracy: {final_acc:.2f}%")
    print(f"Final Sparsity (from mask): {final_sparsity*100:.2f}%")
    print(f"Total Fine-tuning Epochs: {total_epochs_trained_counter[0]}")
    print(f"Total Runtime: {overall_total_time:.2f} seconds")
    print("---------------------------------------")

    # --- Save Results to CSV ---
    print("Saving results...")
    save_results_to_csv(
        method_name=method_name,
        model_name=model_name,
        num_baseline_epochs=0, # SET starts sparse, no traditional baseline training phase
        num_pruning_iterations=num_pruning_iterations, # Number of SET iterations
        pruning_rate=pruning_rate, # Rate used by SET
        num_fine_tune_epochs=num_fine_tune_epochs_per_iteration, # Epochs per SET iteration
        learning_rate=learning_rate,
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
    parser = argparse.ArgumentParser(description="Train and prune ResNet-18 with Iterative SET on CIFAR-10")
    parser.add_argument("--pruning_iterations", type=int, default=5, help="Number of SET iterations (SET function call + fine-tuning).")
    parser.add_argument("--pruning_rate", type=float, default=0.2, help="Fraction for initial sparsity and for SET's internal connection changes.")
    parser.add_argument("--fine_tune_epochs", type=int, default=7, help="Number of fine-tuning epochs after each SET iteration.")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="Learning rate for Adam optimizer.")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay for Adam optimizer.")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for training and testing.")
    args = parser.parse_args()
    main(args)