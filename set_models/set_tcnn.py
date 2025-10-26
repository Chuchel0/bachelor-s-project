# set_tcnn.py
import argparse
import math # Not strictly needed for this refactored version but kept if apply_initial_sparsity used it.
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import torch.optim as optim
import torchtext; torchtext.disable_torchtext_deprecation_warning()
from datasets import load_dataset
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator

# Path setup for local imports
current = os.path.dirname(os.path.realpath(__file__))
parent = os.path.dirname(current)
sys.path.append(parent)
from pruning_methods import set_fn_tcnn
from train_utils import (
    TextCNN,
    compute_sparsity_tcnn,
    evaluate,
    save_results_to_csv,
    train_epoch
)

# --- Constants for Reproducibility ---
SEED = 42

def set_seed(seed_value=SEED):
    """Sets the random seed for reproducibility across different libraries."""
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)
    np.random.seed(seed_value)
    random.seed(seed_value)
    # Note: torch.backends.cudnn settings are not typically set for NLP models.

def apply_initial_sparsity_embedding_only(model, sparsity_level, verbose=False):
    """
    Applies initial L1 unstructured pruning to the Embedding layer and makes it permanent.
    Then, re-applies identity pruning to the Embedding layer to prepare for SET.
    """
    print(f"Applying initial sparsity of {sparsity_level*100:.2f}% to Embedding layer...")
    applied_to_embedding = False
    for name, module in model.named_modules():
        if isinstance(module, nn.Embedding):
            if verbose: print(f"  - Targeting module: {name} (Embedding)")
            applied_to_embedding = True
            if hasattr(module, 'weight') and module.weight is not None:
                try:
                    # 1. Apply L1 unstructured pruning and make it permanent
                    prune.l1_unstructured(module, name='weight', amount=sparsity_level)
                    prune.remove(module, 'weight') # This makes the pruning permanent
                    if verbose: print(f"    - Initial L1 unstructured pruning applied and made permanent.")

                    # 2. Re-apply identity pruning to re-introduce mask and weight_orig for SET
                    # This is crucial because set_fn_tcnn expects a masked embedding layer
                    prune.identity(module, name='weight')
                    if verbose: print(f"    - Identity pruning re-applied for SET compatibility.")
                except Exception as e:
                    print(f"    - Error during initial sparsity for {name}: {e}")
            elif verbose:
                print(f"    - Skipping {name}: No 'weight' attribute or weight is None.")
            break # Process only the first embedding layer found
    if not applied_to_embedding:
         print("  - Warning: No Embedding layer found to apply initial sparsity.")
    current_sparsity = compute_sparsity_tcnn(model, use_mask=True) # Check sparsity based on current mask
    print(f"Initial sparsity application finished. Current overall sparsity (from mask): {current_sparsity*100:.2f}%")


def main(args):
    """
    Main function for Iterative Sparse Evolutionary Training (SET) on TextCNN's Embedding layer.
    Model's embedding layer is initialized sparse. SET is applied iteratively.
    Trains on IMDb with hyperparameters from command line arguments.
    """
    set_seed(SEED)

    # --- Hyperparameters from Command Line Arguments ---
    method_name = "SET"
    model_name = "TextCNN"
    num_pruning_iterations = args.pruning_iterations
    pruning_rate = args.pruning_rate # Rate for initial sparsity and SET's internal mechanism (Emb only)
    num_fine_tune_epochs_per_iteration = args.fine_tune_epochs
    learning_rate = args.learning_rate
    weight_decay = args.weight_decay
    batch_size = args.batch_size
    max_vocab_size = args.vocab_size

    print("--- Pruning Configuration ---")
    print(f"Method: {method_name} (Targeting Embedding layer)")
    print(f"Model: {model_name}")
    print(f"SET Iterations: {num_pruning_iterations}")
    print(f"Pruning Rate (for initial Emb sparsity & SET function): {pruning_rate}")
    print(f"Fine-tune Epochs (per SET iteration): {num_fine_tune_epochs_per_iteration}")
    print(f"Learning Rate: {learning_rate}")
    print(f"Weight Decay: {weight_decay}")
    print(f"Batch Size: {batch_size}")
    print(f"Max Vocab Size (for building): {max_vocab_size}")
    print("---------------------------------------")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # --- Data Preparation (IMDb via Hugging Face datasets) ---
    print("Loading IMDb dataset...")
    try:
        raw_datasets = load_dataset("imdb")
        print("IMDb dataset loaded.")
    except Exception as e:
        print(f"Error loading IMDb dataset: {e}")
        sys.exit(1)

    tokenizer = get_tokenizer('basic_english')
    def yield_tokens_hf(data_split):
        for example in data_split:
            yield tokenizer(example['text'])
    print("Building vocabulary from training split...")
    vocab = build_vocab_from_iterator(
        yield_tokens_hf(raw_datasets['train']),
        specials=["<unk>", "<pad>"],
        max_tokens=max_vocab_size
    )
    vocab.set_default_index(vocab["<unk>"])
    pad_idx = vocab["<pad>"]
    actual_vocab_size = len(vocab)
    print(f"Actual vocabulary size: {actual_vocab_size}")
    print(f"Index for '<pad>': {pad_idx}")

    def preprocess_function(examples):
        token_ids = [vocab(tokenizer(text)) for text in examples['text']]
        return {'input_ids': token_ids, 'labels': examples['label']}
    print("Applying preprocessing to dataset splits...")
    processed_datasets = raw_datasets.map(
        preprocess_function, batched=True, remove_columns=raw_datasets["train"].column_names
    )
    print("Preprocessing complete.")

    def collate_batch_hf(batch):
        label_list, text_list = [], []
        for example in batch:
             label_list.append(example['labels'])
             processed_text = torch.tensor(example['input_ids'], dtype=torch.int64)
             text_list.append(processed_text)
        padded_texts = pad_sequence(text_list, batch_first=True, padding_value=pad_idx)
        labels = torch.tensor(label_list, dtype=torch.int64)
        return padded_texts, labels
    train_dataloader = DataLoader(
        processed_datasets["train"], batch_size=batch_size, shuffle=True, collate_fn=collate_batch_hf
    )
    test_dataloader = DataLoader(
        processed_datasets["test"], batch_size=batch_size, shuffle=False, collate_fn=collate_batch_hf
    )
    print("DataLoaders created.")
    print("---------------------------------------")

    # --- Model Initialization and Initial Sparsity ---
    print(f"Initializing {model_name} model...")
    model = TextCNN(vocab_size=actual_vocab_size, padding_idx=pad_idx)
    model.to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{model_name} model initialized. Total Trainable Parameters: {total_params:,}")

    apply_initial_sparsity_embedding_only(model, pruning_rate, verbose=True)
    print("---------------------------------------")

    # --- Loss, Optimizer, and Tracking ---
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    total_epochs_trained_counter = [0]
    overall_start_time = time.time()
    print("Optimizer (Adam) and Loss (CrossEntropyLoss) initialized.")
    print("---------------------------------------")

    # --- Iterative Sparse Evolutionary Training (SET) for Embedding Layer ---
    print(f"Starting {method_name} iterative process (Embedding layer)...")
    for iteration in range(1, num_pruning_iterations + 1):
        print(f"\n--- SET Iteration {iteration}/{num_pruning_iterations} (Embedding layer) ---")

        # Apply SET function to the embedding layer
        model = set_fn_tcnn(model, pruning_rate, verbose=True) # pruning_rate is zeta for set_fn_tcnn
        sparsity_after_set_step = compute_sparsity_tcnn(model, use_mask=True)
        print(f"Overall sparsity after SET step {iteration}: {sparsity_after_set_step*100:.2f}%")

        print(f"Fine-tuning after SET Iteration {iteration} for {num_fine_tune_epochs_per_iteration} epochs...")
        for epoch in range(1, num_fine_tune_epochs_per_iteration + 1):
            train_loss, train_acc = train_epoch(model, device, train_dataloader, optimizer, criterion)
            test_loss, test_acc = evaluate(model, device, test_dataloader, criterion)
            total_epochs_trained_counter[0] += 1
            print(f'  Fine-tune Epoch [{epoch}/{num_fine_tune_epochs_per_iteration}]: Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}% | Test Loss: {test_loss:.4f}, Acc: {test_acc:.2f}%')

    print(f"{method_name} iterative process (Embedding layer) finished.")
    print("---------------------------------------")

    overall_total_time = time.time() - overall_start_time

    # --- Final Evaluation and Logging ---
    print("Performing final evaluation...")
    final_loss, final_acc = evaluate(model, device, test_dataloader, criterion)
    final_sparsity = compute_sparsity_tcnn(model, use_mask=True) # SET maintains masks

    print("\n--- Final Results ---")
    print(f"Final Test Loss: {final_loss:.4f}")
    print(f"Final Test Accuracy: {final_acc:.2f}%")
    print(f"Final Sparsity (from mask, TextCNN specific): {final_sparsity*100:.2f}%")
    print(f"Total Fine-tuning Epochs: {total_epochs_trained_counter[0]}")
    print(f"Total Runtime: {overall_total_time:.2f} seconds")
    print("---------------------------------------")

    # --- Save Results to CSV ---
    print("Saving results...")
    save_results_to_csv(
        method_name=method_name,
        model_name=model_name,
        num_baseline_epochs=0,
        num_pruning_iterations=num_pruning_iterations,
        pruning_rate=pruning_rate,
        num_fine_tune_epochs=num_fine_tune_epochs_per_iteration,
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
    parser = argparse.ArgumentParser(description="Train and prune TextCNN (Embedding layer) with Iterative SET on IMDb")
    parser.add_argument("--pruning_iterations", type=int, default=5, help="Number of SET iterations.")
    parser.add_argument("--pruning_rate", type=float, default=0.1, help="Fraction for initial Emb sparsity and SET Emb connection changes.")
    parser.add_argument("--fine_tune_epochs", type=int, default=3, help="Number of fine-tuning epochs after each SET iteration.")
    parser.add_argument("--learning_rate", type=float, default=1e-3, help="Learning rate for Adam optimizer.")
    parser.add_argument("--weight_decay", type=float, default=0, help="Weight decay for Adam optimizer.")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for training and testing.")
    parser.add_argument("--vocab_size", type=int, default=25000, help="Maximum vocabulary size.")
    args = parser.parse_args()
    main(args)