# baseline_bilstm.py
import argparse
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchtext; torchtext.disable_torchtext_deprecation_warning() # Specific placement for torchtext warning
from datasets import load_dataset
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator

# Path setup for train_utils
current = os.path.dirname(os.path.realpath(__file__))
parent = os.path.dirname(current)
sys.path.append(parent)
from train_utils import (
    BiLSTMClassifier,
    train_epoch,
    evaluate,
    save_results_to_csv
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

def main(args):
    """
    Main function to train the BiLSTM model on IMDb dataset (Baseline).
    Hyperparameters are configured via command line arguments.
    """
    set_seed(SEED)

    # --- Hyperparameters from Command Line Arguments ---
    num_epochs = args.epochs
    learning_rate = args.learning_rate
    weight_decay = args.weight_decay
    batch_size = args.batch_size
    max_vocab_size = args.vocab_size # Max size for vocabulary building

    # --- Fixed Training Parameters ---
    method_name = "Baseline"
    model_name = "BiLSTM"
    # Parameters for save_results_to_csv, specific to baseline
    num_baseline_epochs = num_epochs
    num_pruning_iterations = 0
    pruning_rate = 0.0
    num_fine_tune_epochs = 0

    print("--- Baseline Training Configuration ---")
    print(f"Method: {method_name}")
    print(f"Model: {model_name}")
    print(f"Epochs: {num_epochs}")
    print(f"Learning Rate: {learning_rate}")
    print(f"Weight Decay: {weight_decay}")
    print(f"Batch Size: {batch_size}")
    print(f"Max Vocab Size (for building): {max_vocab_size}")
    print("---------------------------------------")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # --- Data Preparation (Using Hugging Face datasets) ---
    print("--- Data Preparation (IMDb via Hugging Face datasets) ---")
    try:
        print("Loading IMDb dataset...")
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
    actual_vocab_size = len(vocab) # Actual size after building
    print(f"Actual vocabulary size: {actual_vocab_size}")
    print(f"Index for '<pad>': {pad_idx}")

    def preprocess_function(examples):
        token_ids = [vocab(tokenizer(text)) for text in examples['text']]
        return {'input_ids': token_ids, 'labels': examples['label']}

    print("Applying preprocessing to dataset splits...")
    processed_datasets = raw_datasets.map(
        preprocess_function,
        batched=True,
        remove_columns=raw_datasets["train"].column_names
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

    train_dataloader = DataLoader(processed_datasets["train"], batch_size=batch_size,
                                  shuffle=True, collate_fn=collate_batch_hf)
    test_dataloader = DataLoader(processed_datasets["test"], batch_size=batch_size,
                                 shuffle=False, collate_fn=collate_batch_hf)
    print("DataLoaders created.")
    print("---------------------------------------")

    # --- Model Initialization ---
    print(f"Initializing {model_name} model...")
    # BiLSTMClassifier architecture is defined in train_utils.py
    model = BiLSTMClassifier(
        vocab_size=actual_vocab_size, # Use actual vocab size
        num_classes=2, # IMDb is binary classification (positive/negative)
        padding_idx=pad_idx
        # Other architectural params (embedding_dim, hidden_size, num_layers, dropout) are fixed in BiLSTMClassifier class
    )
    model.to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{model_name} model initialized. Total Trainable Parameters: {total_params:,}")
    print("---------------------------------------")

    # --- Loss Function and Optimizer ---
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    print("Optimizer (Adam) and Loss (CrossEntropyLoss) initialized.")
    print("---------------------------------------")

    # --- Training Loop ---
    print("Starting training...")
    start_time = time.time()

    for epoch in range(1, num_epochs + 1):
        epoch_start_time = time.time()
        train_loss, train_acc = train_epoch(model, device, train_dataloader, optimizer, criterion)
        test_loss, test_acc = evaluate(model, device, test_dataloader, criterion)
        epoch_duration = time.time() - epoch_start_time
        print(f'Epoch [{epoch}/{num_epochs}]: '
              f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | '
              f'Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}% | '
              f'Duration: {epoch_duration:.2f}s')

    total_training_time = time.time() - start_time
    print("Training finished.")
    print(f"Total Training Time: {total_training_time:.2f} seconds")
    print("---------------------------------------")

    # --- Final Evaluation ---
    print("Performing final evaluation on test set...")
    final_loss, final_acc = evaluate(model, device, test_dataloader, criterion)
    print(f"Final Test Loss: {final_loss:.4f}")
    print(f"Final Test Accuracy: {final_acc:.2f}%")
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
        total_time=total_training_time,
        final_sparsity=0.0 # Sparsity is 0 for baseline
    )
    print("Results saved to all_results.csv.")
    print("---------------------------------------")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train BiLSTM on IMDb Dataset (Baseline)")
    parser.add_argument("--epochs", type=int, default=7, help="Number of training epochs.")
    parser.add_argument("--learning_rate", type=float, default=1e-3, help="Learning rate for Adam optimizer.")
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="Weight decay for Adam optimizer.")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for training and testing.")
    parser.add_argument("--vocab_size", type=int, default=25000, help="Maximum vocabulary size for building vocabulary.")
    args = parser.parse_args()
    main(args)