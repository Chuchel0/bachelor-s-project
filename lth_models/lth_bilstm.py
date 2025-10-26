# lth_bilstm.py
import argparse
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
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
from pruning_methods import lth_bilstm
from train_utils import (
    BiLSTMClassifier,
    baseline_training,
    evaluate,
    save_results_to_csv,
    compute_sparsity_bilstm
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
    # Note: torch.backends.cudnn settings are not typically set for NLP models (RNNs).

def main(args):
    """
    Main function to perform Lottery Ticket Hypothesis (LTH) Pruning on BiLSTM,
    targeting Embedding, LSTM, and Linear layers using `lth_bilstm`.
    Trains on IMDb with hyperparameters from command line arguments and logs results.
    """
    set_seed(SEED)

    # --- Hyperparameters from Command Line Arguments ---
    method_name = "LTH" # Generic method name, specific function is lth_bilstm
    model_name = "BiLSTM" # Using generic name as it's a fixed architecture
    num_baseline_epochs = args.baseline_epochs
    num_pruning_iterations = args.pruning_iterations
    pruning_rate = args.pruning_rate # Applied globally to targeted layers
    num_fine_tune_epochs = args.fine_tune_epochs # Epochs for training after rewind
    learning_rate = args.learning_rate
    weight_decay = args.weight_decay
    batch_size = args.batch_size
    max_vocab_size = args.vocab_size

    print("--- Pruning Configuration ---")
    print(f"Method: {method_name} (using lth_bilstm, Emb/LSTM/Linear layers targeted)")
    print(f"Model: {model_name}")
    print(f"Baseline Epochs (initial training): {num_baseline_epochs}")
    print(f"Pruning Iterations: {num_pruning_iterations}")
    print(f"Pruning Rate (Global for targeted layers, per iteration): {pruning_rate}")
    print(f"Fine-tune/Rewind Training Epochs (per iteration): {num_fine_tune_epochs}")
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
    model = BiLSTMClassifier(
        vocab_size=actual_vocab_size,
        num_classes=2, # IMDb is binary classification
        padding_idx=pad_idx
    )
    model.to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{model_name} model initialized. Total Trainable Parameters: {total_params:,}")

    # --- Loss, Optimizer, and Tracking ---
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    total_epochs_counter = [0]
    overall_start_time = time.time()
    print("Optimizer (Adam) and Loss (CrossEntropyLoss) initialized.")
    print("---------------------------------------")

    # --- Baseline Training (Optional for LTH) ---
    if num_baseline_epochs > 0:
        print("Starting baseline training (initial full model training)...")
        model, baseline_time, _, _ = baseline_training(
            model, device, train_dataloader, test_dataloader, optimizer, criterion, num_baseline_epochs
        )
        total_epochs_counter[0] += num_baseline_epochs
        print(f"Baseline training finished in {baseline_time:.2f}s.")
    else:
        print("Skipping baseline training. LTH (lth_bilstm) will start from initial random weights.")
    print("---------------------------------------")

    # --- Lottery Ticket Hypothesis (using lth_bilstm) ---
    print(f"Starting {method_name} process (using lth_bilstm for Emb/LSTM/Linear layers)...")
    model = lth_bilstm(
        model=model,
        device=device,
        train_loader=train_dataloader,
        test_loader=test_dataloader,
        optimizer=optimizer,
        criterion=criterion,
        pruning_iterations=num_pruning_iterations,
        prune_rate=pruning_rate, # Applied to targeted layers
        fine_tune_epochs=num_fine_tune_epochs,
        total_epochs_counter=total_epochs_counter,
        rewind_to_epoch=0 # Standard LTH rewinds to epoch 0
    )
    print(f"{method_name} process (using lth_bilstm) finished.")
    print("---------------------------------------")

    overall_total_time = time.time() - overall_start_time

    # --- Final Evaluation and Logging ---
    print("Performing final evaluation...")
    final_loss, final_acc = evaluate(model, device, test_dataloader, criterion)
    # lth_bilstm calls prune.remove() on the targeted layers.
    final_sparsity = compute_sparsity_bilstm(model, use_mask=False)

    print("\n--- Final Results ---")
    print(f"Final Test Loss: {final_loss:.4f}")
    print(f"Final Test Accuracy: {final_acc:.2f}%")
    print(f"Final Sparsity (Emb/LSTM/Linear pruned): {final_sparsity*100:.2f}%")
    print(f"Total Training Epochs (Baseline + Rewind/Fine-tuning): {total_epochs_counter[0]}")
    print(f"Total Runtime: {overall_total_time:.2f} seconds")
    print("---------------------------------------")

    # --- Save Results to CSV ---
    print("Saving results...")
    save_results_to_csv(
        method_name=method_name, # Could be "LTH_BiLSTM_Global"
        model_name=model_name,   # Or "BiLSTM_Fixed"
        num_baseline_epochs=num_baseline_epochs,
        num_pruning_iterations=num_pruning_iterations,
        pruning_rate=pruning_rate,
        num_fine_tune_epochs=num_fine_tune_epochs,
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
    parser = argparse.ArgumentParser(description="Train and prune BiLSTM (Emb/LSTM/Linear) with LTH on IMDb")
    parser.add_argument("--baseline_epochs", type=int, default=2, help="Initial training epochs (0 for LTH from random init).")
    parser.add_argument("--pruning_iterations", type=int, default=3, help="Number of LTH iterations.")
    parser.add_argument("--pruning_rate", type=float, default=0.2, help="Pruning rate per LTH iteration for targeted layers.")
    parser.add_argument("--fine_tune_epochs", type=int, default=5, help="Epochs to train rewound model per LTH iteration.")
    parser.add_argument("--learning_rate", type=float, default=1e-3, help="Learning rate for Adam optimizer.")
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="Weight decay for Adam optimizer.")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for training and testing.")
    parser.add_argument("--vocab_size", type=int, default=25000, help="Maximum vocabulary size.")
    args = parser.parse_args()
    main(args)