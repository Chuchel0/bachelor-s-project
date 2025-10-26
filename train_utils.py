import os
import csv
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextCNN(nn.Module):
    """
    A fixed TextCNN architecture for IMDb classification.
    Hyperparameters are hardcoded for consistency.
    """
    def __init__(self, vocab_size, padding_idx):
        super().__init__()
        embedding_dim = 300
        num_filters = 256
        filter_sizes = [3, 4, 5]
        num_classes = 2
        dropout_prob = 0.5

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=embedding_dim, out_channels=num_filters, kernel_size=k)
            for k in filter_sizes
        ])
        self.dropout = nn.Dropout(dropout_prob)
        self.fc = nn.Linear(len(filter_sizes) * num_filters, num_classes)

    def forward(self, text_indices):
        embedded = self.embedding(text_indices)
        embedded = embedded.permute(0, 2, 1)
        conved_outputs = [F.relu(conv(embedded)) for conv in self.convs]
        pooled_outputs = [F.max_pool1d(conv_out, conv_out.shape[-1]).squeeze(-1)
                          for conv_out in conved_outputs]
        cat = torch.cat(pooled_outputs, dim=-1)
        dropped = self.dropout(cat)
        return self.fc(dropped)


class BiLSTMClassifier(nn.Module):
    """
    A BiLSTM classifier for sequence classification.
    Architectural hyperparameters are fixed internally.
    """
    def __init__(self, vocab_size, num_classes, padding_idx):
        super().__init__()
        embedding_dim = 200
        hidden_size = 256
        num_layers = 2
        dropout_prob = 0.5

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_size,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout_prob if num_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout_prob)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, text_indices):
        embedded = self.dropout(self.embedding(text_indices))
        outputs, (hidden, _) = self.lstm(embedded)
        hidden = self.dropout(torch.cat((hidden[-2], hidden[-1]), dim=1))
        return self.fc(hidden)


def train_epoch(model, device, train_loader, optimizer, criterion):
    """
    Train the model for a single epoch.
    """
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    avg_loss = running_loss / total
    acc = 100. * correct / total
    return avg_loss, acc


def evaluate(model, device, data_loader, criterion):
    """
    Evaluate the model on a dataset.
    """
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            total_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    avg_loss = total_loss / total
    acc = 100. * correct / total
    return avg_loss, acc


def compute_sparsity(model, use_mask=True):
    """
    Compute global sparsity across Conv2d and Linear layers.
    """
    total_params, zero_params = 0, 0
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            if use_mask and hasattr(module, 'weight_mask'):
                mask = module.weight_mask
                total_params += mask.numel()
                zero_params += torch.sum(mask == 0).item()
            else:
                w = module.weight.data
                total_params += w.numel()
                zero_params += (w == 0).sum().item()
    return zero_params / total_params if total_params > 0 else 0


def create_header():
    """
    Return CSV header for result logging.
    """
    return [
        'Line Number',
        'Method Name',
        'Model',
        'Baseline Epochs',
        'Pruning Iterations',
        'Pruning Rate',
        'Fine-tune Epochs',
        'Learning Rate',
        'Weight Decay',
        'Batch Size',
        'Final Accuracy (%)',
        'Final Loss',
        'Total Time (s)',
        'Sparsity'
    ]


def save_results_to_csv(
    method_name, model_name, num_baseline_epochs, num_pruning_iterations,
    pruning_rate, num_fine_tune_epochs, learning_rate, weight_decay,
    batch_size, final_acc, final_loss, total_time, final_sparsity
):
    """
    Append training results to a CSV file, creating header if necessary.
    """
    csv_file = 'all_results.csv'
    file_exists = os.path.isfile(csv_file)
    line_number = 1

    if file_exists:
        with open(csv_file, mode='r') as f:
            reader = csv.reader(f)
            line_number = sum(1 for _ in reader)

    with open(csv_file, mode='a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(create_header())
        writer.writerow([
            line_number,
            method_name,
            model_name,
            num_baseline_epochs,
            num_pruning_iterations,
            pruning_rate,
            num_fine_tune_epochs,
            learning_rate,
            weight_decay,
            batch_size,
            f'{final_acc:.2f}',
            f'{final_loss:.4f}',
            f'{total_time:.2f}',
            f'{final_sparsity:.4f}'
        ])


def baseline_training(model, device, train_loader, test_loader, optimizer, criterion, num_epochs):
    """
    Perform full baseline training and evaluation.
    """
    start_time = time.time()

    for epoch in range(1, num_epochs + 1):
        train_loss, train_acc = train_epoch(model, device, train_loader, optimizer, criterion)
        test_loss, test_acc = evaluate(model, device, test_loader, criterion)
        print(
            f'Epoch [{epoch}/{num_epochs}]: '
            f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | '
            f'Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%'
        )

    total_time = time.time() - start_time
    final_loss, final_acc = evaluate(model, device, test_loader, criterion)

    print(f'\nFinal Test Loss: {final_loss:.4f}, Final Test Accuracy: {final_acc:.2f}%')
    print(f'Total Training Time: {total_time:.2f} seconds')

    return model, total_time, final_loss, final_acc


def compute_sparsity_tcnn(model, use_mask=True):
    """
    Compute sparsity for TextCNN layers: Embedding, Conv1d, and Linear.
    """
    total_params, zero_params = 0, 0
    for name, module in model.named_modules():
        if isinstance(module, (nn.Embedding, nn.Conv1d, nn.Linear)):
            weight_param_name = 'weight'

            if use_mask and hasattr(module, f'{weight_param_name}_mask'):
                mask = getattr(module, f'{weight_param_name}_mask')
                total_params += mask.numel()
                zero_params += torch.sum(mask == 0).item()
            elif hasattr(module, weight_param_name):
                param = getattr(module, weight_param_name)
                if param is not None:
                    w = param.data
                    total_params += w.numel()
                    zero_params += (w == 0).sum().item()
    return zero_params / total_params if total_params > 0 else 0


def compute_sparsity_bilstm(model, use_mask=True):
    """
    Compute sparsity across BiLSTM layers: Embedding, LSTM weights/biases, and Linear.
    """
    total_params, zero_params = 0, 0

    for name, module in model.named_modules():
        parameters_to_check = []

        if isinstance(module, nn.Embedding) and hasattr(module, 'weight'):
            parameters_to_check.append((module, 'weight'))

        elif isinstance(module, nn.Linear):
            if hasattr(module, 'weight'):
                parameters_to_check.append((module, 'weight'))
            if hasattr(module, 'bias'):
                parameters_to_check.append((module, 'bias'))

        elif isinstance(module, nn.LSTM):
            for param_name, param in module.named_parameters():
                if 'weight' in param_name or 'bias' in param_name:
                    parameters_to_check.append((module, param_name))

        for sub_module, param_name in parameters_to_check:
            mask_attr_name = f'{param_name}_mask'
            orig_attr_name = f'{param_name}_orig'

            param_exists = hasattr(sub_module, param_name)
            mask_exists = hasattr(sub_module, mask_attr_name)

            if use_mask and mask_exists:
                mask = getattr(sub_module, mask_attr_name)
                total_params += mask.numel()
                zero_params += torch.sum(mask == 0).item()
            elif param_exists:
                if not use_mask and hasattr(sub_module, orig_attr_name):
                    param = getattr(sub_module, orig_attr_name)
                else:
                    param = getattr(sub_module, param_name)
                if param is not None:
                    w = param.data
                    total_params += w.numel()
                    zero_params += (w == 0).sum().item()

    return zero_params / total_params if total_params > 0 else 0
