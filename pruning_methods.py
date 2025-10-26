import os
import sys
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

# Add project root to sys.path
current = os.path.dirname(os.path.realpath(__file__))
parent = os.path.dirname(current)
sys.path.append(parent)

from train_utils import (
    train_epoch,
    evaluate,
    compute_sparsity,
    compute_sparsity_tcnn,
    compute_sparsity_bilstm
)

def imp(model, device, train_loader, test_loader, optimizer, criterion,
        pruning_iterations, fine_tune_epochs, prune_rate, total_epochs_counter):
    """
    Iterative Magnitude-Based Pruning (IMP) for Linear and Conv2D layers.
    """
    print("\n--- IMP Pruning ---")

    modules_to_prune = [
        (m, 'weight') for _, m in model.named_modules()
        if isinstance(m, (nn.Linear, nn.Conv2d))
    ]

    for iteration in range(pruning_iterations):
        print(f"\n--- Pruning Iteration {iteration+1}/{pruning_iterations} ---")
        prune.global_unstructured(
            modules_to_prune,
            pruning_method=prune.L1Unstructured,
            amount=prune_rate,
        )

        print(f"Fine-tuning pruned model for {fine_tune_epochs} epochs...")
        for epoch in range(1, fine_tune_epochs + 1):
            train_loss, train_acc = train_epoch(model, device, train_loader, optimizer, criterion)
            test_loss, test_acc = evaluate(model, device, test_loader, criterion)
            total_epochs_counter[0] += 1
            print(f'Epoch [{epoch}/{fine_tune_epochs}] | '
                  f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | '
                  f'Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%')

    for module, name in modules_to_prune:
        prune.remove(module, name)

    return model


def imp_tcnn(model, device, train_loader, test_loader, optimizer, criterion,
             pruning_iterations, fine_tune_epochs, prune_rate, total_epochs_counter):
    """
    IMP for TextCNN: Prunes only the Embedding layer.
    """
    print("\n--- IMP Pruning (TextCNN - Embedding Only) ---")

    modules_to_prune = [
        (m, 'weight') for name, m in model.named_modules()
        if isinstance(m, nn.Embedding) and hasattr(m, 'weight')
    ]

    if not modules_to_prune:
        print("Warning: No Embedding layer found to prune.")
        return model

    for iteration in range(pruning_iterations):
        print(f"\n--- Pruning Iteration {iteration+1}/{pruning_iterations} ---")
        prune.global_unstructured(
            modules_to_prune,
            pruning_method=prune.L1Unstructured,
            amount=prune_rate,
        )

        sparsity = compute_sparsity_tcnn(model, use_mask=True)
        print(f"Sparsity (Embedding): {sparsity * 100:.2f}%")

        print(f"Fine-tuning for {fine_tune_epochs} epochs...")
        for epoch in range(1, fine_tune_epochs + 1):
            train_loss, train_acc = train_epoch(model, device, train_loader, optimizer, criterion)
            test_loss, test_acc = evaluate(model, device, test_loader, criterion)
            total_epochs_counter[0] += 1
            print(f'Epoch [{epoch}/{fine_tune_epochs}] | '
                  f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | '
                  f'Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%')

    for module, name in modules_to_prune:
        if prune.is_pruned(module):
            prune.remove(module, name)

    print("Pruning made permanent.")
    return model


def imp_bilstm(model, device, train_loader, test_loader, optimizer, criterion,
               pruning_iterations, fine_tune_epochs, prune_rate, total_epochs_counter):
    """
    IMP for BiLSTM models: Prunes Embedding, LSTM weights/biases, and Linear layers.
    """
    print("\n--- IMP Pruning (BiLSTM) ---")

    parameters_to_prune = []

    for name, module in model.named_modules():
        if isinstance(module, nn.Embedding) and hasattr(module, 'weight'):
            parameters_to_prune.append((module, 'weight'))
        elif isinstance(module, nn.Linear):
            if module.weight is not None:
                parameters_to_prune.append((module, 'weight'))
            if module.bias is not None:
                parameters_to_prune.append((module, 'bias'))
        elif isinstance(module, nn.LSTM):
            for param_name, _ in module.named_parameters():
                if 'weight' in param_name or 'bias' in param_name:
                    parameters_to_prune.append((module, param_name))

    if not parameters_to_prune:
        print("Warning: No parameters found to prune.")
        return model

    for iteration in range(pruning_iterations):
        print(f"\n--- Pruning Iteration {iteration+1}/{pruning_iterations} ---")
        prune.global_unstructured(
            parameters_to_prune,
            pruning_method=prune.L1Unstructured,
            amount=prune_rate,
        )

        sparsity = compute_sparsity_bilstm(model, use_mask=True)
        print(f"Sparsity: {sparsity * 100:.2f}%")

        print(f"Fine-tuning for {fine_tune_epochs} epochs...")
        for epoch in range(1, fine_tune_epochs + 1):
            train_loss, train_acc = train_epoch(model, device, train_loader, optimizer, criterion)
            test_loss, test_acc = evaluate(model, device, test_loader, criterion)
            total_epochs_counter[0] += 1
            print(f'Epoch [{epoch}/{fine_tune_epochs}] | '
                  f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | '
                  f'Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%')

    removed, failed = 0, 0
    for module, name in parameters_to_prune:
        try:
            if hasattr(module, f"{name}_mask"):
                prune.remove(module, name)
                removed += 1
        except Exception:
            failed += 1

    print(f"Removed pruning reparameterization from {removed} parameters.")
    if failed > 0:
        print(f"Warning: Failed to remove pruning from {failed} parameters.")

    return model


def inp(model, device, train_loader, test_loader, optimizer, criterion,
        pruning_iterations, fine_tune_epochs, prune_rate, total_epochs_counter):
    """
    Iterative Neuron Pruning (INP) for Linear and Conv2D layers using Ln structured pruning.
    """
    print("\n--- INP Pruning ---")

    for prune_iter in range(1, pruning_iterations + 1):
        print(f"\n--- INP Iteration {prune_iter}/{pruning_iterations} ---")

        for module in model.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)) and hasattr(module, 'weight'):
                prune.ln_structured(module, name='weight', amount=prune_rate, n=2, dim=0)

        sparsity = compute_sparsity(model)
        print(f"Structured pruning applied. Sparsity: {sparsity * 100:.2f}%")

        for epoch in range(1, fine_tune_epochs + 1):
            train_loss, train_acc = train_epoch(model, device, train_loader, optimizer, criterion)
            test_loss, test_acc = evaluate(model, device, test_loader, criterion)
            total_epochs_counter[0] += 1
            print(f'Epoch [{epoch}/{fine_tune_epochs}] | '
                  f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | '
                  f'Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%')

        print(f"End of INP Iteration {prune_iter} | Sparsity: {compute_sparsity(model) * 100:.2f}%")

    return model


def inp_tcnn(model, device, train_loader, test_loader, optimizer, criterion,
             pruning_iterations, fine_tune_epochs, prune_rate, total_epochs_counter):
    """
    Iterative Neuron/Filter/Embedding Pruning (INP) for TextCNN.
    Targets Embedding, Conv1d, and Linear layers using layer-wise Ln structured pruning (dim=0).
    Does NOT make pruning permanent (no prune.remove()).
    """
    print("\n--- INP Pruning ---")

    for prune_iter in range(1, pruning_iterations + 1):
        print(f"\n--- Neuron Pruning Iteration {prune_iter}/{pruning_iterations} ---")
        print(f"Applying structured pruning (L2, amount={prune_rate*100:.1f}%) per layer...")

        for name, module in model.named_modules():
            if isinstance(module, (nn.Embedding, nn.Conv1d)) and hasattr(module, 'weight'):
                try:
                    prune.ln_structured(module, name='weight', amount=prune_rate, n=2, dim=0)
                    print(f"  - Pruned layer: {name} ({type(module).__name__})")
                except Exception as e:
                    print(f"  - Could not prune layer {name} ({type(module).__name__}): {e}")

        current_sparsity = compute_sparsity_tcnn(model, use_mask=True)
        print(f"Sparsity after pruning iteration {prune_iter}: {current_sparsity*100:.2f}%")

        print(f"Fine-tuning after INP Iteration {prune_iter} for {fine_tune_epochs} epochs...")
        for epoch in range(1, fine_tune_epochs + 1):
            train_loss, train_acc = train_epoch(model, device, train_loader, optimizer, criterion)
            test_loss, test_acc = evaluate(model, device, test_loader, criterion)
            total_epochs_counter[0] += 1
            print(f"INP Iteration {prune_iter} - Fine-tune Epoch [{epoch}/{fine_tune_epochs}]: "
                  f"Train Loss = {train_loss:.4f}, Train Acc = {train_acc:.2f}% | "
                  f"Test Loss = {test_loss:.4f}, Test Acc = {test_acc:.2f}%")

        current_sparsity = compute_sparsity_tcnn(model, use_mask=True)
        print(f"After INP Iteration {prune_iter} fine-tuning: Test Loss = {test_loss:.4f}, "
              f"Test Acc = {test_acc:.2f}%, Sparsity = {current_sparsity*100:.2f}%")

    return model


def inp_bilstm(model, device, train_loader, test_loader, optimizer, criterion,
               pruning_iterations, fine_tune_epochs, prune_rate, total_epochs_counter):
    """
    Iterative Neuron/Embedding Pruning (INP) for BiLSTM models.
    Targets Embedding, LSTM weights (ih/hh), and Linear layers using layer-wise Ln structured pruning (dim=0).
    Does NOT make pruning permanent (no prune.remove()).
    """
    print("\n--- INP Pruning (BiLSTM Version) ---")

    for prune_iter in range(1, pruning_iterations + 1):
        print(f"\n--- Neuron/Embedding Pruning Iteration {prune_iter}/{pruning_iterations} ---")
        print(f"Applying structured pruning (L2, amount={prune_rate*100:.1f}%) per layer/parameter...")

        for name, module in model.named_modules():
            params_to_prune = []

            if isinstance(module, nn.Embedding) and hasattr(module, 'weight') and module.weight is not None:
                params_to_prune.append('weight')
            elif isinstance(module, nn.Linear) and hasattr(module, 'weight') and module.weight is not None:
                params_to_prune.append('weight')
            elif isinstance(module, nn.LSTM):
                for param_name, param in module.named_parameters():
                    if 'weight' in param_name:
                        params_to_prune.append(param_name)

            for param_name in params_to_prune:
                try:
                    prune.ln_structured(module, name=param_name, amount=prune_rate, n=2, dim=0)
                    print(f"  - Pruned: {name}.{param_name} ({type(module).__name__})")
                except Exception as e:
                    print(f"  - Could not prune {name}.{param_name} ({type(module).__name__}): {e}")

        current_sparsity = compute_sparsity_bilstm(model, use_mask=True)
        print(f"Sparsity after pruning iteration {prune_iter}: {current_sparsity*100:.2f}%")

        print(f"Fine-tuning after INP Iteration {prune_iter} for {fine_tune_epochs} epochs...")
        for epoch in range(1, fine_tune_epochs + 1):
            train_loss, train_acc = train_epoch(model, device, train_loader, optimizer, criterion)
            test_loss, test_acc = evaluate(model, device, test_loader, criterion)
            total_epochs_counter[0] += 1
            print(f"INP Iteration {prune_iter} - Fine-tune Epoch [{epoch}/{fine_tune_epochs}]: "
                  f"Train Loss = {train_loss:.4f}, Train Acc = {train_acc:.2f}% | "
                  f"Test Loss = {test_loss:.4f}, Test Acc = {test_acc:.2f}%")

        current_sparsity = compute_sparsity_bilstm(model, use_mask=True)
        print(f"After INP Iteration {prune_iter} fine-tuning: Test Loss = {test_loss:.4f}, "
              f"Test Acc = {test_acc:.2f}%, Sparsity = {current_sparsity*100:.2f}%")

    return model


def iap(model, device, train_loader, test_loader, optimizer, criterion,
        pruning_iterations, fine_tune_epochs, prune_rate, total_epochs_counter):
    """
    Iterative Activation-based Pruning (IAP) for Conv2d and Linear layers.
    Prunes neurons based on their average activation magnitudes.
    """

    def create_mask(module, scores, threshold):
        mask = torch.ones_like(module.weight)
        for i in range(module.weight.shape[0]):
            if scores[i] < threshold:
                if isinstance(module, nn.Linear):
                    mask[i, :] = 0
                elif isinstance(module, nn.Conv2d):
                    mask[i, :, :, :] = 0
        return mask

    for prune_iter in range(1, pruning_iterations + 1):
        print(f"\n--- IAP Iteration {prune_iter}/{pruning_iterations} ---")

        activation_sums = {}
        activation_counts = {}
        hooks = []

        def get_hook(module_name):
            def hook(module, input, output):
                if output.dim() > 2:
                    activations = output.detach().abs().mean(dim=[0, 2, 3])
                else:
                    activations = output.detach().abs().mean(dim=0)
                if module_name in activation_sums:
                    activation_sums[module_name] += activations
                    activation_counts[module_name] += 1
                else:
                    activation_sums[module_name] = activations.clone()
                    activation_counts[module_name] = 1
            return hook

        # Register hooks
        for i, module in enumerate(model.modules()):
            if isinstance(module, (nn.Conv2d, nn.Linear)) and hasattr(module, 'weight'):
                name = f"module_{i}"
                hook = module.register_forward_hook(get_hook(name))
                hooks.append((name, module, hook))

        # Collect activation statistics from 10 batches
        for batch_idx, (inputs, _) in enumerate(train_loader):
            inputs = inputs.to(device)
            model(inputs)
            if batch_idx >= 9:
                break

        # Remove hooks
        for _, _, hook in hooks:
            hook.remove()

        # Compute average activations
        activation_avgs = {
            name: activation_sums[name] / activation_counts[name]
            for name in activation_sums
        }

        # Apply masks based on activation thresholds
        for name, module, _ in hooks:
            if name not in activation_avgs:
                continue
            scores = activation_avgs[name]
            k = int(prune_rate * scores.numel())
            if k < 1:
                continue
            threshold, _ = torch.kthvalue(scores, k)
            new_mask = create_mask(module, scores, threshold)
            current_mask = getattr(module, 'weight_mask', torch.ones_like(module.weight)).clone()
            combined_mask = current_mask * new_mask
            prune.custom_from_mask(module, name="weight", mask=combined_mask)

        # Report sparsity
        sparsity = compute_sparsity(model)
        print(f"After IAP Iteration {prune_iter}: Sparsity = {sparsity*100:.2f}%")

        # Fine-tuning
        for epoch in range(1, fine_tune_epochs + 1):
            train_loss, train_acc = train_epoch(model, device, train_loader, optimizer, criterion)
            test_loss, test_acc = evaluate(model, device, test_loader, criterion)
            total_epochs_counter[0] += 1
            print(f"  Fine-tune Epoch {epoch}/{fine_tune_epochs}: "
                  f"Train Loss = {train_loss:.4f}, Train Acc = {train_acc:.2f}%, "
                  f"Test Loss = {test_loss:.4f}, Test Acc = {test_acc:.2f}%")

        # Post-finetune stats
        sparsity = compute_sparsity(model)
        print(f"Post-Finetune: Sparsity = {sparsity*100:.2f}%, Test Acc = {test_acc:.2f}%")

    return model


def iap_tcnn(model, device, train_loader, test_loader, optimizer, criterion,
             pruning_iterations, fine_tune_epochs, prune_rate, total_epochs_counter):
    """
    Iterative Pruning for TextCNN using:
    - Activation-based pruning (IAP) for Conv1d and Linear layers.
    - L2 norm-based pruning for Embedding layer.
    """

    def create_activation_mask(module, scores, threshold):
        if not hasattr(module, 'weight') or scores.shape[0] != module.weight.shape[0]:
            print(f"Warning: Score mismatch or missing weights for {module}.")
            return torch.ones_like(module.weight) if hasattr(module, 'weight') else None

        mask = torch.ones_like(module.weight)
        for i in range(module.weight.shape[0]):
            if scores[i] < threshold:
                if isinstance(module, nn.Linear):
                    mask[i, :] = 0
                elif isinstance(module, nn.Conv1d):
                    mask[i, :, :] = 0
        return mask

    for prune_iter in range(1, pruning_iterations + 1):
        print(f"\n--- Hybrid Pruning Iteration {prune_iter}/{pruning_iterations} ---")

        # --- Activation-based pruning ---
        activation_sums = {}
        activation_counts = {}
        hook_targets = []

        def get_hook(name):
            def hook(module, input, output):
                if isinstance(module, nn.Conv1d):
                    activations = output.detach().abs().mean(dim=[0, 2])
                elif isinstance(module, nn.Linear):
                    activations = output.detach().abs().mean(dim=0)
                else:
                    return
                if name in activation_sums:
                    activation_sums[name] += activations
                    activation_counts[name] += 1
                else:
                    activation_sums[name] = activations.clone()
                    activation_counts[name] = 1
            return hook

        for i, module in enumerate(model.modules()):
            if isinstance(module, (nn.Conv1d, nn.Linear)) and hasattr(module, 'weight'):
                name = f"module_{id(module)}_{i}"
                hook = module.register_forward_hook(get_hook(name))
                hook_targets.append((name, module, hook))

        # Collect activation statistics
        model.eval()
        for batch_idx, (inputs, _) in enumerate(train_loader):
            inputs = inputs.to(device)
            _ = model(inputs)
            if batch_idx >= 9:
                break
        model.train()

        for _, _, hook in hook_targets:
            hook.remove()

        activation_avgs = {
            name: activation_sums[name] / activation_counts[name]
            for name in activation_sums
        }

        for name, module, _ in hook_targets:
            if name not in activation_avgs:
                continue
            scores = activation_avgs[name]
            k = int(prune_rate * scores.numel())
            if k < 1:
                print(f"  Skipping {name}: k < 1.")
                continue
            if k >= scores.numel():
                k = scores.numel() - 1
                if k < 1:
                    print(f"  Skipping {name}: Cannot prune all units.")
                    continue
            threshold, _ = torch.kthvalue(scores, k)
            mask = create_activation_mask(module, scores, threshold)
            if mask is not None:
                existing = module.weight_mask.clone() if prune.is_pruned(module) else torch.ones_like(mask)
                combined = existing * mask
                prune.custom_from_mask(module, name="weight", mask=combined)

        # --- Norm-based pruning for Embedding ---
        for name, module in model.named_modules():
            if isinstance(module, nn.Embedding) and hasattr(module, 'weight'):
                try:
                    prune.ln_structured(module, name='weight', amount=prune_rate, n=2, dim=0)
                    print(f"  Pruned embedding layer: {name}")
                except Exception as e:
                    print(f"  Failed to prune embedding {name}: {e}")

        # Report sparsity and fine-tune
        sparsity = compute_sparsity_tcnn(model, use_mask=True)
        print(f"Sparsity after Iteration {prune_iter}: {sparsity*100:.2f}%")

        for epoch in range(1, fine_tune_epochs + 1):
            train_loss, train_acc = train_epoch(model, device, train_loader, optimizer, criterion)
            test_loss, test_acc = evaluate(model, device, test_loader, criterion)
            total_epochs_counter[0] += 1
            print(f"  Fine-tune Epoch {epoch}/{fine_tune_epochs}: "
                  f"Train Loss = {train_loss:.4f}, Train Acc = {train_acc:.2f}%, "
                  f"Test Loss = {test_loss:.4f}, Test Acc = {test_acc:.2f}%")

        sparsity = compute_sparsity_tcnn(model, use_mask=True)
        print(f"Post-Finetune Sparsity = {sparsity*100:.2f}%, Test Acc = {test_acc:.2f}%")

    return model


def iap_bilstm(model, device, train_loader, test_loader, optimizer, criterion,
               pruning_iterations, fine_tune_epochs, prune_rate, total_epochs_counter):
    """
    Iterative Hybrid Pruning for BiLSTM:
    - Activation-based pruning for Linear output layer.
    - L2 norm-based structured pruning for Embedding and LSTM hidden-to-hidden weights.
    """
    print(f"\n--- Hybrid IAP/Norm Pruning (BiLSTM: Emb/LSTM-hh/Linear) ---")

    def create_activation_mask_linear(module, scores, threshold):
        if not isinstance(module, nn.Linear) or not hasattr(module, 'weight'):
            return None
        if scores.shape[0] != module.weight.shape[0]:
            print(f"Warning: Score dim ({scores.shape[0]}) mismatch with Linear output dim ({module.weight.shape[0]}). Skipping.")
            return torch.ones_like(module.weight)

        mask = torch.ones_like(module.weight)
        for i in range(module.weight.shape[0]):
            if scores[i] < threshold:
                mask[i, :] = 0
        return mask

    for prune_iter in range(1, pruning_iterations + 1):
        print(f"\n--- Pruning Iteration {prune_iter}/{pruning_iterations} ---")

        # -- Part 1: Activation-based Pruning (Linear Layers) --
        print("--- Part 1: Activation Pruning (Linear Layer Only) ---")
        activation_sums, activation_counts = {}, {}
        hook_targets_linear = []

        def get_hook(module_name):
            def hook(module, input, output):
                if isinstance(module, nn.Linear):
                    activations = output.detach().abs().mean(dim=0)
                    if module_name in activation_sums:
                        activation_sums[module_name] += activations
                        activation_counts[module_name] += 1
                    else:
                        activation_sums[module_name] = activations.clone()
                        activation_counts[module_name] = 1
            return hook

        print("Registering activation hooks...")
        for i, module in enumerate(model.modules()):
            if isinstance(module, nn.Linear) and hasattr(module, 'weight'):
                module_name = f"module_{id(module)}_{i}"
                hook = module.register_forward_hook(get_hook(module_name))
                hook_targets_linear.append((module_name, module, hook))
                print(f"  - Hook registered: {module_name}")

        print("Collecting activation statistics...")
        model.eval()
        for batch_idx, (inputs, _) in enumerate(train_loader):
            inputs = inputs.to(device)
            _ = model(inputs)
            if batch_idx + 1 >= 10:
                break
        model.train()
        print(f"Collected stats over {batch_idx + 1} batches.")

        print("Removing hooks...")
        for _, _, hook in hook_targets_linear:
            hook.remove()

        activation_avgs = {
            name: activation_sums[name] / activation_counts[name]
            for name in activation_sums if activation_counts[name] > 0
        }

        print("Applying activation-based pruning masks...")
        for module_name, module, _ in hook_targets_linear:
            if module_name in activation_avgs:
                scores = activation_avgs[module_name]
                k = int(prune_rate * scores.numel())
                if k < 1:
                    print(f"  - Skipping {module_name}: k={k}<1.")
                    continue
                if k >= scores.numel():
                    k = scores.numel() - 1
                    if k < 1:
                        print(f"  - Skipping {module_name}: Cannot leave 1 unit.")
                        continue
                    print(f"  - Adjusted k for {module_name} to {k}.")
                threshold, _ = torch.kthvalue(scores, k)
                print(f"  - Pruning {k}/{scores.numel()} units in {module_name} (thresh={threshold:.4f})")
                mask = create_activation_mask_linear(module, scores, threshold)
                if mask is not None:
                    combined_mask = module.weight_mask * mask if prune.is_pruned(module) else mask
                    prune.custom_from_mask(module, name="weight", mask=combined_mask)

        # -- Part 2: Norm-Based Structured Pruning --
        print("--- Part 2: Norm Pruning (Embedding, LSTM hh_weights) ---")
        for name, module in model.named_modules():
            prune_targets = []
            if isinstance(module, nn.Embedding) and hasattr(module, 'weight'):
                prune_targets.append('weight')
            elif isinstance(module, nn.LSTM):
                for param_name, _ in module.named_parameters():
                    if 'weight_hh' in param_name:
                        prune_targets.append(param_name)

            for param_name in prune_targets:
                try:
                    print(f"Pruning {name}.{param_name} (L2 norm)...")
                    prune.ln_structured(module, name=param_name, amount=prune_rate, n=2, dim=0)
                except Exception as e:
                    print(f"  - Skipped {name}.{param_name}: {e}")

        sparsity = compute_sparsity_bilstm(model, use_mask=True)
        print(f"After pruning iteration {prune_iter}: Sparsity = {sparsity*100:.2f}%")

        print(f"Fine-tuning for {fine_tune_epochs} epochs...")
        for epoch in range(1, fine_tune_epochs + 1):
            train_loss, train_acc = train_epoch(model, device, train_loader, optimizer, criterion)
            test_loss, test_acc = evaluate(model, device, test_loader, criterion)
            total_epochs_counter[0] += 1
            print(f"[{epoch}/{fine_tune_epochs}] Train Loss = {train_loss:.4f}, Acc = {train_acc:.2f}% | "
                  f"Test Loss = {test_loss:.4f}, Acc = {test_acc:.2f}%")

        sparsity = compute_sparsity_bilstm(model, use_mask=True)
        print(f"Post-finetune: Test Loss = {test_loss:.4f}, Acc = {test_acc:.2f}%, Sparsity = {sparsity*100:.2f}%")

    return model


def lth(model, device, train_loader, test_loader, optimizer, criterion,
        pruning_iterations, prune_rate, fine_tune_epochs, total_epochs_counter):
    """
    Lottery Ticket Hypothesis (LTH) Pruning:
    Magnitude-based pruning + rewinding to initial weights.
    """
    print(f"\n--- Lottery Ticket Hypothesis (LTH) Pruning ---")

    # Save initial weights
    initial_state_dict = {}
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            initial_state_dict[name + '.weight'] = module.weight.clone().detach()
            if module.bias is not None:
                initial_state_dict[name + '.bias'] = module.bias.clone().detach()

    modules_to_prune = [(m, 'weight') for _, m in model.named_modules()
                        if isinstance(m, (nn.Linear, nn.Conv2d))]

    for iteration in range(pruning_iterations):
        print(f"\n--- LTH Iteration {iteration + 1}/{pruning_iterations} ---")

        if iteration > 0:
            prune.global_unstructured(
                modules_to_prune,
                pruning_method=prune.L1Unstructured,
                amount=prune_rate,
            )
            sparsity = compute_sparsity(model)
            print(f"Applied global pruning (rate={prune_rate*100:.1f}%). Sparsity = {sparsity*100:.2f}%")

        print("Rewinding weights to initial values...")
        with torch.no_grad():
            for name, module in model.named_modules():
                if isinstance(module, (nn.Linear, nn.Conv2d)):
                    if name + '.weight' in initial_state_dict:
                        module.weight.data = initial_state_dict[name + '.weight'].clone()
                    if module.bias is not None and name + '.bias' in initial_state_dict:
                        module.bias.data = initial_state_dict[name + '.bias'].clone()
        print("Weights rewound.")

        print(f"Fine-tuning for {fine_tune_epochs} epochs...")
        for epoch in range(1, fine_tune_epochs + 1):
            train_loss, train_acc = train_epoch(model, device, train_loader, optimizer, criterion)
            test_loss, test_acc = evaluate(model, device, test_loader, criterion)
            total_epochs_counter[0] += 1
            print(f"[{epoch}/{fine_tune_epochs}] Train Loss = {train_loss:.4f}, Acc = {train_acc:.2f}% | "
                  f"Test Loss = {test_loss:.4f}, Acc = {test_acc:.2f}%")

    print("Removing pruning remainders...")
    for module, name in modules_to_prune:
        prune.remove(module, name)

    return model


def lth_tcnn(model, device, train_loader, test_loader, optimizer, criterion,
             pruning_iterations, prune_rate, fine_tune_epochs, total_epochs_counter):
    """
    Lottery Ticket Hypothesis (LTH) Pruning for TextCNN.
    Prunes ONLY the Embedding layer using iterative magnitude pruning.
    Rewinds Embedding, Conv1d, and Linear layers to initial weights.
    """
    print(f"\n--- Lottery Ticket Hypothesis (LTH) Pruning (TextCNN - Embedding Only) ---")

    # Save initial weights for Embedding, Conv1d, and Linear layers
    initial_state_dict = {}
    print("Recording initial weights...")
    for name, module in model.named_modules():
        if isinstance(module, (nn.Embedding, nn.Conv1d, nn.Linear)):
            if hasattr(module, 'weight'):
                initial_state_dict[f"{name}.weight"] = module.weight.clone().detach()
                print(f"  - Saved: {name}.weight")
            if hasattr(module, 'bias') and module.bias is not None:
                initial_state_dict[f"{name}.bias"] = module.bias.clone().detach()
                print(f"  - Saved: {name}.bias")

    # Identify Embedding layers to prune
    parameters_to_prune = []
    print("Identifying Embedding layers to prune...")
    for name, module in model.named_modules():
        if isinstance(module, nn.Embedding) and hasattr(module, 'weight'):
            parameters_to_prune.append((module, 'weight'))
            print(f"  - Will prune: {name}.weight")

    if not parameters_to_prune:
        print("Warning: No Embedding layer found to prune. Skipping pruning.")
        return model

    # Iterative pruning and rewinding loop
    for iteration in range(pruning_iterations):
        print(f"\n--- LTH Pruning Iteration {iteration + 1}/{pruning_iterations} ---")

        if iteration > 0:
            print(f"Applying unstructured L1 pruning (amount={prune_rate}) to Embedding...")
            prune.global_unstructured(parameters_to_prune, pruning_method=prune.L1Unstructured, amount=prune_rate)
            sparsity = compute_sparsity_tcnn(model, use_mask=True)
            print(f"Sparsity after pruning: {sparsity * 100:.2f}%")

        # Rewind weights to saved state
        print("Rewinding weights to initial values...")
        with torch.no_grad():
            for name, module in model.named_modules():
                if isinstance(module, (nn.Embedding, nn.Conv1d, nn.Linear)):
                    w_key = f"{name}.weight"
                    b_key = f"{name}.bias"
                    if w_key in initial_state_dict:
                        if prune.is_pruned(module):
                            module.weight_orig.data.copy_(initial_state_dict[w_key])
                        else:
                            module.weight.data.copy_(initial_state_dict[w_key])
                    if b_key in initial_state_dict and hasattr(module, 'bias') and module.bias is not None:
                        module.bias.data.copy_(initial_state_dict[b_key])
        print("Weights rewound.")

        # Fine-tune model
        print(f"Fine-tuning for {fine_tune_epochs} epochs...")
        for epoch in range(1, fine_tune_epochs + 1):
            train_loss, train_acc = train_epoch(model, device, train_loader, optimizer, criterion)
            test_loss, test_acc = evaluate(model, device, test_loader, criterion)
            total_epochs_counter[0] += 1
            print(f'Epoch {epoch}/{fine_tune_epochs}: Train Loss {train_loss:.4f}, '
                  f'Acc {train_acc:.2f}%, Test Loss {test_loss:.4f}, Acc {test_acc:.2f}%')

    # Remove pruning reparam hooks
    print("Making pruning permanent...")
    for module, name in parameters_to_prune:
        if prune.is_pruned(module):
            prune.remove(module, name)
    print("Pruning finalized.")

    return model


def lth_bilstm(model, device, train_loader, test_loader, optimizer, criterion,
               pruning_iterations, prune_rate, fine_tune_epochs, total_epochs_counter):
    """
    Lottery Ticket Hypothesis (LTH) Pruning for BiLSTM models.
    Iteratively prunes Embedding, LSTM, and Linear layers and rewinds them to initial weights.
    """
    print(f"\n--- Lottery Ticket Hypothesis (LTH) Pruning (BiLSTM - Emb/LSTM/Linear) ---")

    # Save initial weights
    initial_state_dict = {}
    print("Recording initial weights...")
    for name, module in model.named_modules():
        if isinstance(module, (nn.Embedding, nn.Linear)):
            if hasattr(module, 'weight'):
                initial_state_dict[f"{name}.weight"] = module.weight.clone().detach()
                print(f"  - Saved: {name}.weight")
            if hasattr(module, 'bias') and module.bias is not None:
                initial_state_dict[f"{name}.bias"] = module.bias.clone().detach()
                print(f"  - Saved: {name}.bias")
        elif isinstance(module, nn.LSTM):
            for param_name, param in module.named_parameters():
                if 'weight' in param_name or 'bias' in param_name:
                    key = f"{name}.{param_name}"
                    initial_state_dict[key] = param.clone().detach()
                    print(f"  - Saved: {key}")

    # Identify parameters to prune
    parameters_to_target = []
    print("Identifying parameters to prune...")
    for name, module in model.named_modules():
        if isinstance(module, nn.Embedding) and hasattr(module, 'weight'):
            parameters_to_target.append((module, 'weight'))
            print(f"  - Target: {name}.weight")
        elif isinstance(module, nn.Linear):
            if hasattr(module, 'weight'):
                parameters_to_target.append((module, 'weight'))
                print(f"  - Target: {name}.weight")
            if hasattr(module, 'bias') and module.bias is not None:
                parameters_to_target.append((module, 'bias'))
                print(f"  - Target: {name}.bias")
        elif isinstance(module, nn.LSTM):
            for param_name, _ in module.named_parameters():
                if 'weight' in param_name or 'bias' in param_name:
                    parameters_to_target.append((module, param_name))
                    print(f"  - Target: {name}.{param_name}")

    if not parameters_to_target:
        print("Warning: No parameters found to prune.")
        return model

    for iteration in range(pruning_iterations):
        print(f"\n--- LTH Pruning Iteration {iteration + 1}/{pruning_iterations} ---")

        if iteration > 0:
            print(f"Applying global L1 pruning (amount={prune_rate})...")
            prune.global_unstructured(parameters_to_target, pruning_method=prune.L1Unstructured, amount=prune_rate)
            sparsity = compute_sparsity_bilstm(model, use_mask=True)
            print(f"Sparsity after pruning: {sparsity * 100:.2f}%")

        print("Rewinding weights to initial values...")
        with torch.no_grad():
            for name, module in model.named_modules():
                if isinstance(module, (nn.Embedding, nn.Linear)):
                    for param_type in ['weight', 'bias']:
                        key = f"{name}.{param_type}"
                        if hasattr(module, param_type) and key in initial_state_dict:
                            if prune.is_pruned(module):
                                getattr(module, f"{param_type}_orig").data.copy_(initial_state_dict[key])
                            else:
                                getattr(module, param_type).data.copy_(initial_state_dict[key])
                elif isinstance(module, nn.LSTM):
                    for param_name, _ in module.named_parameters():
                        key = f"{name}.{param_name}"
                        if key in initial_state_dict:
                            if hasattr(module, f"{param_name}_orig"):
                                getattr(module, f"{param_name}_orig").data.copy_(initial_state_dict[key])
                            else:
                                getattr(module, param_name).data.copy_(initial_state_dict[key])
        print("Weights rewound.")

        print(f"Fine-tuning for {fine_tune_epochs} epochs...")
        for epoch in range(1, fine_tune_epochs + 1):
            train_loss, train_acc = train_epoch(model, device, train_loader, optimizer, criterion)
            test_loss, test_acc = evaluate(model, device, test_loader, criterion)
            total_epochs_counter[0] += 1
            print(f'Epoch {epoch}/{fine_tune_epochs}: Train Loss {train_loss:.4f}, '
                  f'Acc {train_acc:.2f}%, Test Loss {test_loss:.4f}, Acc {test_acc:.2f}%')

    print("Finalizing pruning...")
    removed = 0
    for module, param_name in parameters_to_target:
        if hasattr(module, f"{param_name}_mask"):
            try:
                prune.remove(module, param_name)
                removed += 1
            except Exception as e:
                print(f"Failed to remove pruning for {param_name}: {e}")
    print(f"Pruning finalized for {removed} parameters.")

    return model


def set_fn(model, device, train_loader, test_loader, optimizer, criterion, pruning_rate):
    """
    Sparse Evolutionary Training (SET) - Applies pruning and regrowth ONCE per epoch.
    Regrows HALF of the removed connections based on magnitude and randomness.
    """
    print(f"\n--- Sparse Evolutionary Training (SET) Pruning ---")
    
    modules_to_prune = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            modules_to_prune.append(module)

    for module in modules_to_prune:
        if hasattr(module, 'weight'):
            weight_tensor = module.weight
            mask = module.weight_mask if hasattr(module, 'weight_mask') else torch.ones_like(weight_tensor)

            # Flatten active weights (unpruned)
            active_weights = weight_tensor.data[mask.bool()].flatten()

            # --- Step 1: Weight Removal ---
            num_remove = int(pruning_rate * active_weights.numel())
            if num_remove > 0:
                abs_weights = torch.abs(active_weights)
                _, indices = torch.topk(abs_weights, k=num_remove, largest=False)
                weights_to_remove = active_weights[indices]

                positive_remove = weights_to_remove[weights_to_remove > 0]
                negative_remove = weights_to_remove[weights_to_remove < 0]

                num_pos = min(num_remove // 2, positive_remove.numel())
                num_neg = min(num_remove - num_pos, negative_remove.numel())

                if num_pos > 0:
                    _, pos_indices = torch.topk(positive_remove, k=num_pos, largest=False)
                    remove_pos_idx = indices[weights_to_remove > 0][pos_indices]
                    mask.reshape(-1)[remove_pos_idx] = 0

                if num_neg > 0:
                    _, neg_indices = torch.topk(negative_remove, k=num_neg, largest=True)
                    remove_neg_idx = indices[weights_to_remove < 0][neg_indices]
                    mask.reshape(-1)[remove_neg_idx] = 0

            # --- Step 2: Weight Regrowth (HALF of removed) ---
            num_add = num_remove // 2
            if num_add > 0:
                zero_idx = (mask == 0).nonzero(as_tuple=False)
                if zero_idx.numel() > 0:
                    add_idx = zero_idx[torch.randperm(zero_idx.size(0))[:num_add]]
                    with torch.no_grad():
                        weight_tensor.data.reshape(-1)[add_idx] = torch.randn_like(
                            weight_tensor.data.reshape(-1)[add_idx]) * 0.01

            # Apply new mask
            prune.custom_from_mask(module, name='weight', mask=mask)

    return model


def set_fn_tcnn(model, pruning_rate, verbose=False):
    """
    Sparse Evolutionary Training (SET) - Applied to the nn.Embedding layer of a TextCNN model.
    Performs magnitude-based removal and random regrowth ONCE per call.
    """
    if verbose:
        print(f"\n--- SET Pruning Step (TextCNN Embedding) ---")

    set_applied = False
    for name, module in model.named_modules():
        if isinstance(module, nn.Embedding):
            if verbose:
                print(f"  - Applying SET to: {name}")
            set_applied = True

            if not prune.is_pruned(module):
                if verbose:
                    print(f"    - Initializing pruning mask for {name}")
                prune.identity(module, name='weight')

            weight = module.weight
            mask = module.weight_mask
            original_shape = mask.shape
            mask_flat = mask.view(-1)
            weight_flat = weight.data.view(-1)

            with torch.no_grad():
                active_idx = (mask_flat != 0).nonzero(as_tuple=False).squeeze(-1)
                if active_idx.dim() == 0 and active_idx.numel() == 1:
                    active_idx = active_idx.unsqueeze(0)

                active_weights = weight_flat[active_idx]
                if active_weights.numel() == 0:
                    if verbose:
                        print("    - Skipping SET: No active weights.")
                    continue

                # --- Step 1: Weight Removal ---
                num_active = active_weights.numel()
                num_remove = int(pruning_rate * num_active)
                if verbose:
                    print(f"    - Active: {num_active}, Removing: {num_remove}")

                if num_remove > 0:
                    k_remove = min(num_remove, num_active)
                    abs_weights = torch.abs(active_weights)
                    _, remove_rel_idx = torch.topk(abs_weights, k=k_remove, largest=False)
                    remove_abs_idx = active_idx[remove_rel_idx]
                    mask_flat[remove_abs_idx] = 0
                    if verbose:
                        print(f"    - Removed {k_remove} weights.")
                else:
                    if verbose:
                        print("    - No weights removed.")

                # --- Step 2: Weight Regrowth ---
                num_add = num_remove // 2
                if verbose:
                    print(f"    - Regrowing: {num_add}")

                if num_add > 0:
                    zero_idx = (mask_flat == 0).nonzero(as_tuple=False).squeeze(-1)
                    if zero_idx.dim() == 0 and zero_idx.numel() == 1:
                        zero_idx = zero_idx.unsqueeze(0)

                    available = zero_idx.numel()
                    if available > 0:
                        k_add = min(num_add, available)
                        perm = torch.randperm(available, device=mask.device)
                        add_idx = zero_idx[perm[:k_add]]
                        mask_flat[add_idx] = 1
                        noise = torch.randn(k_add, device=module.weight.device) * 0.01
                        weight_flat[add_idx] = noise
                        if verbose:
                            print(f"    - Regrew {k_add} weights.")
                    else:
                        if verbose:
                            print("    - No available locations to regrow.")
                else:
                    if verbose:
                        print("    - Skipping regrowth: num_add=0")

            # Update mask
            module.weight_mask.data = mask_flat.view(original_shape)
            break  # Apply to first Embedding only

    if not set_applied and verbose:
        print("  - No Embedding layer found to apply SET.")

    return model


def set_fn_bilstm(model, pruning_rate, verbose=False):
    """
    Sparse Evolutionary Training (SET) for BiLSTM models.
    Applies magnitude-based pruning + random regrowth ONCE to the Embedding layer ONLY.
    LSTM and Linear layers are excluded.
    """
    if verbose:
        print(f"\n--- SET Pruning Step (BiLSTM: Embedding Only) ---")

    for name, module in model.named_modules():
        if isinstance(module, nn.Embedding):
            if verbose:
                print(f"  - Applying SET to layer: {name}")

            # Initialize pruning mask if missing
            if not hasattr(module, "weight_mask"):
                if hasattr(module, 'weight') and module.weight is not None:
                    if verbose:
                        print("      - Initializing pruning mask for weight")
                    prune.identity(module, name='weight')
                else:
                    if verbose:
                        print("      - Skipping: 'weight' parameter not found or is None")
                    continue

            if not hasattr(module, "weight_mask"):
                if verbose:
                    print("      - Skipping SET: Mask setup failed.")
                continue

            # Get masked tensor and flat views
            param = module.weight
            mask = module.weight_mask
            shape = mask.shape
            mask_flat = mask.view(-1)
            param_flat = param.data.view(-1)

            with torch.no_grad():
                active_indices = (mask_flat != 0).nonzero(as_tuple=False).squeeze(-1)
                if active_indices.dim() == 0:
                    active_indices = active_indices.unsqueeze(0)

                if active_indices.numel() == 0:
                    if verbose:
                        print("      - Skipping: No active parameters found.")
                    continue

                current_params = param_flat[active_indices]

                # --- Pruning ---
                num_remove = int(pruning_rate * current_params.numel())
                if num_remove > 0:
                    abs_vals = torch.abs(current_params)
                    _, to_remove = torch.topk(abs_vals, k=num_remove, largest=False)
                    indices_to_zero = active_indices[to_remove]
                    mask_flat[indices_to_zero] = 0
                    if verbose:
                        print(f"      - Removed {num_remove} params.")

                # --- Regrowth ---
                num_add = num_remove // 2
                if num_add > 0:
                    zero_indices = (mask_flat == 0).nonzero(as_tuple=False).squeeze(-1)
                    if zero_indices.dim() == 0:
                        zero_indices = zero_indices.unsqueeze(0)

                    if zero_indices.numel() > 0:
                        k_add = min(num_add, zero_indices.numel())
                        perm = torch.randperm(zero_indices.numel(), device=mask.device)
                        add_indices = zero_indices[perm[:k_add]]
                        mask_flat[add_indices] = 1
                        param_flat[add_indices] = torch.randn(k_add, device=param.device) * 0.01
                        if verbose:
                            print(f"      - Regrew {k_add} params.")

            # Update masks and weights
            module.weight_mask.data.copy_(mask_flat.view(shape))
            module.weight.data.copy_(param_flat.view(shape))
            break  # Apply SET to only one embedding layer

    else:
        if verbose:
            print("  - No Embedding layer found to apply SET.")

    return model


def ibp(model, device, train_loader, test_loader, optimizer, criterion,
        pruning_iterations, fine_tune_epochs, prune_rate, total_epochs_counter, block_size):
    """
    Iterative Block Pruning (IBP) for Conv2d layers using cumulative masking.
    """
    print(f"\n--- Iterative Block Pruning (IBP) - Block Size: {block_size}x{block_size} ---")

    modules_to_prune = [(m, 'weight') for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]

    # Apply initial masks
    for module, _ in modules_to_prune:
        if not hasattr(module, 'weight_mask'):
            mask = torch.ones_like(module.weight.data)
            prune.custom_from_mask(module, name='weight', mask=mask)

    for iteration in range(pruning_iterations):
        print(f"\n--- IBP Iteration {iteration + 1}/{pruning_iterations} ---")

        for module, _ in modules_to_prune:
            weight = module.weight_orig
            mask = module.weight_mask
            oc, ic, kh, kw = weight.shape
            bh, bw = block_size, block_size

            block_scores = []
            block_indices = []

            for o in range(oc):
                for i in range(ic):
                    for h in range(0, kh, bh):
                        for w in range(0, kw, bw):
                            h_end = min(h + bh, kh)
                            w_end = min(w + bw, kw)
                            mask_block = mask[o, i, h:h_end, w:w_end]

                            if torch.any(mask_block != 0):
                                block = weight[o, i, h:h_end, w:w_end]
                                score = torch.sum(torch.abs(block))
                                block_scores.append(score)
                                block_indices.append((o, i, h, h_end, w, w_end))

            n_prune = int(prune_rate * len(block_scores))
            if n_prune == 0 or not block_scores:
                print(f"  - No blocks to prune.")
                continue

            scores_tensor = torch.tensor(block_scores)
            _, topk_indices = torch.topk(scores_tensor, k=n_prune, largest=False)

            for idx in topk_indices:
                o, i, h0, h1, w0, w1 = block_indices[idx]
                mask[o, i, h0:h1, w0:w1] = 0

        # Sparsity report
        sparsity = compute_sparsity(model)
        print(f"Sparsity after iteration {iteration + 1}: {sparsity * 100:.2f}%")

        # Fine-tuning
        print(f"Fine-tuning for {fine_tune_epochs} epochs...")
        for epoch in range(1, fine_tune_epochs + 1):
            train_loss, train_acc = train_epoch(model, device, train_loader, optimizer, criterion)
            test_loss, test_acc = evaluate(model, device, test_loader, criterion)
            total_epochs_counter[0] += 1
            print(f"  [Epoch {epoch}/{fine_tune_epochs}] "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
                  f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")

    # Finalize pruning
    for module, _ in modules_to_prune:
        prune.remove(module, 'weight')

    return model


def ibp_tcnn(model, device, train_loader, test_loader, optimizer, criterion,
             pruning_iterations, fine_tune_epochs, prune_rate, total_epochs_counter, block_size):
    """
    Iterative Block Pruning (IBP) adapted for TextCNN layers.
    Applies magnitude-based block pruning to nn.Embedding, nn.Conv1d, and nn.Linear layers.
    'block_size' refers to the block length along the feature/kernel dimension.
    """
    block_len = block_size
    print(f"\n--- Iterative Block Pruning (IBP) for TextCNN (Block Length: {block_len}) ---")

    # --- Identify modules to prune ---
    modules_to_prune = []
    print("Identifying layers for block pruning (Embedding, Conv1d, Linear):")
    for name, module in model.named_modules():
        if isinstance(module, (nn.Embedding, nn.Conv1d, nn.Linear)) and hasattr(module, 'weight'):
            modules_to_prune.append((module, 'weight'))
            print(f"  - Found: {name} ({type(module).__name__})")

    if not modules_to_prune:
        print("Warning: No suitable layers found for block pruning.")
        return model

    # --- Apply initial pruning mask ---
    print("Applying initial masks...")
    for module, name in modules_to_prune:
        if not prune.is_pruned(module):
            try:
                if hasattr(module, name) and getattr(module, name) is not None:
                    mask = torch.ones_like(getattr(module, name).data)
                    prune.custom_from_mask(module, name=name, mask=mask)
                    print(f"  - Mask applied to {module.__class__.__name__}")
                else:
                    print(f"  - Skipped {module.__class__.__name__}, weight is None.")
            except Exception as e:
                print(f"  - Error for {module.__class__.__name__}: {e}")

    # --- Begin Iterative Pruning ---
    for iteration in range(pruning_iterations):
        print(f"\n--- IBP Iteration {iteration + 1}/{pruning_iterations} ---")

        for module, name in modules_to_prune:
            if not prune.is_pruned(module) or not hasattr(module, 'weight_orig'):
                continue

            weight = module.weight_orig
            mask = module.weight_mask
            block_scores, block_indices = [], []
            non_zero_blocks = 0

            def prune_block(weight, mask, shape_fn, index_fn):
                nonlocal non_zero_blocks
                for indices in shape_fn(weight.shape):
                    m_slice = index_fn(mask, *indices)
                    if torch.sum(m_slice == 0) < m_slice.numel():
                        w_slice = index_fn(weight, *indices)
                        score = torch.sum(torch.abs(w_slice))
                        block_scores.append(score)
                        block_indices.append(indices)
                        non_zero_blocks += 1

            if isinstance(module, nn.Conv1d):
                def shape_fn(shape):
                    oc, ic, kw = shape
                    return ((oc_i, ic_i, start, min(start + block_len, kw))
                            for oc_i in range(oc)
                            for ic_i in range(ic)
                            for start in range(0, kw, block_len))

                def index_fn(t, oc, ic, start, end):
                    return t[oc, ic, start:end]

                prune_block(weight, mask, shape_fn, index_fn)

            elif isinstance(module, nn.Embedding):
                def shape_fn(shape):
                    v, e = shape
                    return ((v_i, start, min(start + block_len, e))
                            for v_i in range(v)
                            for start in range(0, e, block_len))

                def index_fn(t, v, start, end):
                    return t[v, start:end]

                prune_block(weight, mask, shape_fn, index_fn)

            elif isinstance(module, nn.Linear):
                def shape_fn(shape):
                    o, i = shape
                    return ((o_i, start, min(start + block_len, i))
                            for o_i in range(o)
                            for start in range(0, i, block_len))

                def index_fn(t, o, start, end):
                    return t[o, start:end]

                prune_block(weight, mask, shape_fn, index_fn)

            num_prune = int(prune_rate * non_zero_blocks)
            if iteration == 0:
                print(f"  - {module.__class__.__name__}: Non-zero blocks = {non_zero_blocks}, Pruning = {num_prune}")

            if num_prune > 0 and block_scores:
                block_scores_tensor = torch.tensor(block_scores, device=mask.device)
                _, prune_indices = torch.topk(block_scores_tensor, k=num_prune, largest=False)
                with torch.no_grad():
                    for i in prune_indices:
                        block = block_indices[i]
                        if isinstance(module, nn.Conv1d):
                            mask[block[0], block[1], block[2]:block[3]] = 0
                        elif isinstance(module, nn.Embedding):
                            mask[block[0], block[1]:block[2]] = 0
                        elif isinstance(module, nn.Linear):
                            mask[block[0], block[1]:block[2]] = 0

        # --- Sparsity & Fine-tuning ---
        sparsity = compute_sparsity_tcnn(model, use_mask=True)
        print(f"Sparsity after iteration {iteration + 1}: {sparsity * 100:.2f}%")

        print(f"Fine-tuning for {fine_tune_epochs} epochs...")
        for epoch in range(1, fine_tune_epochs + 1):
            train_loss, train_acc = train_epoch(model, device, train_loader, optimizer, criterion)
            test_loss, test_acc = evaluate(model, device, test_loader, criterion)
            total_epochs_counter[0] += 1
            print(f"  [Epoch {epoch}] Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}% | "
                  f"Test Loss: {test_loss:.4f}, Acc: {test_acc:.2f}%")

    # --- Remove masks to make pruning permanent ---
    print("Finalizing pruning (removing masks)...")
    for module, name in modules_to_prune:
        if prune.is_pruned(module):
            prune.remove(module, name)
    print("Pruning finalized.\n")

    return model


def ibp_bilstm(model, device, train_loader, test_loader, optimizer, criterion,
               pruning_iterations, fine_tune_epochs, prune_rate, total_epochs_counter, block_size):
    """
    Iterative Block Pruning (IBP) for BiLSTM models.
    Applies structured magnitude-based block pruning to nn.Embedding, nn.LSTM, and nn.Linear layers.
    Each pruning step removes the least important blocks (by L1-norm) of a fixed length along the feature dimension.
    """
    print(f"\n--- Iterative Block Pruning (IBP) for BiLSTM (Block Size: {block_size}) ---")

    # --- Collect parameters to prune ---
    to_prune = []
    print("Identifying parameters for block pruning (Embedding, LSTM, Linear):")
    for name, module in model.named_modules():
        if isinstance(module, (nn.Embedding, nn.Linear)):
            for pname in ['weight', 'bias']:
                if hasattr(module, pname) and getattr(module, pname) is not None:
                    to_prune.append((module, pname, f"{name}.{pname}"))
        elif isinstance(module, nn.LSTM):
            for pname, param in module.named_parameters():
                if 'weight' in pname or 'bias' in pname:
                    to_prune.append((module, pname, f"{name}.{pname}"))

    if not to_prune:
        print("No eligible parameters found for pruning.")
        return model

    # --- Apply initial masks (if not already applied) ---
    masked_params = []
    for module, pname, full_name in to_prune:
        if not hasattr(module, f"{pname}_mask"):
            param = getattr(module, pname, None)
            if param is not None:
                mask = torch.ones_like(param.data)
                prune.custom_from_mask(module, name=pname, mask=mask)
                print(f"  - Applied mask to {full_name}")
        masked_params.append((module, pname, full_name))

    # --- Pruning loop ---
    for it in range(pruning_iterations):
        print(f"\n--- IBP Iteration {it+1}/{pruning_iterations} ---")

        for module, pname, full_name in masked_params:
            orig_name = f"{pname}_orig"
            mask_name = f"{pname}_mask"
            if not hasattr(module, orig_name) or not hasattr(module, mask_name):
                print(f"  - Skipping {full_name}, missing mask/original param.")
                continue

            param_tensor = getattr(module, orig_name)
            mask_tensor = getattr(module, mask_name)

            block_scores = []
            block_locs = []
            shape = param_tensor.shape

            # Handle 2D (weights)
            if len(shape) == 2:
                for i in range(shape[0]):
                    for j in range(0, shape[1], block_size):
                        j_end = min(j + block_size, shape[1])
                        if torch.any(mask_tensor[i, j:j_end]):
                            block = param_tensor[i, j:j_end]
                            score = torch.sum(torch.abs(block))
                            block_scores.append(score)
                            block_locs.append((2, i, j, j_end))

            # Handle 1D (bias)
            elif len(shape) == 1:
                for i in range(0, shape[0], block_size):
                    i_end = min(i + block_size, shape[0])
                    if torch.any(mask_tensor[i:i_end]):
                        block = param_tensor[i:i_end]
                        score = torch.sum(torch.abs(block))
                        block_scores.append(score)
                        block_locs.append((1, i, i_end))

            if not block_scores:
                continue

            # Prune the lowest-scoring blocks
            num_blocks = len(block_scores)
            num_prune = int(prune_rate * num_blocks)
            if num_prune == 0:
                continue

            prune_scores = torch.tensor(block_scores, device=mask_tensor.device)
            _, prune_indices = torch.topk(prune_scores, k=num_prune, largest=False)

            with torch.no_grad():
                for idx in prune_indices:
                    info = block_locs[idx]
                    if info[0] == 2:
                        _, i, j, j_end = info
                        mask_tensor[i, j:j_end] = 0
                    elif info[0] == 1:
                        _, i, i_end = info
                        mask_tensor[i:i_end] = 0

        # Report sparsity
        sparsity = compute_sparsity_bilstm(model, use_mask=True)
        print(f"  Sparsity after iteration {it+1}: {sparsity*100:.2f}%")

        # Fine-tune the pruned model
        print(f"  Fine-tuning for {fine_tune_epochs} epochs...")
        for epoch in range(1, fine_tune_epochs + 1):
            train_loss, train_acc = train_epoch(model, device, train_loader, optimizer, criterion)
            test_loss, test_acc = evaluate(model, device, test_loader, criterion)
            total_epochs_counter[0] += 1
            print(f"    Epoch [{epoch}/{fine_tune_epochs}] - "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
                  f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")

    # Finalize pruning
    print("Finalizing pruning...")
    removed = 0
    for module, pname, full_name in masked_params:
        try:
            prune.remove(module, pname)
            removed += 1
        except Exception as e:
            print(f"  - Could not remove pruning from {full_name}: {e}")
    print(f"Removed pruning reparameterizations from {removed} parameters.")

    return model