"""Client-side process and measurements (dissertation, Sections 3.3.2 and 3.3.5)."""
import csv
import os
import time

import torch
import torch.nn as nn

STRATEGIES = ("parameters", "gradients")


def size_kb(tensors):
    """Transmission size: number of values x bytes per value (4 for float32), in KB (1 KB = 1,024 bytes)."""
    return sum(t.numel() * t.element_size() for t in tensors.values()) / 1024


def client_process(model, loader, epochs, strategy, optimizer, device):
    """Local training of one client, timed from the start of training until the update is ready.

    Both strategies train identically: the model is updated after every mini-batch.
    parameters: the final weights and biases (state_dict) are the update.
    gradients:  the mini-batch gradients are also accumulated and averaged in each epoch,
                and the averaged gradients of the last epoch are the update. The
                accumulation and averaging are inside the timed region.
    Extracting the update for transmission and the network transfer are not timed.
    """
    criterion = nn.CrossEntropyLoss()
    model.train()
    accumulated = None
    start = time.perf_counter()
    for _ in range(epochs):
        if strategy == "gradients":
            accumulated = {n: torch.zeros_like(p) for n, p in model.named_parameters()
                           if p.requires_grad}
            batch_count = 0
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(inputs)
            # CNN: (B, 10) vs (B); LSTM: (B, T, V) vs (B, T) -> one prediction per time step
            loss = criterion(outputs.reshape(-1, outputs.size(-1)), targets.reshape(-1))
            loss.backward()
            if strategy == "gradients":
                for n, p in model.named_parameters():
                    if p.grad is not None:
                        accumulated[n] += p.grad.detach()
                batch_count += 1
            optimizer.step()
        if strategy == "gradients":
            for n in accumulated:
                accumulated[n] /= batch_count
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    if strategy == "parameters":
        update = {n: t.detach().cpu() for n, t in model.state_dict().items()}
    else:
        update = {n: g.cpu() for n, g in accumulated.items()}
    return elapsed, update


def run_experiment(name, model, loader, epochs, strategy, runs, device, out_dir):
    """Repeat the client process `runs` times and report the average time and the size."""
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{name}: {n_params:,} parameters, {len(loader.dataset):,} samples, "
          f"{len(loader):,} mini-batches per epoch, {epochs} epoch(s), {runs} runs")
    times, size = [], None
    for r in range(runs):
        elapsed, update = client_process(model, loader, epochs, strategy, optimizer, device)
        size = size_kb(update)
        times.append(elapsed)
        print(f"Run {r + 1}/{runs}: {elapsed:.4f} s, {size:.2f} KB")
    avg = sum(times) / len(times)
    print(f"\nTransmitted {strategy} size: {size:.2f} KB")
    print(f"Average computation time per run: {avg:.4f} s")

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "time_s", "size_kb"])
        for i, t in enumerate(times, 1):
            w.writerow([i, f"{t:.4f}", f"{size:.2f}"])
        w.writerow(["average", f"{avg:.4f}", f"{size:.2f}"])
    print(f"Saved {path}")
    return avg, size
