"""Compact matched PyTorch controls based on SparseFC and GLocal-K."""

import copy
import json
import os
import time

import torch
from torch import nn
from torch.nn import functional as F

from study_paths import ARTIFACT


class LocalKernelLayer(nn.Linear):
    def __init__(self, source, target, dimension):
        super().__init__(source, target)
        self.source_coordinates = nn.Parameter(torch.randn(source, dimension) * .18)
        self.target_coordinates = nn.Parameter(torch.randn(target, dimension) * .18)

    def forward(self, x):
        kernel = (1 - torch.cdist(self.target_coordinates, self.source_coordinates).square()).relu()
        return F.linear(x, self.weight * kernel, self.bias), kernel.mean()


class KernelAutoencoder(nn.Module):
    def __init__(self, users, items, width, global_stage):
        super().__init__()
        dimension = 2 if global_stage else 5
        sizes = (users, width, users) if global_stage else (users, width, width, users)
        self.layers = nn.ModuleList(
            LocalKernelLayer(left, right, dimension) for left, right in zip(sizes, sizes[1:])
        )
        if global_stage:
            filters = torch.zeros(items, 9)
            filters[:, 4] = 1.
            self.global_filters = nn.Parameter(filters)

    def forward(self, x):
        penalties = []
        for layer in self.layers[:-1]:
            x, penalty = layer(x)
            x = x.tanh()
            penalties.append(penalty)
        x, penalty = self.layers[-1](x)
        return x, torch.stack([*penalties, penalty]).mean()


def fit_kernel_comparator(code, data, roles, dataset):
    config = json.loads((ARTIFACT / "config/referee_extension.json").read_text())["kernel"]
    global_stage = code == "glocalk_local"
    requested = os.environ.get("BHE_KERNEL_DEVICE", "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The kernel study requested CUDA, but PyTorch cannot use it.")
    device = torch.device(requested)
    torch.manual_seed(11)
    start = time.perf_counter()
    model = KernelAutoencoder(data.num_users, data.num_items, config["width"], global_stage).to(device)
    users, items, y = (t.to(device) for t in (data.train_users, data.train_items, data.train_ratings_raw))
    center = y.mean()
    profiles = torch.zeros((data.num_items, data.num_users), device=device)
    observed = torch.zeros_like(profiles, dtype=torch.bool)
    profiles[items, users] = y - center
    observed[items, users] = True
    active = observed.any(dim=1).nonzero().flatten()
    role_ids = {name: (u.to(device), i.to(device)) for name, (u, i, _) in roles.items()}
    batch = config["batch_items"]
    trace = []
    pooled = None
    neighbors = None

    def inputs(indices):
        if pooled is None:
            return profiles[indices]
        # Exact rows of a 3x3 convolution. Build only the queried item blocks.
        kernel = (pooled @ model.global_filters).view(1, 1, 3, 3)
        window = neighbors[indices].transpose(1, 2).unsqueeze(1)
        return F.conv2d(window, kernel, padding=(0, 1))[:, 0, 0, :]

    @torch.no_grad()
    def predict(role):
        u, i = role_ids[role]
        result = torch.empty(len(i), device=device)
        first = torch.argsort(i)
        order = i[first]
        unique = torch.unique_consecutive(order)
        for block in unique.split(batch):
            left = int(torch.searchsorted(order, block[0], right=False))
            right = int(torch.searchsorted(order, block[-1], right=True))
            row = first[left:right]
            loc = torch.searchsorted(block, i[row])
            fitted, _ = model(inputs(block))
            result[row] = (fitted[loc, u[row]] + center).clamp(1, 5)
        return result.cpu()

    def train_stage(stage, max_epochs, initial=False):
        model.eval()
        best = float((predict("val") - roles["val"][2]).square().mean().sqrt()) if initial else float("inf")
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = 0
        for epoch in range(1, max_epochs + 1):
            model.train()
            for block in active[torch.randperm(len(active), device=device)].split(batch):
                reconstructed, penalty = model(inputs(block))
                error = (reconstructed - profiles[block])[observed[block]]
                loss = error.square().mean() + config["kernel_penalty"] * penalty
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            model.eval()
            value = float((predict("val") - roles["val"][2]).square().mean().sqrt())
            trace.append({"stage": stage, "epoch": epoch, "selection_rmse": value})
            if value < best - 1e-7:
                best, best_epoch, best_state = value, epoch, copy.deepcopy(model.state_dict())
            if epoch - best_epoch >= config["patience"]:
                break
        model.load_state_dict(best_state)
        return best_epoch, best

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    local_epoch, selected = train_stage("local", config["local_epochs"])
    global_epoch = 0
    if global_stage:
        with torch.no_grad():
            groups = torch.arange(data.num_items, device=device).split(batch)
            pooled = torch.cat([(model(profiles[ids])[0] + center).clamp(1, 5).mean(dim=1) for ids in groups])
            pooled = pooled / pooled.sum()
            neighbors = F.pad(profiles, (0, 0, 1, 1)).unfold(0, 3, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"] / 2, weight_decay=config["weight_decay"])
        global_epoch, selected = train_stage("global", config["global_epochs"], initial=True)
    model.eval()
    predictions = {role: predict(role) for role in roles}
    report = {
        "implementation": code,
        "fidelity": "compact structural reproduction on matched cohorts",
        "source": "https://doi.org/10.1145/3459637.3482112" if global_stage else "https://proceedings.mlr.press/v80/muller18a.html",
        "data": dataset,
        "device": str(device),
        "seed": 11,
        "parameters": sum(p.numel() for p in model.parameters()),
        "selected_epoch": local_epoch + global_epoch,
        "local_epoch": local_epoch,
        "global_epoch": global_epoch,
        "selection": selected,
        "fit_sec": time.perf_counter() - start,
        "history": trace,
        "config": config,
    }
    return predictions, report
