import copy

import numpy as np
import torch
from torch import nn

from .config import RUL_CAP


class RULNet(nn.Module):
    """1D-CNN front end for local degradation patterns, GRU for the trend across the window."""

    def __init__(self, n_channels, width=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_channels, width, 5, padding=2), nn.GELU(),
            nn.Conv1d(width, width, 5, padding=2), nn.GELU(),
            nn.Conv1d(width, width, 3, padding=1), nn.GELU(),
        )
        self.gru = nn.GRU(width, width, batch_first=True)
        self.head = nn.Sequential(nn.Linear(2 * width, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, x):
        h = self.conv(x.transpose(1, 2))
        _, last = self.gru(h.transpose(1, 2))
        return self.head(torch.cat([last[-1], h.mean(-1)], dim=-1)).squeeze(-1)


@torch.no_grad()
def predict(model, X, device, batch=8192):
    """Inference only (no autograd). A handful of windows on the CPU runs on one thread: starting the thread
    pool costs more than the work, which is what a streamed reading needs."""
    model.eval()
    threads = torch.get_num_threads()
    if device == "cpu" and len(X) <= 64:
        torch.set_num_threads(1)
    try:
        with torch.inference_mode():
            out = [model(torch.as_tensor(X[i:i + batch], device=device)).float().cpu().numpy()
                   for i in range(0, len(X), batch)]
    finally:
        torch.set_num_threads(threads)
    return np.clip(np.concatenate(out) * RUL_CAP, 0, None)


def train(X_fit, y_fit, X_val, y_val, device, seed, epochs=60, patience=10, batch=512, lr=2e-3):
    """MSE on RUL scaled to [0, 1]; early stopping on held-out engines."""
    torch.manual_seed(seed)
    model = RULNet(X_fit.shape[-1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xf = torch.as_tensor(X_fit, device=device)
    yf = torch.as_tensor(y_fit / RUL_CAP, dtype=torch.float32, device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    best, best_state, stale = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Xf), device=device, generator=gen)
        for i in range(0, len(Xf), batch):
            idx = perm[i:i + batch]
            loss = nn.functional.mse_loss(model(Xf[idx]), yf[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        val = float(np.sqrt(np.mean((predict(model, X_val, device) - y_val) ** 2)))
        if val < best - 1e-3:
            best, best_state, stale = val, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    return model
