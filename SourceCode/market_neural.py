"""V6 controls: permutation-invariant day encoder and lag-masking transfer."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from snapshot_features import CACHE, NODE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = (41, 73, 109)
ORIGINS = (100, 150, 200, 250, 275)
END = {100: 249, 150: 199, 200: 249, 250: 274, 275: 292}


class DaySet(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(d, 16), nn.SiLU(), nn.Linear(16, 8), nn.SiLU())
        self.readout = nn.Sequential(nn.Linear(16, 8), nn.SiLU(), nn.Linear(8, 1))

    def forward(self, batch, mask):
        encoded = self.encoder(batch)
        n = mask.sum(1)
        avg = (encoded * mask).sum(1) / n
        var = ((encoded - avg[:, None]).square() * mask).sum(1) / n
        return self.readout(torch.cat([avg, (var + 1e-6).sqrt()], 1)).flatten()


def train_set(inputs, mask, y, fit, start, end, seed):
    torch.manual_seed(seed)
    model = DaySet(inputs.shape[-1]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.006, weight_decay=.04)
    for _ in range(24):
        for days in torch.randperm(fit, device=DEVICE).split(32):
            pred = model(inputs[days], mask[days])
            loss = F.binary_cross_entropy_with_logits(pred, y[days])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        scores = model(inputs[start:end], mask[start:end]).cpu().numpy()
    return scores, model.cpu().state_dict()


def transfer(inputs, prev, pretext, target, boundary, fit, start, end, seed, warm):
    """Predict today's masked direction from lags 1..4, then slide the window to predict t+1."""
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 8), nn.SiLU(),
                          nn.Linear(8, 1)).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.03)
    size = boundary[fit]
    if warm:
        valid = torch.nonzero(pretext[:size] != 0).flatten()
        for _ in range(2):
            for idx in valid[torch.randperm(len(valid), device=DEVICE)].split(8192):
                loss = F.binary_cross_entropy_with_logits(model(prev[idx]).flatten(),
                                                          (pretext[idx] + 1.) / 2.)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
    # Matched optimizer, row order and supervised loss for scratch and pre-trained controls.
    torch.manual_seed(seed + 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.03)
    for _ in range(3):
        for idx in torch.randperm(size, device=DEVICE).split(8192):
            loss = F.mse_loss(model(inputs[idx]).flatten(), target[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        result = model(inputs[boundary[start]:boundary[end]]).flatten().cpu().numpy()
    return result, model.cpu().state_dict()


def run():
    torch.set_num_threads(4)
    rows = pd.read_parquet(CACHE / "rows.parquet")
    day = pd.read_parquet(CACHE / "daily.parquet")
    boundary = np.r_[0, rows.groupby("date_enc").size().cumsum().to_numpy()]
    assert np.array_equal(rows.date_enc, np.repeat(np.arange(293), np.diff(boundary)))
    tensor = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float32), device=DEVICE)
    cols = [*NODE, "s1", "s2", "s3", "s4"]
    all_inputs = tensor(rows[cols])
    sets = torch.nn.utils.rnn.pad_sequence(list(all_inputs.split(np.diff(boundary).tolist())), batch_first=True)
    valid = torch.arange(sets.size(1), device=DEVICE)[None, :] < tensor(np.diff(boundary))[:, None]
    mask = valid.float().unsqueeze(-1)
    y = tensor(day.rate)
    target = tensor(rows.label - rows.date_enc.map(day.rate))
    previous = tensor(rows[[f"{c}{i}" for c in "sn" for i in range(1, 5)]])
    current = tensor(rows[[f"{c}{i}" for c in "sn" for i in range(4)]])
    masked = tensor(rows.s0)
    for origin in ORIGINS:
        fit = min(origin - 1, 250)
        end = END[origin] + 1
        predictions = {}
        for mode in ("set", "warm", "cold"):
            scores = []
            for seed in SEEDS:
                if mode == "set":
                    pred, weights = train_set(sets, mask, y, fit, origin, end, seed)
                else:
                    pred, weights = transfer(current, previous, masked, target, boundary, fit,
                                             origin, end, seed, mode == "warm")
                if origin == 275:
                    torch.save(weights, CACHE / f"{mode}_{seed}.pt")
                scores.append(pred)
            predictions[mode] = np.mean(scores, axis=0)
            assert np.isfinite(predictions[mode]).all()
        np.savez_compressed(CACHE / f"neural_{origin}.npz", **predictions)
        print("neural", DEVICE, origin, "fit through", fit - 1, flush=True)


if __name__ == "__main__":
    run()
