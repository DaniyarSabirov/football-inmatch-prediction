r"""Neural model families of experiment 9 (torch; run ONLY in torch worker processes, never with xgboost).

Inputs: history ids H = x_t^{(w)} (n, w) with <START> = 15, and Z = phi(s_t) (n, d), the experiment-8
``SpatialPreprocessor`` (training-partition mean imputation + missing indicators + standardisation,
categorical zones one-hot) fitted on the outer-training rows only.

MLP (``MLPFusion``): the input is x_t = [one-hot(H_w); Z]. The first affine layer is computed as
    a_1 = sum_j W_1[:, col_j] + W_S Z + b_1
(sum of the active one-hot columns = W_1 one-hot(H_w), an exact identity), followed by ReLU / dropout and
Linear(128 -> 64) / ReLU / dropout / Linear(64 -> 15). Initialisation = nn.Linear default on the full input
width (U(-1/sqrt(fan_in), 1/sqrt(fan_in))). Logits only; softmax is applied once, in float64, at inference.

LSTM fusion (``LSTMFusion``): the window is fed oldest -> newest as one-hot vectors over the 16-symbol
vocabulary (6C representation), h_t = last-layer hidden state after e_t of a stateless 2-layer LSTM
(h_0 = c_0 = 0 for every window; no state crosses windows, matches or periods); u_t = [h_t; Z];
logits = Linear(64 -> 15)(dropout(ReLU(Linear(|u| -> 64)(u)))). ``FusionHead`` is the same head on Z alone
(no sequence branch; it is NOT an LSTM and is labelled accordingly).

Training (6B / 6C rules, fixed candidate): AdamW (weight decay on weight matrices only), batch 512, at most
60 epochs, early stopping on the strict log loss of the stopping matches (10 % of the outer-training
matches, 6B/6C split), patience 5, best epoch restored; loss = F.cross_entropy on LOGITS (log-softmax inside,
no double softmax). Deterministic algorithms; seeds derived per (fit, epoch).
"""

from __future__ import annotations

import io
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

K = 15
V = 16                 # history vocabulary (15 classes + <START>)


def onehot_columns(H: np.ndarray) -> np.ndarray:
    """Column index of each window position in the 15 + 16 (w - 1) one-hot layout of event_history.encode."""
    H = np.asarray(H, dtype=np.int64)
    w = H.shape[1]
    widths = [V] * (w - 1) + [K]
    if w and (H[:, -1] == 15).any():
        raise ValueError("the current event e_t can never be <START>")
    offs = np.r_[0, np.cumsum(widths)[:-1]].astype(np.int64)
    return H + offs[None, :] if w else np.zeros((len(H), 0), np.int64)


def onehot_width(w: int) -> int:
    return K + V * (w - 1) if w else 0


class MLPFusion(nn.Module):
    def __init__(self, window: int, d_spatial: int, hidden: list[int], dropout: float):
        super().__init__()
        self.window, self.d = int(window), int(d_spatial)
        n_oh = onehot_width(self.window)
        fan_in = n_oh + self.d
        if fan_in == 0:
            raise ValueError("empty input")
        h1 = int(hidden[0])
        bound = 1.0 / np.sqrt(fan_in)
        self.emb = nn.Embedding(n_oh, h1) if n_oh else None
        self.lin_s = nn.Linear(self.d, h1, bias=False) if self.d else None
        self.bias1 = nn.Parameter(torch.empty(h1))
        if self.emb is not None:
            nn.init.uniform_(self.emb.weight, -bound, bound)
        if self.lin_s is not None:
            nn.init.uniform_(self.lin_s.weight, -bound, bound)
        nn.init.uniform_(self.bias1, -bound, bound)
        layers: list[nn.Module] = []
        sizes = [h1] + [int(h) for h in hidden[1:]] + [K]
        for a, b in zip(sizes[:-1], sizes[1:]):
            layers += [nn.ReLU(), nn.Dropout(float(dropout)), nn.Linear(a, b)]
        self.body = nn.Sequential(*layers)

    def forward(self, idx: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        a = self.bias1.expand(len(z), -1)
        if self.emb is not None:
            a = a + self.emb(idx).sum(dim=1)
        if self.lin_s is not None:
            a = a + self.lin_s(z)
        return self.body(a)


class LSTMFusion(nn.Module):
    def __init__(self, window: int, d_spatial: int, hidden: int, layers: int, head_hidden: int, dropout: float):
        super().__init__()
        self.window, self.d = int(window), int(d_spatial)
        self.lstm = nn.LSTM(V, int(hidden), num_layers=int(layers), batch_first=True) if self.window else None
        d_u = (int(hidden) if self.window else 0) + self.d
        if d_u == 0:
            raise ValueError("empty input")
        self.head = nn.Sequential(nn.Linear(d_u, int(head_hidden)), nn.ReLU(), nn.Dropout(float(dropout)),
                                  nn.Linear(int(head_hidden), K))

    def forward(self, ids: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        parts = []
        if self.lstm is not None:
            x = F.one_hot(ids, V).float()                    # (B, w, 16), oldest first
            out, _ = self.lstm(x)                            # stateless: zero initial state per window
            parts.append(out[:, -1, :])                      # h_t after the current event e_t
        if self.d:
            parts.append(z)
        return self.head(torch.cat(parts, dim=1))


def build(kind: str, window: int, d: int, cand: dict, seed: int) -> nn.Module:
    torch.manual_seed(int(seed))
    if kind == "MLP":
        return MLPFusion(window, d, cand["hidden"], cand["dropout"])
    return LSTMFusion(window, d, cand["hidden"], cand["layers"], cand.get("head_hidden", 64), cand["dropout"])


def make_optimizer(model: nn.Module, cand: dict, tcfg: dict) -> torch.optim.Optimizer:
    decay = [p for n, p in model.named_parameters() if n.endswith("weight") or "weight_" in n.split(".")[-1]]
    ids = {id(p) for p in decay}
    no_decay = [p for p in model.parameters() if id(p) not in ids]
    return torch.optim.AdamW([{"params": decay, "weight_decay": float(cand["weight_decay"])},
                              {"params": no_decay, "weight_decay": 0.0}],
                             lr=float(cand["lr"]), betas=tuple(tcfg["betas"]), eps=float(tcfg["eps"]))


def model_inputs(kind: str, H: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(onehot_columns(H) if kind == "MLP" else np.asarray(H, np.int64))


@torch.no_grad()
def logits(model: nn.Module, a: torch.Tensor, z: torch.Tensor, batch: int = 65536) -> torch.Tensor:
    model.eval()
    return torch.cat([model(a[i:i + batch], z[i:i + batch]) for i in range(0, len(z), batch)]) if len(z) else torch.empty(0, K)


def mean_nll(model, a, z, y) -> float:
    lz = logits(model, a, z).double()
    return float(-lz.log_softmax(dim=1)[torch.arange(len(y)), y].mean())


def softmax64(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, np.float64)
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def predict_proba(model, a, z) -> np.ndarray:
    return softmax64(logits(model, a, z).double().numpy())


def _seed(*parts) -> int:
    return int(np.random.SeedSequence([int(p) for p in parts]).generate_state(1, dtype=np.uint32)[0])


def _save_atomic(path: Path, obj) -> None:
    buf = io.BytesIO()
    torch.save(obj, buf)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(buf.getvalue())
    os.replace(tmp, path)


def train(kind: str, window: int, d: int, cand: dict, tcfg: dict, seed: int,
          a_fit, z_fit, y_fit, a_stop, z_stop, y_stop, resume_path: Path | None = None, log=None,
          heartbeat=None) -> dict:
    """Fit with early stopping; epoch-boundary checkpoints in ``resume_path`` (resumable)."""
    t0 = time.perf_counter()
    model = build(kind, window, d, cand, seed)
    opt = make_optimizer(model, cand, tcfg)
    start, best, best_epoch, bad, hist = 0, float("inf"), 0, 0, []
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if resume_path is not None and resume_path.exists():
        ck = torch.load(resume_path, weights_only=False)
        if ck["seed"] == seed and ck["cand"] == cand and ck["n_fit"] == len(y_fit):
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            start, best, best_epoch, bad, hist, best_state = ck["epoch"], ck["best"], ck["best_epoch"], ck["bad"], ck["hist"], ck["best_state"]
            if log:
                log(f"    resumed at epoch {start}")
    if start == 0:
        best = mean_nll(model, a_stop, z_stop, y_stop)
        hist.append({"epoch": 0, "train_loss": None, "stop_log_loss": best, "seconds": 0.0})
    n, bs = len(y_fit), int(tcfg["batch_size"])
    reason = "max_epochs"
    for epoch in range(start, int(tcfg["max_epochs"])):
        if bad >= int(tcfg["patience"]):
            reason = "patience"
            break
        te = time.perf_counter()
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(_seed(seed, 1, epoch)))
        torch.manual_seed(_seed(seed, 2, epoch))
        np.random.seed(_seed(seed, 3, epoch))
        random.seed(_seed(seed, 4, epoch))
        model.train()
        loss_sum, gmax = 0.0, 0.0
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            loss = F.cross_entropy(model(a_fit[b], z_fit[b]), y_fit[b])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch + 1}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            g = torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in model.parameters() if p.grad is not None))
            if not torch.isfinite(g):
                raise FloatingPointError(f"non-finite gradient at epoch {epoch + 1}")
            gmax = max(gmax, float(g))
            opt.step()
            loss_sum += float(loss.detach()) * len(b)
        stop = mean_nll(model, a_stop, z_stop, y_stop)
        if not np.isfinite(stop):
            raise FloatingPointError("non-finite stopping loss")
        hist.append({"epoch": epoch + 1, "train_loss": loss_sum / n, "stop_log_loss": stop, "grad_norm_max": gmax,
                     "seconds": time.perf_counter() - te})
        if stop < best - float(tcfg["min_delta"]):
            best, best_epoch, bad = stop, epoch + 1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if resume_path is not None:
            _save_atomic(resume_path, {"seed": seed, "cand": cand, "n_fit": len(y_fit), "model": model.state_dict(),
                                       "opt": opt.state_dict(), "epoch": epoch + 1, "best": best, "best_epoch": best_epoch,
                                       "bad": bad, "hist": hist, "best_state": best_state})
        msg = (f"    epoch {epoch + 1}: train {loss_sum / n:.5f} stop {stop:.5f} best@{best_epoch} "
               f"({time.perf_counter() - te:.1f}s)")
        if log:
            log(msg)
        if heartbeat:
            heartbeat(msg.strip())
    else:
        reason = "max_epochs"
    if bad >= int(tcfg["patience"]):
        reason = "patience"
    model.load_state_dict(best_state)
    model.eval()
    n_params = int(sum(p.numel() for p in model.parameters()))
    return {"model": model, "best_epoch": best_epoch, "best_stop_log_loss": best, "epochs_run": len(hist) - 1,
            "stop_reason": reason, "history": hist, "seconds": time.perf_counter() - t0, "n_parameters": n_params}


def state_bytes(model: nn.Module) -> bytes:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getvalue()


__all__ = ["MLPFusion", "LSTMFusion", "build", "train", "predict_proba", "model_inputs", "onehot_columns",
           "onehot_width", "softmax64", "state_bytes", "mean_nll"]
