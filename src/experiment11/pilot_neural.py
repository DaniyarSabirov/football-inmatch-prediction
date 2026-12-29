"""Experiment 11 pilot: MLP training variants (class-weighted CE, focal loss) on the experiment-9 MLP.

``train_arm`` is a line-by-line copy of ``src/unified_spatial_experiment9/models_neural.train`` (without the
resume / heartbeat machinery) with exactly two optional changes:

* ``class_w`` (tensor of K positive weights): the minibatch loss is
      F.cross_entropy(z, y, weight=class_w)  =  sum_i w_{y_i} CE_i / sum_i w_{y_i}      (torch 'mean' reduction)
  and the early-stopping metric is the weighted NLL of the stopping rows, sum w_{y_i} NLL_i / sum w_{y_i};
* ``focal_gamma`` (> 0): loss = mean_i (1 - p_{i,y_i})^gamma * CE_i (Lin et al. 2017, without alpha), and the
  stopping metric is the same focal loss on the stopping rows.

With ``class_w=None`` and ``focal_gamma=None`` every tensor operation equals models_neural.train, which the pilot
checks bitwise against a stored checkpoint (reproduction gate) before any modified arm is interpreted.
Besides the model, the function returns the unweighted NLL on the fit rows and on the stopping rows at the
restored best epoch (generalisation-gap diagnostics).
"""
from __future__ import annotations

import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from src.unified_spatial_experiment9 import models_neural as NN


def _loss(z, y, class_w, focal_gamma):
    if focal_gamma:
        lp = z.log_softmax(dim=1).gather(1, y[:, None])[:, 0]
        return (-(1 - lp.exp()) ** focal_gamma * lp).mean()
    if class_w is not None:
        return F.cross_entropy(z, y, weight=class_w)
    return F.cross_entropy(z, y)


@torch.no_grad()
def stop_metric(model, a, z, y, class_w=None, focal_gamma=None) -> float:
    lz = NN.logits(model, a, z).double()
    lp = lz.log_softmax(dim=1)[torch.arange(len(y)), y]
    if focal_gamma:
        return float((-(1 - lp.exp()) ** focal_gamma * lp).mean())
    if class_w is not None:
        w = class_w.double()[y]
        return float((-lp * w).sum() / w.sum())
    return float(-lp.mean())


def train_arm(kind, window, d, cand, tcfg, seed, a_fit, z_fit, y_fit, a_stop, z_stop, y_stop,
              class_w=None, focal_gamma=None, log=None) -> dict:
    t0 = time.perf_counter()
    model = NN.build(kind, window, d, cand, seed)
    opt = NN.make_optimizer(model, cand, tcfg)
    best_epoch, bad, hist = 0, 0, []
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best = stop_metric(model, a_stop, z_stop, y_stop, class_w, focal_gamma)
    hist.append({"epoch": 0, "train_loss": None, "stop_metric": best, "seconds": 0.0})
    n, bs = len(y_fit), int(tcfg["batch_size"])
    reason = "max_epochs"
    for epoch in range(0, int(tcfg["max_epochs"])):
        if bad >= int(tcfg["patience"]):
            reason = "patience"
            break
        te = time.perf_counter()
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(NN._seed(seed, 1, epoch)))
        torch.manual_seed(NN._seed(seed, 2, epoch))
        np.random.seed(NN._seed(seed, 3, epoch))
        random.seed(NN._seed(seed, 4, epoch))
        model.train()
        loss_sum = 0.0
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            loss = _loss(model(a_fit[b], z_fit[b]), y_fit[b], class_w, focal_gamma)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch + 1}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            # models_neural.train computes the global gradient norm here (diagnostic only, no effect on the update)
            g = torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in model.parameters() if p.grad is not None))
            if not torch.isfinite(g):
                raise FloatingPointError(f"non-finite gradient at epoch {epoch + 1}")
            opt.step()
            loss_sum += float(loss.detach()) * len(b)
        stop = stop_metric(model, a_stop, z_stop, y_stop, class_w, focal_gamma)
        hist.append({"epoch": epoch + 1, "train_loss": loss_sum / n, "stop_metric": stop,
                     "seconds": time.perf_counter() - te})
        if stop < best - float(tcfg["min_delta"]):
            best, best_epoch, bad = stop, epoch + 1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if log:
            log(f"    epoch {epoch + 1}: train {loss_sum / n:.5f} stop {stop:.5f} best@{best_epoch}")
    if bad >= int(tcfg["patience"]):
        reason = "patience"
    model.load_state_dict(best_state)
    model.eval()
    return {"model": model, "best_epoch": best_epoch, "best_stop_metric": best, "epochs_run": len(hist) - 1,
            "stop_reason": reason, "history": hist, "seconds": time.perf_counter() - t0,
            "fit_nll_unweighted": NN.mean_nll(model, a_fit, z_fit, y_fit),
            "stop_nll_unweighted": NN.mean_nll(model, a_stop, z_stop, y_stop)}


def class_weights(y: np.ndarray, gamma: float, K: int = 15) -> np.ndarray:
    """w_c = (N / (K n_c))^gamma, rescaled so that mean_i w_{y_i} = 1 over the given rows."""
    n_c = np.bincount(y, minlength=K).astype(np.float64)
    if (n_c == 0).any():
        raise ValueError("a class is absent from the training rows")
    w = (len(y) / (K * n_c)) ** float(gamma)
    return w * len(y) / (w[y].sum())


__all__ = ["train_arm", "class_weights", "stop_metric"]
