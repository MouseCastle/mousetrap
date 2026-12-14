"""
Example Python ML pipeline for MouseTrap (AST + Mechanical Trait LUT + Kineto / Probe).
Demonstrates:
  - Hot loop implicit GPU sync (`.item()`), blocking H2D (`.to("cuda")`), and loop `torch.cat`
  - Cold logging `.item()` outside hot loop (suppressed by PY_NON_CRITICAL_COLD when profiled)
  - Graph-break branch inside `forward()`
"""
import json
import numpy as np
import torch as th


class DemoBlock:
    def forward(self, x, weights):
        if x.sum() > 0:
            print("debug branch")
        parts = []
        for w in weights:
            gpu_w = w.to("cuda")
            parts.append(x @ gpu_w)
            out = th.cat(parts, dim=0)
            loss_val = out.mean().item()
        return out, loss_val


def cold_epoch_summary(final_loss):
    # Cold path (<5% wall time) — Wasted-Effort Guard suppresses when profiler confirms it is cold
    for _ in range(1):
        val = final_loss.item()
    return val


def load_metadata(records):
    out = []
    for raw in records:
        out.append(json.loads(raw))
    return np.concatenate([np.array([len(x)]) for x in out])
