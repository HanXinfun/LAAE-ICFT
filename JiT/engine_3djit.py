"""engine_3djit.py

Minimal training/evaluation helpers for the 3D JiT denoiser.

This is intentionally lightweight and matches the style of your existing
main.py (single-process training). It does **not** depend on util.misc or DDP.

You can use these helpers from main_3djit.py, but they are also usable as
standalone utilities.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple, Dict

import torch


@torch.no_grad()
def _safe_float(x):
    if isinstance(x, (int, float)):
        return float(x)
    if torch.is_tensor(x):
        return float(x.detach().cpu().item())
    return float(x)


def train_one_epoch_3djit(
    denoiser,
    data_loader,
    optimizer,
    device,
    epoch: int,
    *,
    grad_clip: Optional[float] = None,
    use_amp: bool = False,
) -> Dict[str, float]:
    """Train one epoch.

    Expects data_loader to yield (MRI, latent, name, label) like your TwoDataset.
    """
    denoiser.train(True)
    total_loss = 0.0
    n = 0

    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    for step, (mri, latent, _name, label) in enumerate(data_loader):
        label = label.to(device)

        # Ensure tensors are torch + correct shape (B,1,D,H,W)
        if not torch.is_tensor(mri):
            mri = torch.tensor(mri)
        if not torch.is_tensor(latent):
            latent = torch.tensor(latent)

        if mri.ndim == 4:
            mri = mri.unsqueeze(1)
        if latent.ndim == 4:
            latent = latent.unsqueeze(1)

        mri = mri.to(device)
        latent = latent.to(device)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            loss = denoiser(latent, mri, label)

        if not math.isfinite(_safe_float(loss)):
            raise RuntimeError(f"Non-finite loss at epoch={epoch} step={step}: {loss}")

        scaler.scale(loss).backward()
        if grad_clip is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(denoiser.parameters(), grad_clip)

        scaler.step(optimizer)
        scaler.update()

        denoiser.update_ema()

        total_loss += _safe_float(loss)
        n += 1

    return {"loss": total_loss / max(n, 1)}


@torch.no_grad()
def sample_latent_3djit(denoiser, mri: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    denoiser.eval()
    return denoiser.generate(mri, label)
