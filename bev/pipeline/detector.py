"""YOLOPv2 joint detection + segmentation wrapper.

This module isolates all model I/O so the rest of the pipeline never
touches raw PyTorch tensors or TorchScript internals.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F


class YOLOPv2Detector:
    """Load a YOLOPv2 TorchScript model and run forward passes.

    Parameters
    ----------
    weights:
        Path to the ``*.pt`` TorchScript file.
    device:
        Device string passed to :func:`torch.device`.  ``'cpu'`` is safe
        everywhere; ``'0'`` selects the first CUDA GPU.
    img_size:
        Square side length (pixels) expected by the model.  Must be a
        multiple of 32.  Defaults to 640.
    """

    STRIDE: int = 32

    def __init__(self, weights: str, device: str = "cpu", img_size: int = 640) -> None:
        _device = torch.device(
            "cuda:0" if (device != "cpu" and torch.cuda.is_available()) else "cpu"
        )
        self.device = _device
        self.img_size = img_size
        self.half: bool = _device.type != "cpu"

        model = torch.jit.load(weights, map_location="cpu")
        model = model.to(_device)
        if self.half:
            model.half()
        model.eval()
        self.model = model

        # Warm-up run so the first real inference is not penalised
        with torch.no_grad():
            dummy = torch.zeros(1, 3, img_size, img_size, device=_device)
            if self.half:
                dummy = dummy.half()
            self.model(dummy)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    @torch.no_grad()
    def __call__(
        self, img: np.ndarray
    ) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
        """Run one forward pass.

        Parameters
        ----------
        img:
            CHW float32 numpy array in [0, 1] — the letterboxed frame
            produced by :class:`~bev.io.loader.LoadImages`.

        Returns
        -------
        pred:
            ``(1, N, 85)`` tensor with raw decoded predictions (before NMS).
        da_mask:
            ``H × W`` int32 array — drivable-area segmentation (1 = road).
        ll_mask:
            ``H × W`` int32 array — lane-line segmentation (1 = lane).
        """
        t = torch.from_numpy(img).to(self.device)
        if self.half:
            t = t.half()
        t = t.unsqueeze(0)  # → 1 × C × H × W

        [pred_raw, anchor_grid], seg, ll = self.model(t)
        pred = self._decode(pred_raw, anchor_grid)
        da_mask = self._da_mask(seg)
        ll_mask = self._ll_mask(ll)

        return pred, da_mask, ll_mask

    # ------------------------------------------------------------------
    # Private decode helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _decode(
        pred: List[torch.Tensor],
        anchor_grid: List[torch.Tensor],
    ) -> torch.Tensor:
        """Decode multi-scale raw outputs into a single ``(1, N, 85)`` tensor."""
        strides = [8, 16, 32]
        z: List[torch.Tensor] = []
        for i, stride in enumerate(strides):
            bs, _, ny, nx = pred[i].shape
            p = pred[i].view(bs, 3, 85, ny, nx).permute(0, 1, 3, 4, 2).contiguous()
            y = p.sigmoid()
            yv, xv = torch.meshgrid(
                torch.arange(ny, device=p.device),
                torch.arange(nx, device=p.device),
                indexing="ij",
            )
            grid = torch.stack((xv, yv), 2).view(1, 1, ny, nx, 2).float()
            y[..., 0:2] = (y[..., 0:2] * 2.0 - 0.5 + grid) * stride
            y[..., 2:4] = (y[..., 2:4] * 2.0) ** 2 * anchor_grid[i]
            z.append(y.view(bs, -1, 85))
        return torch.cat(z, 1)

    @staticmethod
    def _da_mask(seg: torch.Tensor) -> np.ndarray:
        da = seg[:, :, 12:372, :]
        da = F.interpolate(da, scale_factor=2, mode="bilinear", align_corners=False)
        _, da = torch.max(da, 1)
        return da.int().squeeze().cpu().numpy()

    @staticmethod
    def _ll_mask(ll: torch.Tensor) -> np.ndarray:
        ll_ = ll[:, :, 12:372, :]
        ll_ = F.interpolate(ll_, scale_factor=2, mode="bilinear", align_corners=False)
        ll_ = torch.round(ll_).squeeze(1)
        return ll_.int().squeeze().cpu().numpy()
