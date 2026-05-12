from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

_log = logging.getLogger(__name__)


@dataclass
class BackboneResult:
    pyramid: list[Tensor]
    detections: Any | None = None


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int) -> None:
        padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )


class MockYOLO26Backbone(nn.Module):
    def __init__(self, num_detection_classes: int) -> None:
        super().__init__()
        self.out_channels = [128, 256, 512]
        self.stem = ConvBlock(3, 32, kernel_size=3, stride=2)
        self.stage1 = nn.Sequential(
            ConvBlock(32, 64, kernel_size=3, stride=2),
            ConvBlock(64, 128, kernel_size=3, stride=1),
        )
        self.stage2 = nn.Sequential(
            ConvBlock(128, 256, kernel_size=3, stride=2),
            ConvBlock(256, 256, kernel_size=3, stride=1),
        )
        self.stage3 = nn.Sequential(
            ConvBlock(256, 512, kernel_size=3, stride=2),
            ConvBlock(512, 512, kernel_size=3, stride=1),
        )
        self.detection_head = nn.ModuleList(
            [nn.Conv2d(channels, num_detection_classes + 5, kernel_size=1) for channels in self.out_channels]
        )

    def forward(self, images: Tensor) -> BackboneResult:
        features = self.stem(images)
        p3 = self.stage1(features)
        p4 = self.stage2(p3)
        p5 = self.stage3(p4)
        detections = [head(feature) for head, feature in zip(self.detection_head, [p3, p4, p5])]
        return BackboneResult(pyramid=[p3, p4, p5], detections=detections)

    def compute_detection_loss(
        self,
        batch: dict[str, Any],
        outputs: dict[str, Any],
        *,
        allow_mock_detection: bool,
    ) -> Tensor:
        if not allow_mock_detection:
            raise RuntimeError(
                "Mock backbone cannot train the detection branch. Use the smoke config only for scaffold validation."
            )
        reference = outputs["drivable_area"]
        return reference.new_zeros(())


class ExternalYOLO26Backbone(nn.Module):
    """
    Wraps a YOLO11 backbone (Ultralytics) as the YOLO26 feature extractor.

    On init:
      - Loads from `checkpoint` if the file exists, otherwise auto-downloads the
        corresponding YOLO11 variant (e.g. yolo26s → yolo11s.pt).
      - Registers forward hooks on the three layers that feed the Detect head
        (P3/P4/P5 neck outputs) to capture pyramid features without modifying
        the underlying model graph.
      - Runs a single dummy forward pass to measure raw channel widths, then
        adds 1×1 projection convolutions so the pyramid always matches the
        `feature_channels` expected by the segmentation and geometry heads.

    Detection loss:
      Uses YOLO11's built-in v8DetectionLoss via DetectionModel.loss().
      GT boxes (bbox_xyxy in 1280×720 original image space) are converted to
      normalised xywh and remapped from our 5-class vocabulary to COCO-80 indices
      before being passed to the Ultralytics criterion.
      Set `allow_mock_detection: true` to skip detection loss (useful while
      the segmentation heads are still warming up).

    Class mapping (our index → COCO-80 0-indexed):
      0 car → 2,  1 bus → 5,  2 truck → 7,  3 motorcycle → 3,  4 bicycle → 1

    Variant mapping:
      yolo26n → yolo11n.pt
      yolo26s → yolo11s.pt
      yolo26m → yolo11m.pt
      yolo26l → yolo11l.pt
      yolo26x → yolo11x.pt
    """

    _VARIANT_MAP: dict[str, str] = {
        "yolo26n": "yolo11n",
        "yolo26s": "yolo11s",
        "yolo26m": "yolo11m",
        "yolo26l": "yolo11l",
        "yolo26x": "yolo11x",
    }

    # Maps our 5-class dataset index to the corresponding COCO-80 0-indexed class.
    _OUR_CLASS_TO_COCO: dict[int, int] = {
        0: 2,  # car
        1: 5,  # bus
        2: 7,  # truck
        3: 3,  # motorcycle
        4: 1,  # bicycle
    }

    # BDD100K native image resolution used when the GT boxes were annotated.
    _BDD100K_W: float = 1280.0
    _BDD100K_H: float = 720.0

    def __init__(self, variant: str, checkpoint: Path | None, feature_channels: list[int]) -> None:
        super().__init__()
        try:
            from ultralytics import YOLO as UltralyticsYOLO
        except ImportError as exc:
            raise RuntimeError(
                "ultralytics is not installed. Run: pip install ultralytics"
            ) from exc

        model_name = (
            str(checkpoint)
            if checkpoint is not None and Path(checkpoint).exists()
            else f"{self._VARIANT_MAP.get(variant, 'yolo11s')}.pt"
        )
        ultra = UltralyticsYOLO(model_name)
        self._inner: nn.Module = ultra.model.float()

        # Ensure model.args is attribute-accessible and contains the detection-loss
        # hyperparameters (box/cls/dfl gain).  Pretrained COCO checkpoints may store
        # args as a plain dict without these keys; the Ultralytics v8DetectionLoss
        # accesses them as attributes, so they must be present.
        self._prepare_model_args()

        # Find the indices of the neck output layers (inputs to the Detect head).
        self._pyramid_indices: list[int] = self._find_pyramid_indices()
        self._captured: dict[int, Tensor] = {}
        self._hook_handles: list[Any] = []
        self._register_hooks()

        # Probe raw channel sizes with a dummy pass, then build projection layers.
        raw_channels = self._probe_channels()
        self.channel_proj = nn.ModuleList([
            nn.Identity() if raw == exp else nn.Conv2d(raw, exp, kernel_size=1, bias=False)
            for raw, exp in zip(raw_channels, feature_channels)
        ])
        self.out_channels = feature_channels

    # Default detection-loss hyperparameters matching Ultralytics YOLO11 training defaults.
    _DEFAULT_DETECTION_HYP: dict[str, float] = {"box": 7.5, "cls": 0.5, "dfl": 1.5}

    def _prepare_model_args(self) -> None:
        """Ensure self._inner.args is attribute-accessible with the required loss hyps.

        Pretrained inference checkpoints store args as a plain dict that may be missing
        the box/cls/dfl gain keys.  v8DetectionLoss accesses these as attributes
        (self.hyp.box etc.), so we convert to SimpleNamespace and inject defaults.
        """
        raw = self._inner.args
        if isinstance(raw, dict):
            merged: dict[str, Any] = {**self._DEFAULT_DETECTION_HYP, **raw}
            # Fill in any None values that override our defaults.
            for k, default in self._DEFAULT_DETECTION_HYP.items():
                if merged.get(k) is None:
                    merged[k] = default
            self._inner.args = SimpleNamespace(**merged)
        else:
            # Already a namespace — just patch any missing/None gain keys.
            for k, default in self._DEFAULT_DETECTION_HYP.items():
                if getattr(raw, k, None) is None:
                    setattr(raw, k, default)

    def _find_pyramid_indices(self) -> list[int]:
        layers = list(self._inner.model)
        detect = layers[-1]
        # Ultralytics layers carry an `f` attribute listing their input layer indices.
        if hasattr(detect, "f") and isinstance(detect.f, (list, tuple)):
            n = len(layers)
            return sorted(i if i >= 0 else n + i for i in detect.f)
        # Fallback: the three layers immediately before the Detect layer.
        n = len(layers)
        return [n - 4, n - 3, n - 2]

    def _register_hooks(self) -> None:
        layers = list(self._inner.model)
        for idx in self._pyramid_indices:
            handle = layers[idx].register_forward_hook(
                lambda _m, _inp, out, i=idx: self._captured.__setitem__(i, out)
            )
            self._hook_handles.append(handle)

    def _probe_channels(self) -> list[int]:
        self._captured.clear()
        device = next(self._inner.parameters()).device
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 64, 64, device=device)
            self._inner(dummy)
        return [self._captured[i].shape[1] for i in self._pyramid_indices]

    def forward(self, images: Tensor) -> BackboneResult:
        self._captured.clear()
        detections = self._inner(images)
        pyramid = [
            proj(self._captured[idx])
            for idx, proj in zip(self._pyramid_indices, self.channel_proj)
        ]
        return BackboneResult(pyramid=pyramid, detections=detections)

    def compute_detection_loss(
        self,
        batch: dict[str, Any],
        outputs: dict[str, Any],
        *,
        allow_mock_detection: bool,
    ) -> Tensor:
        reference = outputs["drivable_area"]

        if allow_mock_detection:
            return reference.new_zeros(())

        # In eval/val mode the inner model returns post-NMS tensors, not the raw
        # multi-scale predictions that the loss criterion expects.  Skip detection
        # loss on the validation pass; mAP is evaluated offline.
        if not self.training:
            return reference.new_zeros(())

        raw_preds = outputs["detections"]
        device = reference.device

        # Detect.stride is a plain tensor attribute (not a registered buffer), so
        # nn.Module.to(device) does not move it.  Ensure it is on the right device
        # before the loss criterion is lazily initialised on the first call;
        # a device mismatch inside v8DetectionLoss otherwise causes a silent zero.
        detect_head = self._inner.model[-1]
        if hasattr(detect_head, "stride") and detect_head.stride.device != device:
            detect_head.stride = detect_head.stride.to(device)
            # If the criterion was already built with a stale CPU stride, drop it
            # so it is re-initialised with the corrected device on the next call.
            if hasattr(self._inner, "criterion"):
                del self._inner.criterion

        # Build the Ultralytics-format batch from our GT.
        gt_list: list[list[dict[str, Any]]] = batch["detections"]
        cls_list: list[int] = []
        bboxes_list: list[list[float]] = []
        batch_idx_list: list[int] = []

        for img_idx, dets in enumerate(gt_list):
            for det in dets:
                our_cls = int(det["class_id"])
                coco_cls = self._OUR_CLASS_TO_COCO.get(our_cls)
                if coco_cls is None:
                    continue
                x1, y1, x2, y2 = det["bbox_xyxy"]
                # Normalise to [0, 1] by the original BDD100K image dimensions.
                # Because we simply resize (no letterbox), the relative position
                # of each coordinate is preserved regardless of the new canvas size.
                cx = (x1 + x2) / (2.0 * self._BDD100K_W)
                cy = (y1 + y2) / (2.0 * self._BDD100K_H)
                w = (x2 - x1) / self._BDD100K_W
                h = (y2 - y1) / self._BDD100K_H
                # Clamp to avoid out-of-range boxes from annotation noise.
                cx = max(0.0, min(1.0, cx))
                cy = max(0.0, min(1.0, cy))
                w = max(0.0, min(1.0, w))
                h = max(0.0, min(1.0, h))
                if w <= 0 or h <= 0:
                    continue
                cls_list.append(coco_cls)
                bboxes_list.append([cx, cy, w, h])
                batch_idx_list.append(img_idx)

        if not cls_list:
            return reference.new_zeros(())

        ultra_batch = {
            "img": batch["images"],
            "cls": torch.tensor(cls_list, dtype=torch.float32, device=device).unsqueeze(1),
            "bboxes": torch.tensor(bboxes_list, dtype=torch.float32, device=device),
            "batch_idx": torch.tensor(batch_idx_list, dtype=torch.float32, device=device),
        }

        try:
            # self._inner.loss() returns (loss_3elem, loss_3elem_detach) in
            # ultralytics 8.4+.  Sum the per-component losses to get a scalar.
            loss_components, _ = self._inner.loss(ultra_batch, raw_preds)
            return loss_components.sum()
        except Exception as exc:
            _log.warning("Detection loss computation failed (skipping this batch): %s", exc, exc_info=True)
            return reference.new_zeros(())


class LightweightSegmentationHead(nn.Module):
    def __init__(self, in_channels: list[int], hidden_channels: int) -> None:
        super().__init__()
        fused_channels = sum(in_channels)
        self.fuse = nn.Sequential(
            ConvBlock(fused_channels, hidden_channels, kernel_size=3, stride=1),
            ConvBlock(hidden_channels, hidden_channels, kernel_size=3, stride=1),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
        )

    def forward(self, pyramid: list[Tensor], output_size: tuple[int, int]) -> Tensor:
        target_size = pyramid[0].shape[-2:]
        resized = []
        for feature in pyramid:
            if feature.shape[-2:] != target_size:
                feature = F.interpolate(feature, size=target_size, mode="bilinear", align_corners=False)
            resized.append(feature)
        logits = self.fuse(torch.cat(resized, dim=1))
        return F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)


class GeometryHead(nn.Module):
    def __init__(self, in_channels: int, output_dim: int) -> None:
        super().__init__()
        hidden_channels = max(in_channels // 2, output_dim)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels, hidden_channels),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_channels, output_dim),
        )

    def forward(self, feature: Tensor) -> Tensor:
        return self.regressor(self.pool(feature))


class YOLO26MultiTaskModel(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        segmentation_hidden_channels: int,
        geometry_enabled: bool,
        geometry_output_dim: int,
        allow_mock_detection: bool,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.allow_mock_detection = allow_mock_detection
        self.drivable_head = LightweightSegmentationHead(backbone.out_channels, segmentation_hidden_channels)
        self.lane_head = LightweightSegmentationHead(backbone.out_channels, segmentation_hidden_channels)
        self.geometry_head = None
        if geometry_enabled:
            self.geometry_head = GeometryHead(backbone.out_channels[-1], geometry_output_dim)

    def forward(self, images: Tensor) -> dict[str, Any]:
        backbone_result = self.backbone(images)
        output_size = tuple(images.shape[-2:])
        outputs: dict[str, Any] = {
            "detections": backbone_result.detections,
            "drivable_area": self.drivable_head(backbone_result.pyramid, output_size),
            "lane_lines": self.lane_head(backbone_result.pyramid, output_size),
            "geometry": None,
        }
        if self.geometry_head is not None:
            outputs["geometry"] = self.geometry_head(backbone_result.pyramid[-1])
        return outputs

    def compute_detection_loss(self, batch: dict[str, Any], outputs: dict[str, Any]) -> Tensor:
        return self.backbone.compute_detection_loss(
            batch,
            outputs,
            allow_mock_detection=self.allow_mock_detection,
        )


def build_model(config: dict[str, Any]) -> YOLO26MultiTaskModel:
    model_config = config["model"]
    dataset_classes = config["dataset"]["labels"]["detection_classes"]
    provider = model_config["provider"]
    if provider == "mock":
        backbone = MockYOLO26Backbone(num_detection_classes=len(dataset_classes))
    elif provider == "external_yolo26":
        checkpoint = model_config.get("checkpoint")
        backbone = ExternalYOLO26Backbone(
            variant=model_config["variant"],
            checkpoint=Path(checkpoint) if checkpoint else None,
            feature_channels=list(model_config["feature_channels"]),
        )
    else:
        raise ValueError(f"Unsupported model provider: {provider}")

    geometry_config = model_config.get("geometry_head", {})
    return YOLO26MultiTaskModel(
        backbone=backbone,
        segmentation_hidden_channels=int(model_config["segmentation_hidden_channels"]),
        geometry_enabled=bool(geometry_config.get("enabled", False)),
        geometry_output_dim=int(geometry_config.get("output_dim", 4)),
        allow_mock_detection=bool(model_config.get("allow_mock_detection", False)),
    )
