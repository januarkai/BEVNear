"""Image / video loader for the BEV pipeline.

Supports:
  - Single image file
  - Single video file
  - Directory of images and/or videos
  - Glob pattern

Every frame is first rescaled to ``FRAME_W x FRAME_H`` and then
letterboxed to the requested ``img_size`` so that YOLOPv2 sees a
consistent input resolution.
"""
from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np

FRAME_W: int = 1280
FRAME_H: int = 720

IMG_FORMATS = {"bmp", "jpg", "jpeg", "png", "tif", "tiff", "dng", "webp", "mpo"}
VID_FORMATS = {"mov", "avi", "mp4", "mpg", "mpeg", "m4v", "wmv", "mkv"}


class LoadImages:
    """Iterate over image files, video files, or a mixed directory.

    Yields
    ------
    path : str
        Absolute path to the current source file.
    img : np.ndarray
        Letterboxed frame as a CHW float32 array in [0, 1].
    im0 : np.ndarray
        Original frame resized to ``FRAME_W x FRAME_H`` (BGR, HWC uint8).
    cap : cv2.VideoCapture | None
        The open capture object for video sources, or ``None`` for images.
    """

    def __init__(self, path: str, img_size: int = 640, stride: int = 32) -> None:
        p = str(Path(path).absolute())
        if "*" in p:
            files = sorted(glob.glob(p, recursive=True))
        elif os.path.isdir(p):
            files = sorted(glob.glob(os.path.join(p, "*.*")))
        elif os.path.isfile(p):
            files = [p]
        else:
            raise FileNotFoundError(f"Source not found: {p}")

        images = [f for f in files if Path(f).suffix.lstrip(".").lower() in IMG_FORMATS]
        videos = [f for f in files if Path(f).suffix.lstrip(".").lower() in VID_FORMATS]
        ni, nv = len(images), len(videos)

        if ni + nv == 0:
            raise RuntimeError(
                f"No supported media in {p}.\n"
                f"  images : {sorted(IMG_FORMATS)}\n"
                f"  videos : {sorted(VID_FORMATS)}"
            )

        self.img_size = img_size
        self.stride = stride
        self.files: list[str] = images + videos
        self.nf: int = ni + nv
        self.video_flag: list[bool] = [False] * ni + [True] * nv
        self.mode: str = "image"
        self.cap: Optional[cv2.VideoCapture] = None
        self.frame: int = 0
        self.nframes: int = 0

        if videos:
            self._open_video(videos[0])

    # ------------------------------------------------------------------
    # Iterator protocol
    # ------------------------------------------------------------------

    def __iter__(self) -> Iterator[Tuple[str, np.ndarray, np.ndarray, Optional[cv2.VideoCapture]]]:
        self.count = 0
        return self

    def __next__(self) -> Tuple[str, np.ndarray, np.ndarray, Optional[cv2.VideoCapture]]:
        if self.count == self.nf:
            raise StopIteration

        path = self.files[self.count]

        if self.video_flag[self.count]:
            self.mode = "video"
            ret, im0 = self.cap.read()  # type: ignore[union-attr]
            if not ret:
                self.count += 1
                self.cap.release()  # type: ignore[union-attr]
                if self.count == self.nf:
                    raise StopIteration
                path = self.files[self.count]
                self._open_video(path)
                ret, im0 = self.cap.read()  # type: ignore[union-attr]
            self.frame += 1
        else:
            self.count += 1
            im0 = cv2.imread(path)
            if im0 is None:
                raise IOError(f"Image not found: {path}")

        # Resize to canonical frame size, then letterbox for inference
        im0 = cv2.resize(im0, (FRAME_W, FRAME_H), interpolation=cv2.INTER_LINEAR)
        img = self._letterbox(im0, self.img_size, self.stride)

        # HWC BGR  →  CHW RGB, float32 [0, 1]
        img = img[:, :, ::-1].transpose(2, 0, 1)
        img = np.ascontiguousarray(img, dtype=np.float32) / 255.0

        return path, img, im0, self.cap

    def __len__(self) -> int:
        return self.nf

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _open_video(self, path: str) -> None:
        self.frame = 0
        self.cap = cv2.VideoCapture(path)
        self.nframes = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    @staticmethod
    def _letterbox(
        img: np.ndarray,
        new_size: int = 640,
        stride: int = 32,
        color: tuple = (114, 114, 114),
    ) -> np.ndarray:
        """Resize and pad ``img`` so both dimensions are multiples of ``stride``."""
        h, w = img.shape[:2]
        r = min(new_size / h, new_size / w)
        new_unpad_w = int(round(w * r))
        new_unpad_h = int(round(h * r))
        dw = new_size - new_unpad_w
        dh = new_size - new_unpad_h
        # Snap padding to stride grid
        dw = int(np.mod(dw, stride))
        dh = int(np.mod(dh, stride))

        if (w, h) != (new_unpad_w, new_unpad_h):
            img = cv2.resize(img, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)

        top, bottom = dh // 2, dh - dh // 2
        left, right = dw // 2, dw - dw // 2
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
        return img
