"""Thin camera input abstraction for the Vision worker."""

from __future__ import annotations

from abc import ABC, abstractmethod

import cv2


class CameraSource(ABC):
    """Minimal frame source contract used by the DeepFace pipeline."""

    source_id: str

    @abstractmethod
    def open(self) -> bool:
        """Open the source and return whether it is ready."""

    @abstractmethod
    def read(self):
        """Return ``(success, frame)`` using the OpenCV capture convention."""

    @abstractmethod
    def close(self) -> None:
        """Release source resources."""


class PCCameraSource(CameraSource):
    """OpenCV-backed camera attached directly to the PC."""

    source_id = "pc_camera"

    def __init__(self, camera_index: int = 0, width: int = 640, height: int = 480):
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self._capture = None

    def open(self) -> bool:
        self._capture = cv2.VideoCapture(self.camera_index)
        if not self._capture.isOpened():
            return False
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        return True

    def read(self):
        if self._capture is None:
            return False, None
        return self._capture.read()

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None


class PiCameraSource(CameraSource):
    """Future source for JPEG frames supplied by the Raspberry Pi.

    The later failover work can implement this contract without changing the
    DeepFace analysis or snapshot-writing pipeline.
    """

    source_id = "pi_camera"

    def open(self) -> bool:
        raise NotImplementedError("Pi Camera streaming is not implemented yet")

    def read(self):
        raise NotImplementedError("Pi Camera streaming is not implemented yet")

    def close(self) -> None:
        return None
