import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtQuick import QQuickImageProvider


def numpy_to_qimage(frame: np.ndarray) -> QImage:
    if frame.ndim == 2:
        height, width = frame.shape
        return QImage(
            frame.tobytes(),
            width,
            height,
            width,
            QImage.Format.Format_Grayscale8,
        ).copy()

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    return QImage(
        rgb.tobytes(),
        width,
        height,
        width * 3,
        QImage.Format.Format_RGB888,
    ).copy()


class FrameImageProvider(QQuickImageProvider):
    def __init__(self) -> None:
        super().__init__(QQuickImageProvider.ImageType.Image)
        self._live = QImage(640, 480, QImage.Format.Format_RGB888)
        self._live.fill(Qt.GlobalColor.black)
        self._mask = QImage(640, 480, QImage.Format.Format_Grayscale8)
        self._mask.fill(Qt.GlobalColor.white)
        self._pattern = QImage(640, 120, QImage.Format.Format_RGB888)
        self._pattern.fill(Qt.GlobalColor.black)
        self._reference = None

    def set_live(self, frame: np.ndarray) -> None:
        self._live = numpy_to_qimage(frame)

    def set_mask(self, mask: np.ndarray) -> None:
        self._mask = numpy_to_qimage(mask)

    def set_reference(self, reference: np.ndarray) -> None:
        self._reference = reference.copy()
        self._pattern = numpy_to_qimage(self._reference)

    def set_pattern_outlines(self, outlines: list[np.ndarray]) -> None:
        if self._reference is None:
            return

        pattern = self._reference.copy()
        for outline in outlines:
            points = np.rint(outline).astype(np.int32)
            cv2.polylines(pattern, [points], True, (0, 0, 0), 12, cv2.LINE_AA)
            cv2.polylines(pattern, [points], True, (0, 255, 0), 6, cv2.LINE_AA)
        self._pattern = numpy_to_qimage(pattern)

    def requestImage(self, image_id, size, requested_size):
        if image_id.startswith("live"):
            image = self._live
        elif image_id.startswith("mask"):
            image = self._mask
        else:
            image = self._pattern
        if size is not None:
            size.setWidth(image.width())
            size.setHeight(image.height())
        return image
