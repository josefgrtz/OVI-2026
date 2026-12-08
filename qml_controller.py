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

    def set_live(self, frame: np.ndarray) -> None:
        self._live = numpy_to_qimage(frame)

    def set_mask(self, mask: np.ndarray) -> None:
        self._mask = numpy_to_qimage(mask)

    def requestImage(self, image_id, size, requested_size):
        image = self._live if image_id.startswith("live") else self._mask
        if size is not None:
            size.setWidth(image.width())
            size.setHeight(image.height())
        return image
