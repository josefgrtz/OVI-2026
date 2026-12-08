import sys
from pathlib import Path

from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QQmlApplicationEngine

from backend import MeasurementController
from qml_controller import FrameImageProvider


def main() -> int:
    app = QGuiApplication(sys.argv)
    provider = FrameImageProvider()
    controller = MeasurementController(provider)

    engine = QQmlApplicationEngine()
    engine.addImageProvider("frames", provider)
    engine.rootContext().setContextProperty("measurement", controller)
    engine.load(str(Path(__file__).resolve().parent / "main.qml"))

    if not engine.rootObjects():
        return 1

    controller.select_camera("realsense")
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
