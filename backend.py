from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Protocol

import cv2
import numpy as np
from PySide6.QtCore import Property, QTimer, QObject, Signal, Slot, QUrl

import rectangle_measurement as measurement
import pattern_quality


IDEAL_WIDTH_MM = 175.0
IDEAL_HEIGHT_MM = 206.0
DIMENSION_TOLERANCE_MM = 5.0
PYLON_MIN_WIDTH_PX = 1800.0
PYLON_MAX_WIDTH_PX = 1880.0
PYLON_MIN_HEIGHT_PX = 1550.0
PYLON_MAX_HEIGHT_PX = 1590.0


def dimension_warning(width_mm: Optional[float], height_mm: Optional[float]) -> str:
    if width_mm is None or height_mm is None:
        return ""

    deviations = []
    for label, measured, ideal in (
        ("Breite", width_mm, IDEAL_WIDTH_MM),
        ("Hoehe", height_mm, IDEAL_HEIGHT_MM),
    ):
        deviation = measured - ideal
        if abs(deviation) > DIMENSION_TOLERANCE_MM:
            deviations.append(f"{label} {deviation:+.1f} mm")

    return "; ".join(deviations)


def pylon_dimension_warning(width_px: float, height_px: float) -> str:
    deviations = []
    if width_px < PYLON_MIN_WIDTH_PX or width_px > PYLON_MAX_WIDTH_PX:
        deviations.append(
            f"Breite {width_px:.1f} px "
            f"(Soll: {PYLON_MIN_WIDTH_PX:.0f}-{PYLON_MAX_WIDTH_PX:.0f} px)"
        )
    if height_px < PYLON_MIN_HEIGHT_PX or height_px > PYLON_MAX_HEIGHT_PX:
        deviations.append(
            f"Hoehe {height_px:.1f} px "
            f"(Soll: {PYLON_MIN_HEIGHT_PX:.0f}-{PYLON_MAX_HEIGHT_PX:.0f} px)"
        )
    return "; ".join(deviations)


def part_classification(quality_warning: str) -> str:
    return "Schlechtteil" if quality_warning else "Gutteil"


def example_size_warning(width_px: float, height_px: float) -> str:
    deviations = []
    if width_px > 1929.0:
        deviations.append(f"Breite {width_px:.0f} px")
    if height_px > 1645.0:
        deviations.append(f"Hoehe {height_px:.0f} px")
    return "; ".join(deviations)


@dataclass
class FrameResult:
    frame: np.ndarray
    mask: np.ndarray
    measurements: list[measurement.QuadMeasurement] = field(default_factory=list)
    error: Optional[str] = None
    pattern_outlines: list[np.ndarray] = field(default_factory=list)
    depth_frame: Optional[object] = None
    intrinsics: Optional[object] = None
    is_example: bool = False


class MeasurementBackend:
    def __init__(
        self,
        camera_kind: str = "realsense",
        min_area_ratio: float = 0.01,
        closing_size: int = 7,
        background_threshold: int = 25,
        pattern_inspector: Optional[pattern_quality.PatternQualityInspector] = None,
    ) -> None:
        self.camera_kind = camera_kind
        self.min_area_ratio = min_area_ratio
        self.closing_size = closing_size
        self.background_threshold = background_threshold
        self.pattern_inspector = pattern_inspector
        self.camera = None
        self.align = None
        self.profile = None
        self.rs = None

    def open(self) -> None:
        if self.pattern_inspector is None:
            self.pattern_inspector = pattern_quality.PatternQualityInspector.from_pdf()
        self.camera, self.align, self.profile, self.rs = measurement.open_camera(
            self.camera_kind
        )

    def close(self) -> None:
        if self.camera is None:
            return
        if self.camera_kind == "realsense":
            self.camera.stop()
        else:
            self.camera.release()
        self.camera = None
        self.align = None

    def read_camera_frame(self) -> FrameResult:
        if self.camera is None:
            return FrameResult(
                frame=np.zeros((480, 640, 3), dtype=np.uint8),
                mask=np.zeros((480, 640), dtype=np.uint8),
                error="Kamera ist nicht gestartet.",
            )

        depth_frame = None
        intrinsics = None

        if self.camera_kind == "realsense":
            frames = self.camera.wait_for_frames()
            frames = self.align.process(frames)
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not color_frame:
                return FrameResult(
                    frame=np.zeros((480, 640, 3), dtype=np.uint8),
                    mask=np.zeros((480, 640), dtype=np.uint8),
                    error="Kein gueltiges Farbbild empfangen.",
                )
            frame = np.asanyarray(color_frame.get_data())
            if depth_frame:
                depth_profile = depth_frame.profile
                intrinsics = depth_profile.as_video_stream_profile().get_intrinsics()
        else:
            ok, frame = self.camera.read()
            if not ok:
                return FrameResult(
                    frame=np.zeros((480, 640, 3), dtype=np.uint8),
                    mask=np.zeros((480, 640), dtype=np.uint8),
                    error=(
                        "Pylon-Kamera konnte kein Bild liefern."
                        if self.camera_kind == "pylon"
                        else "Webcam konnte kein Bild liefern."
                    ),
                )

        return FrameResult(
            frame=frame,
            mask=np.zeros(frame.shape[:2], dtype=np.uint8),
            depth_frame=depth_frame,
            intrinsics=intrinsics,
        )

    def process_frame(self, frame_result: FrameResult) -> FrameResult:
        frame = frame_result.frame
        mask = measurement.segment_fabric(
            frame,
            self.background_threshold,
            self.closing_size,
        )
        results = measurement.find_fabric_objects(
            frame,
            self.min_area_ratio,
            self.closing_size,
            self.background_threshold,
        )
        if self.pattern_inspector is None:
            return FrameResult(
                frame=frame,
                mask=mask,
                error="Mustervorlage wurde nicht geladen.",
            )
        pattern_outlines = []
        for result in results:
            inspection = self.pattern_inspector.inspect_with_location(
                frame,
                result.mask,
            )
            warnings = [result.shape_warning, inspection.warning]
            if self.camera_kind == "pylon":
                size_warning = pylon_dimension_warning(
                    result.width_px,
                    result.height_px,
                )
                if size_warning:
                    warnings.append(size_warning)
            elif frame_result.is_example:
                size_warning = example_size_warning(
                    result.width_px,
                    result.height_px,
                )
                if size_warning:
                    warnings.append(size_warning)
            result.quality_warning = "; ".join(
                warning for warning in warnings if warning
            )
            result.pattern_agreement = inspection.agreement
            result.defect_polygons = inspection.defect_polygons
            if inspection.reference_outline is not None:
                pattern_outlines.append(inspection.reference_outline)
        if self.camera_kind == "realsense" and frame_result.depth_frame is not None:
            for result in results:
                measured = measurement.realsense_measurement(
                    result.quad,
                    frame_result.depth_frame,
                    frame_result.intrinsics,
                )
                if measured is not None:
                    result.width_mm, result.height_mm, distance_m = measured
                    result.distance_mm = distance_m * 1000.0

        rendered = measurement.draw_measurements(frame, results)

        return FrameResult(
            frame=rendered,
            mask=mask,
            measurements=results,
            pattern_outlines=pattern_outlines,
        )

    def read_frame(self) -> FrameResult:
        frame_result = self.read_camera_frame()
        if frame_result.error:
            return frame_result
        return self.process_frame(frame_result)


def median_frames(frames: list[np.ndarray]) -> np.ndarray:
    if not frames:
        raise ValueError("Mindestens ein Bild ist fuer den Median erforderlich.")
    shape = frames[0].shape
    if any(frame.shape != shape for frame in frames):
        raise ValueError("Alle Bilder fuer den Median muessen dieselben Abmessungen haben.")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


class FrameProvider(Protocol):
    def set_live(self, frame: np.ndarray) -> None: ...

    def set_mask(self, mask: np.ndarray) -> None: ...

    def set_reference(self, reference: np.ndarray) -> None: ...

    def set_pattern_outlines(self, outlines: list[np.ndarray]) -> None: ...


class QualityWarningFilter:
    def __init__(self, window_size: int = 5, confirmation_count: int = 3) -> None:
        self._window_size = window_size
        self._confirmation_count = confirmation_count
        self._history: list[deque[frozenset[str]]] = []
        self._confirmed: list[str] = []

    def reset(self) -> None:
        self._history.clear()
        self._confirmed.clear()

    def update(self, warnings: list[str]) -> list[str]:
        if len(warnings) != len(self._history):
            self.reset()
            self._history = [
                deque(maxlen=self._window_size)
                for _ in warnings
            ]
            self._confirmed = ["" for _ in warnings]

        for index, warning in enumerate(warnings):
            categories = set()
            if "Muster fehlt teilweise" in warning:
                categories.add("missing")
            if "Heller Strich im Muster erkannt" in warning:
                categories.add("streak")
            if "Musterabweichung" in warning:
                categories.add("mismatch")
            if warning and not categories:
                categories.add("uncertain")
            self._history[index].append(frozenset(categories))

            counts = Counter(
                category
                for observed in self._history[index]
                for category in observed
            )
            confirmed = []
            if counts["missing"] >= self._confirmation_count:
                confirmed.append("Muster fehlt teilweise")
            if counts["streak"] >= self._confirmation_count:
                confirmed.append("Heller Strich im Muster erkannt")
            if counts["mismatch"] >= self._confirmation_count:
                confirmed.append("Musterabweichung erkannt")
            if (
                not confirmed
                and counts["uncertain"] >= self._confirmation_count
            ):
                confirmed.append("Musterabgleich instabil - Ergebnis unsicher")

            clean_frames = sum(not observed for observed in self._history[index])
            if confirmed:
                self._confirmed[index] = "; ".join(confirmed)
            elif clean_frames >= self._confirmation_count:
                self._confirmed[index] = ""

        return self._confirmed.copy()


class MeasurementController(QObject):
    statusChanged = Signal(str)
    frameChanged = Signal()
    measurementsChanged = Signal()
    idealDimensionsChanged = Signal()

    def __init__(self, provider: FrameProvider) -> None:
        super().__init__()
        self._provider = provider
        self._backend = MeasurementBackend()
        self._timer = QTimer(self)
        self._timer.setInterval(30)
        self._timer.timeout.connect(self.update_live_frame)
        self._status = "Kamera wird gestartet"
        self._measurements = []
        self._sequence = 0
        self._quality_warning_filter = QualityWarningFilter()
        self._median_frame_count = 5
        self._overlay_measurements: list[measurement.QuadMeasurement] = []
        try:
            inspector = pattern_quality.PatternQualityInspector.from_pdf()
            self._backend.pattern_inspector = inspector
            self._provider.set_reference(inspector.reference)
        except Exception as error:
            if self._backend.pattern_inspector is not None:
                self._provider.set_reference(
                    self._backend.pattern_inspector.reference
                )
            self.set_status(str(error))
        example_folder = Path(__file__).resolve().parent / "Tücher"
        self._example_paths = sorted(example_folder.glob("*.bmp"))

    @Property(str, notify=statusChanged)
    def status(self) -> str:
        return self._status

    @Property("QVariantList", notify=measurementsChanged)
    def measurements(self) -> list:
        return self._measurements

    @Property("QVariantList", constant=True)
    def exampleImages(self) -> list:
        return [path.stem for path in self._example_paths]

    @Property(str, notify=idealDimensionsChanged)
    def idealDimensions(self) -> str:
        if self._backend.camera_kind == "pylon":
            return (
                f"Soll: {PYLON_MIN_WIDTH_PX:.0f}-{PYLON_MAX_WIDTH_PX:.0f} x "
                f"{PYLON_MIN_HEIGHT_PX:.0f}-{PYLON_MAX_HEIGHT_PX:.0f} px"
            )
        return (
            f"Soll: {IDEAL_WIDTH_MM:.0f} x {IDEAL_HEIGHT_MM:.0f} mm "
            f"(Toleranz +/-{DIMENSION_TOLERANCE_MM:.0f} mm)"
        )

    @Property(str, notify=frameChanged)
    def liveUrl(self) -> str:
        return f"image://frames/live/{self._sequence}"

    @Property(str, notify=frameChanged)
    def maskUrl(self) -> str:
        return f"image://frames/mask/{self._sequence}"

    @Property(str, notify=frameChanged)
    def patternUrl(self) -> str:
        return f"image://frames/pattern/{self._sequence}"

    def set_status(self, value: str) -> None:
        if value != self._status:
            self._status = value
            self.statusChanged.emit(value)

    def set_measurements(self, values: list) -> None:
        self._measurements = values
        self.measurementsChanged.emit()

    @Slot(str, result=bool)
    def select_camera(self, camera_kind: str) -> bool:
        self._timer.stop()
        self._quality_warning_filter.reset()
        self._overlay_measurements = []
        pattern_inspector = self._backend.pattern_inspector
        self._backend.close()
        self._backend = MeasurementBackend(
            camera_kind=camera_kind,
            min_area_ratio=self._backend.min_area_ratio,
            closing_size=self._backend.closing_size,
            background_threshold=self._backend.background_threshold,
            pattern_inspector=pattern_inspector,
        )
        self.idealDimensionsChanged.emit()
        try:
            self._backend.open()
        except Exception as error:
            if self._backend.pattern_inspector is not None:
                self._provider.set_reference(
                    self._backend.pattern_inspector.reference
                )
            self.set_status(str(error))
            self.set_measurements([])
            return False

        if self._backend.pattern_inspector is not None:
            self._provider.set_reference(self._backend.pattern_inspector.reference)
        self._timer.start()
        self.set_status("Livebild aktiv")
        return True

    @Slot(int)
    def set_background_threshold(self, threshold: int) -> None:
        self._backend.background_threshold = threshold

    @Slot(float)
    def set_min_area_ratio(self, min_area_ratio: float) -> None:
        self._backend.min_area_ratio = min_area_ratio

    @Slot(int)
    def set_closing_size(self, closing_size: int) -> None:
        self._backend.closing_size = closing_size

    @Slot()
    def shutdown(self) -> None:
        self._timer.stop()
        self._backend.close()

    @Slot()
    def update_live_frame(self) -> None:
        try:
            frame_result = self._backend.read_camera_frame()
        except Exception as error:
            self._timer.stop()
            self._backend.close()
            self.set_status(str(error))
            self.set_measurements([])
            return

        live_frame = (
            measurement.draw_measurements(
                frame_result.frame,
                self._overlay_measurements,
            )
            if self._overlay_measurements
            else frame_result.frame
        )
        self._provider.set_live(live_frame)
        self._sequence += 1
        self.frameChanged.emit()

        if frame_result.error:
            self.set_status(frame_result.error)
            return

    def _show_detection_result(self, frame_result: FrameResult) -> None:
        self._provider.set_live(frame_result.frame)
        self._provider.set_mask(frame_result.mask)
        self._provider.set_pattern_outlines(frame_result.pattern_outlines)
        self._sequence += 1
        self.frameChanged.emit()

        if frame_result.error:
            self._quality_warning_filter.reset()
            self.set_status(frame_result.error)
            self.set_measurements([])
            return

        self._overlay_measurements = frame_result.measurements

        displayed_measurements = []
        for index, result in enumerate(frame_result.measurements, start=1):
            if result.width_mm is not None and result.height_mm is not None:
                width = f"{result.width_mm:.1f} mm"
                height = f"{result.height_mm:.1f} mm"
            else:
                width = f"{result.width_px:.1f} px"
                height = f"{result.height_px:.1f} px"

            distance = (
                f"{result.distance_mm:.1f} mm"
                if result.distance_mm is not None
                else ""
            )
            warning_parts = [
                dimension_warning(result.width_mm, result.height_mm),
                result.quality_warning,
            ]
            warning = "; ".join(part for part in warning_parts if part)
            displayed_measurements.append(
                {
                    "name": f"Tuch {index}",
                    "width": width,
                    "height": height,
                    "distance": distance,
                    "warning": warning,
                    "classification": part_classification(
                        result.quality_warning
                    ),
                    "agreement": (
                        f"{result.pattern_agreement:.1f} %"
                        if result.pattern_agreement is not None
                        else ""
                    ),
                }
            )

        self.set_measurements(displayed_measurements)
        if displayed_measurements:
            count = len(displayed_measurements)
            noun = "Tuch" if count == 1 else "Tuecher"
            classifications = [
                f"{item['name']}: {item['classification']}"
                for item in displayed_measurements
            ]
            warnings = [
                f"{item['name']}: {item['warning']}"
                for item in displayed_measurements
                if item["warning"]
            ]
            if warnings:
                self.set_status(
                    f"{count} {noun} erkannt - "
                    f"{' | '.join(classifications)} - "
                    f"WARNUNG: {' | '.join(warnings)}"
                )
            else:
                self.set_status(
                    f"{count} {noun} erkannt - "
                    f"{' | '.join(classifications)}"
                )
        else:
            self.set_status("Keine Rechtecke erkannt")

    @Slot(str)
    def detect_file(self, file_url: str) -> None:
        path = Path(QUrl.fromUserInput(file_url).toLocalFile())
        if not path.is_file():
            self.set_status(f"Bilddatei nicht gefunden: {path}")
            self.set_measurements([])
            return

        self._timer.stop()
        self._overlay_measurements = []
        try:
            frame = cv2.imdecode(
                np.fromfile(str(path), dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            if frame is None:
                raise ValueError(f"Bilddatei konnte nicht geladen werden: {path}")
            self.set_status("Bildmodus: Ein Frame wird untersucht")
            frame_result = self._backend.process_frame(
                FrameResult(
                    frame=frame,
                    mask=np.zeros(frame.shape[:2], dtype=np.uint8),
                    is_example=True,
                )
            )
        except Exception as error:
            self.set_status(str(error))
            self.set_measurements([])
            return

        self._show_detection_result(frame_result)

    @Slot(int)
    def detect_example(self, index: int) -> None:
        if 0 <= index < len(self._example_paths):
            self.detect_file(str(self._example_paths[index]))
        else:
            self.set_status("Kein Beispielbild ausgewaehlt")
            self.set_measurements([])

    @Slot()
    def detect(self) -> None:
        captured_frames = []
        last_result = None
        self._overlay_measurements = []
        try:
            self.set_status(
                f"Erkennung aus {self._median_frame_count} Frames wird gestartet"
            )
            for _ in range(self._median_frame_count):
                frame_result = self._backend.read_camera_frame()
                if frame_result.error:
                    self.set_status(frame_result.error)
                    self.set_measurements([])
                    return
                captured_frames.append(frame_result.frame)
                last_result = frame_result

            median_result = FrameResult(
                frame=median_frames(captured_frames),
                mask=np.zeros(captured_frames[0].shape[:2], dtype=np.uint8),
                depth_frame=last_result.depth_frame,
                intrinsics=last_result.intrinsics,
            )
            frame_result = self._backend.process_frame(median_result)
        except Exception as error:
            self._timer.stop()
            self._backend.close()
            self.set_status(str(error))
            self.set_measurements([])
            return

        self._show_detection_result(frame_result)
