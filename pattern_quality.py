from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QSize
from PySide6.QtGui import QGuiApplication
from PySide6.QtPdf import QPdfDocument


DEFAULT_PATTERN_PATH = Path(__file__).resolve().parent / "assets" / "pattern_reference.pdf"
MISSING_PRINT_EXPECTED_SATURATION_MIN = 65
MISSING_PRINT_ACTUAL_SATURATION_MAX = 30
MISSING_PRINT_LUMINANCE_DELTA_MIN = 25
MISSING_PRINT_AREA_RATIO = 0.02
PATTERN_AGREEMENT_THRESHOLD = 85.0
PATTERN_COLOR_TOLERANCE = 12.0


@dataclass
class PatternInspection:
    warning: str
    reference_outline: Optional[np.ndarray] = None
    agreement: Optional[float] = None


def compare_aligned_pattern(
    frame: np.ndarray,
    cloth_mask: np.ndarray,
    expected: np.ndarray,
) -> str:
    return _analyze_aligned_pattern(frame, cloth_mask, expected)[0]


def pattern_agreement_score(
    frame: np.ndarray,
    cloth_mask: np.ndarray,
    expected: np.ndarray,
) -> Optional[float]:
    if frame.shape != expected.shape or cloth_mask.shape != frame.shape[:2]:
        raise ValueError("Bild, Referenz und Tuchmaske muessen dieselben Abmessungen haben.")
    cloth = cloth_mask > 0
    if not np.any(cloth):
        return None
    actual_lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    expected_lab = cv2.cvtColor(expected, cv2.COLOR_BGR2LAB)
    return _agreement_from_lab(actual_lab, expected_lab, cloth)


def _agreement_from_lab(
    actual_lab: np.ndarray,
    expected_lab: np.ndarray,
    cloth: np.ndarray,
) -> float:
    color_distance = np.linalg.norm(
        actual_lab.astype(np.float32) - expected_lab.astype(np.float32),
        axis=2,
    )
    pixel_error = np.clip(
        (color_distance - PATTERN_COLOR_TOLERANCE) / (100.0 - PATTERN_COLOR_TOLERANCE),
        0.0,
        1.0,
    )
    return 100.0 * (1.0 - float(np.mean(pixel_error[cloth])))


def _analyze_aligned_pattern(
    frame: np.ndarray,
    cloth_mask: np.ndarray,
    expected: np.ndarray,
) -> tuple[str, Optional[float]]:
    if frame.shape != expected.shape or cloth_mask.shape != frame.shape[:2]:
        raise ValueError("Bild, Referenz und Tuchmaske muessen dieselben Abmessungen haben.")

    cloth = cloth_mask > 0
    cloth_area = int(np.count_nonzero(cloth))
    if cloth_area == 0:
        return "Tuchkontur nicht sicher erkannt", None

    actual_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    expected_hsv = cv2.cvtColor(expected, cv2.COLOR_BGR2HSV)
    actual_lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    expected_lab = cv2.cvtColor(expected, cv2.COLOR_BGR2LAB)
    agreement = _agreement_from_lab(actual_lab, expected_lab, cloth)

    desaturated = (
        cloth
        & (
            expected_hsv[:, :, 1]
            >= MISSING_PRINT_EXPECTED_SATURATION_MIN
        )
        & (
            actual_hsv[:, :, 1]
            <= MISSING_PRINT_ACTUAL_SATURATION_MAX
        )
        & (
            np.abs(
                actual_lab[:, :, 0].astype(np.int16)
                - expected_lab[:, :, 0]
            )
            >= MISSING_PRINT_LUMINANCE_DELTA_MIN
        )
    )
    brighter = (
        cloth
        & (actual_lab[:, :, 0].astype(np.int16) - expected_lab[:, :, 0] >= 35)
        & (actual_hsv[:, :, 1] <= expected_hsv[:, :, 1] + 20)
    )

    warnings = []
    components, labels, stats, _ = cv2.connectedComponentsWithStats(
        brighter.astype(np.uint8),
        connectivity=8,
    )
    streak_region = np.zeros_like(brighter, dtype=np.uint8)
    minimum_streak_area = max(15, int(cloth_area * 0.0002))
    cloth_y, cloth_x = np.where(cloth)
    cloth_span = max(
        int(cloth_x.max() - cloth_x.min() + 1),
        int(cloth_y.max() - cloth_y.min() + 1),
    )
    minimum_streak_length = max(24, int(cloth_span * 0.15))
    maximum_streak_width = max(6.0, cloth_span * 0.015)
    for component in range(1, components):
        if stats[component, cv2.CC_STAT_AREA] < minimum_streak_area:
            continue
        component_mask = np.uint8(labels == component) * 255
        contours, _ = cv2.findContours(
            component_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        if not contours:
            continue
        rect_width, rect_height = cv2.minAreaRect(contours[0])[1]
        long_side = max(rect_width, rect_height)
        short_side = min(rect_width, rect_height)
        if (
            long_side >= minimum_streak_length
            and short_side <= maximum_streak_width
            and long_side >= max(4.0, short_side * 4.0)
        ):
            streak_region[labels == component] = 1

    has_streak = bool(np.any(streak_region))
    if has_streak:
        exclusion = cv2.dilate(
            streak_region,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )
        desaturated[exclusion > 0] = False
    if np.count_nonzero(desaturated) / cloth_area >= MISSING_PRINT_AREA_RATIO:
        warnings.append("Muster fehlt teilweise")
    if has_streak:
        warnings.append("Heller Strich im Muster erkannt")
    if agreement < PATTERN_AGREEMENT_THRESHOLD:
        warnings.append(f"Musterabweichung ({agreement:.1f} %)")

    return "; ".join(warnings), agreement


def _best_template_offset(
    frame: np.ndarray,
    expected: np.ndarray,
    valid_mask: np.ndarray,
    search_radius: int = 8,
) -> tuple[int, int]:
    if frame.shape != expected.shape or valid_mask.shape != frame.shape[:2]:
        raise ValueError("Bild, Referenz und Tuchmaske muessen dieselben Abmessungen haben.")

    mask = np.uint8(valid_mask > 0) * 255
    if cv2.countNonZero(mask) == 0:
        return 0, 0

    x, y, width, height = cv2.boundingRect(mask)
    x0 = max(0, x - search_radius)
    y0 = max(0, y - search_radius)
    x1 = min(frame.shape[1], x + width + search_radius)
    y1 = min(frame.shape[0], y + height + search_radius)

    template = cv2.cvtColor(expected[y:y + height, x:x + width], cv2.COLOR_BGR2GRAY)
    search = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    template_mask = mask[y:y + height, x:x + width]
    scores = cv2.matchTemplate(
        search,
        template,
        cv2.TM_SQDIFF_NORMED,
        mask=template_mask,
    )
    scores = np.nan_to_num(scores, nan=1.0, posinf=1.0, neginf=1.0)
    _, _, best_location, _ = cv2.minMaxLoc(scores)
    return x0 + best_location[0] - x, y0 + best_location[1] - y


def map_mask_outline_to_reference(
    cloth_mask: np.ndarray,
    frame_to_reference: np.ndarray,
    reference_shape: tuple[int, ...],
) -> Optional[np.ndarray]:
    contours, _ = cv2.findContours(
        np.uint8(cloth_mask > 0),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea).astype(np.float32)
    mapped = cv2.perspectiveTransform(contour, frame_to_reference)
    if not np.all(np.isfinite(mapped)):
        return None

    height, width = reference_shape[:2]
    mapped[:, 0, 0] = np.clip(mapped[:, 0, 0], 0, width - 1)
    mapped[:, 0, 1] = np.clip(mapped[:, 0, 1], 0, height - 1)
    perimeter = cv2.arcLength(mapped, True)
    outline = cv2.approxPolyDP(mapped, max(1.0, perimeter * 0.002), True)
    if len(outline) < 3 or cv2.contourArea(outline) <= 1.0:
        return None
    return outline


def _find_homography(
    frame_points: np.ndarray,
    reference_points: np.ndarray,
    min_inliers: int,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    for method in (cv2.RANSAC, cv2.USAC_MAGSAC):
        for _ in range(10):
            homography, inlier_mask = cv2.findHomography(
                frame_points,
                reference_points,
                method,
                4.0,
                confidence=0.995,
                maxIters=3000,
            )
            if homography is None or inlier_mask is None:
                continue
            if np.count_nonzero(inlier_mask.ravel()) < min_inliers:
                continue
            if not np.all(np.isfinite(homography)):
                continue
            if np.linalg.cond(homography) >= 1e12:
                continue
            return homography, inlier_mask
    return None, None


class PatternQualityInspector:
    def __init__(self, reference: np.ndarray) -> None:
        if reference.ndim != 3 or reference.shape[2] != 3:
            raise ValueError("Die Mustervorlage muss ein BGR-Farbbild sein.")
        if reference.size == 0:
            raise ValueError("Die Mustervorlage ist leer.")

        self.reference = reference.copy()
        self._sift = cv2.SIFT_create(nfeatures=2500)
        reference_gray = cv2.cvtColor(self.reference, cv2.COLOR_BGR2GRAY)
        self._reference_points, self._reference_descriptors = self._sift.detectAndCompute(
            reference_gray,
            None,
        )
        if self._reference_descriptors is None or len(self._reference_points) < 8:
            raise ValueError("In der Mustervorlage wurden zu wenige Merkmale gefunden.")

    @classmethod
    def from_pdf(
        cls,
        path: Path = DEFAULT_PATTERN_PATH,
        max_width: int = 2048,
    ) -> "PatternQualityInspector":
        if QGuiApplication.instance() is None:
            raise RuntimeError("Zum Laden der PDF-Mustervorlage muss die GUI gestartet sein.")
        if not path.is_file():
            raise FileNotFoundError(f"Mustervorlage nicht gefunden: {path}")

        document = QPdfDocument(None)
        error = document.load(str(path))
        if error != QPdfDocument.Error.None_ or document.pageCount() != 1:
            raise RuntimeError(f"Mustervorlage konnte nicht geladen werden: {path}")

        page_size = document.pagePointSize(0)
        width = max(1, int(max_width))
        height = max(1, round(width * page_size.height() / page_size.width()))
        image = document.render(0, QSize(width, height))
        if image.isNull():
            raise RuntimeError(f"Mustervorlage konnte nicht gerendert werden: {path}")

        rgb = image.convertToFormat(image.Format.Format_RGB888)
        pixels = np.frombuffer(
            rgb.bits(),
            dtype=np.uint8,
            count=rgb.sizeInBytes(),
        ).reshape((rgb.height(), rgb.bytesPerLine()))
        rgb_pixels = pixels[:, : rgb.width() * 3].reshape((rgb.height(), rgb.width(), 3))
        reference = cv2.cvtColor(rgb_pixels, cv2.COLOR_RGB2BGR)
        return cls(reference)

    def inspect(self, frame: np.ndarray, cloth_mask: np.ndarray) -> str:
        return self.inspect_with_location(frame, cloth_mask).warning

    def inspect_with_location(
        self,
        frame: np.ndarray,
        cloth_mask: np.ndarray,
    ) -> PatternInspection:
        if cloth_mask.shape != frame.shape[:2]:
            raise ValueError(
                "Die Tuchmaske muss dieselben Abmessungen wie das Kamerabild haben."
            )
        mask = np.uint8(cloth_mask > 0) * 255
        if cv2.countNonZero(mask) < 1000:
            return PatternInspection("Tuchkontur nicht sicher erkannt")

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame_points, frame_descriptors = self._sift.detectAndCompute(gray, mask)
        if frame_descriptors is None or len(frame_points) < 8:
            return PatternInspection(
                "Musterabgleich nicht moeglich - Muster fehlt moeglicherweise"
            )

        matcher = cv2.BFMatcher(cv2.NORM_L2)
        candidates = matcher.knnMatch(
            frame_descriptors,
            self._reference_descriptors,
            k=2,
        )
        cloth_area = cv2.countNonZero(mask)
        height, width = frame.shape[:2]
        for ratio_threshold, min_inliers in ((0.75, 8), (0.90, 7)):
            matches = [
                pair[0]
                for pair in candidates
                if len(pair) == 2
                and pair[0].distance < ratio_threshold * pair[1].distance
            ]
            if len(matches) < min_inliers:
                continue

            frame_xy = np.float32(
                [frame_points[match.queryIdx].pt for match in matches]
            )
            reference_xy = np.float32(
                [self._reference_points[match.trainIdx].pt for match in matches]
            )
            homography, inlier_mask = _find_homography(
                frame_xy,
                reference_xy,
                min_inliers,
            )
            if homography is None or inlier_mask is None:
                continue

            inliers = inlier_mask.ravel().astype(bool)
            if np.count_nonzero(inliers) < min_inliers:
                continue

            outline_homography = homography.copy()
            inlier_hull = cv2.convexHull(frame_xy[inliers])
            if cv2.contourArea(inlier_hull) < cloth_area * 0.05:
                continue

            try:
                source_to_frame = np.linalg.inv(homography)
            except np.linalg.LinAlgError:
                continue
            expected = cv2.warpPerspective(
                self.reference,
                source_to_frame,
                (width, height),
                flags=cv2.INTER_LINEAR,
            )
            reference_coverage = cv2.warpPerspective(
                np.full(self.reference.shape[:2], 255, dtype=np.uint8),
                source_to_frame,
                (width, height),
                flags=cv2.INTER_NEAREST,
            )
            valid_mask = cv2.bitwise_and(mask, reference_coverage)
            if cv2.countNonZero(valid_mask) < cloth_area * 0.90:
                continue

            normalized_reference = self._normalize_lighting(
                frame,
                expected,
                frame_xy[inliers],
                reference_xy[inliers],
            )
            offset_x, offset_y = _best_template_offset(
                frame,
                normalized_reference,
                valid_mask,
            )
            if offset_x or offset_y:
                translation = np.float32(
                    [[1, 0, offset_x], [0, 1, offset_y]]
                )
                normalized_reference = cv2.warpAffine(
                    normalized_reference,
                    translation,
                    (width, height),
                    flags=cv2.INTER_LINEAR,
                )
                valid_mask = cv2.warpAffine(
                    valid_mask,
                    translation,
                    (width, height),
                    flags=cv2.INTER_NEAREST,
                )
                homography = homography @ np.array(
                    [
                        [1, 0, -offset_x],
                        [0, 1, -offset_y],
                        [0, 0, 1],
                    ],
                    dtype=np.float64,
                )
            warning, agreement = _analyze_aligned_pattern(
                frame,
                valid_mask,
                normalized_reference,
            )
            return PatternInspection(
                warning=warning,
                reference_outline=map_mask_outline_to_reference(
                    mask,
                    outline_homography,
                    self.reference.shape,
                ),
                agreement=agreement,
            )

        return PatternInspection(
            "Musterabgleich instabil - keine sichere Referenzzuordnung"
        )

    def _normalize_lighting(
        self,
        frame: np.ndarray,
        expected: np.ndarray,
        frame_points: np.ndarray,
        reference_points: np.ndarray,
    ) -> np.ndarray:
        frame_xy = np.clip(
            np.rint(frame_points).astype(int),
            [0, 0],
            [frame.shape[1] - 1, frame.shape[0] - 1],
        )
        reference_xy = np.clip(
            np.rint(reference_points).astype(int),
            [0, 0],
            [self.reference.shape[1] - 1, self.reference.shape[0] - 1],
        )
        actual_samples = frame[frame_xy[:, 1], frame_xy[:, 0]].astype(np.float32)
        expected_samples = self.reference[
            reference_xy[:, 1],
            reference_xy[:, 0],
        ].astype(np.float32)

        normalized = expected.astype(np.float32)
        for channel in range(3):
            source = expected_samples[:, channel]
            actual = actual_samples[:, channel]
            slope = 1.0
            if len(source) >= 2 and np.std(source) >= 5:
                slope = float(np.polyfit(source, actual, 1)[0])
            if not 0.5 <= slope <= 2.0:
                slope = 1.0
            offset = float(np.median(actual - slope * source))
            normalized[:, :, channel] = (
                normalized[:, :, channel] * slope + offset
            )
        return np.clip(normalized, 0, 255).astype(np.uint8)
