import argparse
import sys
from dataclasses import dataclass, field
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class QuadMeasurement:
    quad: np.ndarray
    mask: np.ndarray
    contour: np.ndarray
    width_px: float
    height_px: float
    width_mm: Optional[float] = None
    height_mm: Optional[float] = None
    distance_mm: Optional[float] = None
    depth_available: bool = False
    quality_warning: str = ""
    pattern_agreement: Optional[float] = None
    shape_warning: str = ""
    defect_polygons: list[np.ndarray] = field(default_factory=list)


def order_quad(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    points = points[np.argsort(angles)]

    sums = points[:, 0] + points[:, 1]
    diffs = points[:, 1] - points[:, 0]
    return np.array(
        [
            points[np.argmin(sums)],
            points[np.argmax(diffs)],
            points[np.argmax(sums)],
            points[np.argmin(diffs)],
        ],
        dtype=np.float32,
    )


def fit_line_to_points(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if len(points) < 2:
        raise RuntimeError("Zu wenige Punkte fuer eine Gerade")
    line = cv2.fitLine(points.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01)
    vx, vy = float(line[0, 0]), float(line[1, 0])
    origin = np.array([float(line[2, 0]), float(line[3, 0])], dtype=np.float32)
    direction = np.array([vx, vy], dtype=np.float32)
    return origin, direction


def intersect_lines(
    origin1: np.ndarray, direction1: np.ndarray,
    origin2: np.ndarray, direction2: np.ndarray
) -> np.ndarray:
    cross = direction1[0] * direction2[1] - direction1[1] * direction2[0]
    if abs(cross) < 1e-6:
        return (origin1 + origin2) * 0.5

    delta = origin2 - origin1
    t = (delta[0] * direction2[1] - delta[1] * direction2[0]) / cross
    return origin1 + t * direction1


def fit_smoothed_quad(contour: np.ndarray) -> np.ndarray:
    hull = cv2.convexHull(contour.reshape(-1, 2))
    rect = cv2.minAreaRect(hull)
    initial = order_quad(cv2.boxPoints(rect))

    edges = []
    for i in range(4):
        point1 = initial[i]
        point2 = initial[(i + 1) % 4]
        direction = point2 - point1
        length = np.linalg.norm(direction)
        if length < 1e-6:
            continue
        normal = np.array([-direction[1], direction[0]], dtype=np.float32)
        normal /= np.linalg.norm(normal)
        edges.append((point1, point2, normal))

    points = hull.reshape(-1, 2).astype(np.float32)
    groups = [[] for _ in range(4)]

    for point in points:
        distances = []
        for p1, p2, normal in edges:
            distances.append(abs(np.dot(point - p1, normal)))
        groups[int(np.argmin(distances))].append(point)

    lines = []
    for i in range(4):
        if len(groups[i]) >= 2:
            origin, direction = fit_line_to_points(np.array(groups[i], dtype=np.float32))
        else:
            p1, p2, _ = edges[i]
            origin = p1
            direction = p2 - p1
            direction /= np.linalg.norm(direction)
        lines.append((origin, direction))

    quad = np.array(
        [
            intersect_lines(lines[3][0], lines[3][1], lines[0][0], lines[0][1]),
            intersect_lines(lines[0][0], lines[0][1], lines[1][0], lines[1][1]),
            intersect_lines(lines[1][0], lines[1][1], lines[2][0], lines[2][1]),
            intersect_lines(lines[2][0], lines[2][1], lines[3][0], lines[3][1]),
        ],
        dtype=np.float32,
    )
    return order_quad(quad)


def segment_colored_object(
    frame: np.ndarray,
    saturation_threshold: int,
    closing_size: int = 7,
) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    saturation = cv2.GaussianBlur(hsv[:, :, 1], (5, 5), 0)
    _, mask = cv2.threshold(
        saturation,
        saturation_threshold,
        255,
        cv2.THRESH_BINARY,
    )

    close_size = max(1, min(31, int(closing_size) | 1))
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (close_size, close_size),
    )
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled_mask = np.zeros_like(mask)
    cv2.drawContours(filled_mask, contours, -1, 255, cv2.FILLED)
    return filled_mask


def find_object_mask(
    frame: np.ndarray,
    saturation_threshold: int,
    closing_size: int = 7,
) -> np.ndarray:
    colored_mask = segment_colored_object(
        frame,
        saturation_threshold,
        closing_size,
    )
    return cv2.bitwise_not(colored_mask)


def is_rectangular_quad(quad: np.ndarray) -> bool:
    edges = np.roll(quad, -1, axis=0) - quad
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths < 1):
        return False

    normalized_edges = edges / lengths[:, np.newaxis]
    for i in range(4):
        cosine = abs(float(np.dot(normalized_edges[i], normalized_edges[(i + 1) % 4])))
        if cosine > np.sin(np.deg2rad(12.0)):
            return False

    for i in range(2):
        opposite = (i + 2) % 4
        parallel_cosine = abs(float(np.dot(normalized_edges[i], normalized_edges[opposite])))
        parallel_error = np.rad2deg(np.arccos(np.clip(parallel_cosine, 0.0, 1.0)))
        side_ratio = max(lengths[i], lengths[opposite]) / min(lengths[i], lengths[opposite])
        if parallel_error > 8.0 or side_ratio > 1.016:
            return False

    return True


def find_objects(
    frame: np.ndarray,
    saturation_threshold: int,
    min_area_ratio: float,
    closing_size: int = 7,
) -> list[QuadMeasurement]:
    mask = segment_colored_object(frame, saturation_threshold, closing_size)
    return _objects_from_mask(frame, mask, min_area_ratio)


def segment_fabric(
    frame: np.ndarray,
    background_threshold: int = 25,
    closing_size: int = 7,
) -> np.ndarray:
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    border = np.concatenate(
        (lab[0], lab[-1], lab[:, 0], lab[:, -1]),
        axis=0,
    )
    background = np.median(border, axis=0).astype(np.float32)
    difference = np.linalg.norm(lab.astype(np.float32) - background, axis=2)
    mask = np.uint8(difference >= background_threshold) * 255

    close_size = max(1, min(31, int(closing_size) | 1))
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (close_size, close_size),
    )
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled_mask = np.zeros_like(mask)
    cv2.drawContours(filled_mask, contours, -1, 255, cv2.FILLED)
    return filled_mask


def find_fabric_objects(
    frame: np.ndarray,
    min_area_ratio: float,
    closing_size: int = 7,
    background_threshold: int = 25,
) -> list[QuadMeasurement]:
    mask = segment_fabric(frame, background_threshold, closing_size)
    return _objects_from_mask(frame, mask, min_area_ratio)


def _objects_from_mask(
    frame: np.ndarray,
    mask: np.ndarray,
    min_area_ratio: float,
) -> list[QuadMeasurement]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    image_height, image_width = frame.shape[:2]
    image_area = image_height * image_width

    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < image_area * min_area_ratio:
            continue

        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        if hull_area <= 0:
            continue

        rect = cv2.minAreaRect(hull)
        rect_w, rect_h = rect[1]
        rect_area = rect_w * rect_h
        if rect_w < 1 or rect_h < 1:
            continue

        fill_ratio = area / hull_area
        rectangularity = hull_area / rect_area
        if fill_ratio < 0.60 or rectangularity < 0.65:
            continue

        perimeter = cv2.arcLength(hull, True)
        quad = fit_smoothed_quad(contour)
        shape_warning = ""
        approximation = cv2.approxPolyDP(hull, perimeter * 0.02, True)
        if len(approximation) != 4:
            shape_warning = "Kontur ist nicht rechteckig"

        candidates.append((area, contour, quad, shape_warning))

    measurements = []
    for _, contour, quad, shape_warning in candidates:
        width1 = np.linalg.norm(quad[3] - quad[0])
        width2 = np.linalg.norm(quad[2] - quad[1])
        height1 = np.linalg.norm(quad[1] - quad[0])
        height2 = np.linalg.norm(quad[2] - quad[3])
        width_px = (width1 + width2) * 0.5
        height_px = (height1 + height2) * 0.5

        smooth_mask = np.zeros_like(mask)
        cv2.fillConvexPoly(smooth_mask, quad.astype(np.int32), 255)
        measurements.append(
            QuadMeasurement(
                quad=quad,
                mask=smooth_mask,
                contour=contour,
                width_px=float(width_px),
                height_px=float(height_px),
                shape_warning=shape_warning,
            )
        )

    measurements.sort(
        key=lambda item: (
            float(np.min(item.quad[:, 1])),
            float(np.min(item.quad[:, 0])),
        )
    )
    return measurements


def realsense_measurement(
    quad: np.ndarray,
    depth_frame,
    intrinsics,
) -> Optional[Tuple[float, float, float]]:
    depth_values = []
    mask = np.zeros((depth_frame.get_height(), depth_frame.get_width()), dtype=np.uint8)
    cv2.fillConvexPoly(mask, quad.astype(np.int32), 255)

    erosion = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    inner = cv2.erode(mask, erosion)
    sample_mask = inner if cv2.countNonZero(inner) > 0 else mask
    sample_count = cv2.countNonZero(sample_mask)
    step = max(1, int(np.ceil(np.sqrt(sample_count / 5000))))
    ys, xs = np.where(sample_mask[::step, ::step] > 0)
    xs *= step
    ys *= step
    if len(xs) == 0:
        return None

    for x, y in zip(xs, ys):
        distance = depth_frame.get_distance(int(x), int(y))
        if distance > 0:
            depth_values.append(distance)
    if not depth_values:
        return None

    z = float(np.median(depth_values))
    points_3d = []
    import pyrealsense2 as rs
    for x, y in quad:
        point = rs.rs2_deproject_pixel_to_point(intrinsics, [float(x), float(y)], z)
        points_3d.append(point)
    points_3d = np.asarray(points_3d, dtype=np.float32)

    widths = (
        np.linalg.norm(points_3d[3] - points_3d[0]),
        np.linalg.norm(points_3d[2] - points_3d[1]),
    )
    heights = (
        np.linalg.norm(points_3d[1] - points_3d[0]),
        np.linalg.norm(points_3d[2] - points_3d[3]),
    )
    width_m = (widths[0] + widths[1]) * 0.5
    height_m = (heights[0] + heights[1]) * 0.5
    return width_m * 1000.0, height_m * 1000.0, z


def draw_measurements(
    frame: np.ndarray,
    measurements: list[QuadMeasurement],
) -> np.ndarray:
    output = frame.copy()
    defect_thickness = max(2, round(max(output.shape[:2]) / 600))

    for index, result in enumerate(measurements, start=1):
        quad = result.quad.astype(np.int32)
        color = (0, 0, 255) if result.quality_warning else (0, 255, 0)
        cv2.polylines(output, [quad], True, color, 2)
        for polygon in result.defect_polygons:
            if polygon is None or len(polygon) < 3:
                continue
            points = np.rint(polygon).astype(np.int32)
            cv2.polylines(
                output,
                [points],
                True,
                (0, 0, 255),
                defect_thickness,
                cv2.LINE_AA,
            )
        center = np.mean(quad, axis=0).astype(int)
        cv2.circle(output, tuple(center), 15, (0, 180, 0), -1)
        cv2.putText(
            output,
            str(index),
            (int(center[0] - 5), int(center[1] + 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return output


class PylonCapture:
    def __init__(self, camera, converter, pylon) -> None:
        self._camera = camera
        self._converter = converter
        self._pylon = pylon

    def read(self) -> Tuple[bool, np.ndarray]:
        grab_result = self._camera.RetrieveResult(
            1000,
            self._pylon.TimeoutHandling_ThrowException,
        )
        try:
            if not grab_result.GrabSucceeded():
                raise RuntimeError(
                    "Pylon-Grab fehlgeschlagen: "
                    f"{grab_result.ErrorCode} {grab_result.ErrorDescription}"
                )
            image = self._converter.Convert(grab_result)
            return True, image.GetArray().copy()
        finally:
            grab_result.Release()

    def release(self) -> None:
        try:
            if self._camera.IsGrabbing():
                self._camera.StopGrabbing()
        finally:
            if self._camera.IsOpen():
                self._camera.Close()


def open_camera(camera: str):
    if camera == "realsense":
        try:
            import pyrealsense2 as rs
        except ImportError:
            raise RuntimeError(
                "pyrealsense2 ist nicht installiert. Installiere mit "
                "'py -m pip install pyrealsense2 opencv-python numpy'"
            )

        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        profile = pipeline.start(config)
        align = rs.align(rs.stream.color)
        return pipeline, align, profile, rs

    if camera == "pylon":
        try:
            from pypylon import pylon
        except ImportError as error:
            raise RuntimeError(
                "pypylon ist nicht installiert. Installiere mit "
                "'py -m pip install pypylon'"
            ) from error

        pylon_camera = None
        try:
            device = pylon.TlFactory.GetInstance().CreateFirstDevice()
            pylon_camera = pylon.InstantCamera(device)
            pylon_camera.Open()
            converter = pylon.ImageFormatConverter()
            converter.OutputPixelFormat = pylon.PixelType_BGR8packed
            converter.OutputBitAlignment.Value = pylon.OutputBitAlignment_MsbAligned
            pylon_camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
        except Exception as error:
            if pylon_camera is not None and pylon_camera.IsOpen():
                pylon_camera.Close()
            raise RuntimeError(
                f"Pylon-Kamera konnte nicht gestartet werden: {error}"
            ) from error
        return PylonCapture(pylon_camera, converter, pylon), None, None, None

    if camera != "webcam":
        raise ValueError(f"Unbekannter Kameratyp: {camera}")

    # OpenCV usually assigns index 1 to an additional USB camera.
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    capture = cv2.VideoCapture(1, backend)
    if capture.isOpened():
        return capture, None, None, None
    capture.release()

    capture = cv2.VideoCapture(0, backend)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError("Keine Webcam konnte geoeffnet werden")
    return capture, None, None, None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Dunkles Rechteck segmentieren und Breite/Hoehe messen"
    )
    parser.add_argument(
        "--camera",
        choices=["realsense", "webcam", "pylon"],
        default="realsense",
    )
    parser.add_argument(
        "--saturation-threshold",
        type=int,
        default=45,
        help="Mindest-Farbsättigung für die Segmentierung (HSV, 0 bis 255)",
    )
    parser.add_argument(
        "--closing-size",
        type=int,
        default=7,
        help="Größe des Morphologie-Schließkerns; kleiner hält nahe Tücher getrennt",
    )
    parser.add_argument("--min-area-ratio", type=float, default=0.01)
    args = parser.parse_args()

    if not 0 <= args.saturation_threshold <= 255:
        parser.error("--saturation-threshold muss zwischen 0 und 255 liegen")
    if not 1 <= args.closing_size <= 31 or args.closing_size % 2 == 0:
        parser.error("--closing-size muss eine ungerade Zahl zwischen 1 und 31 sein")

    try:
        camera, align, profile, rs = open_camera(args.camera)
    except RuntimeError as error:
        print(f"Fehler: {error}", file=sys.stderr)
        return 1

    try:
        while True:
            if args.camera == "realsense":
                frames = camera.wait_for_frames()
                frames = align.process(frames)
                color_frame = frames.get_color_frame()
                depth_frame = frames.get_depth_frame()
                if not color_frame or not depth_frame:
                    continue
                frame = np.asanyarray(color_frame.get_data())
                depth_profile = depth_frame.profile
                intrinsics = depth_profile.as_video_stream_profile().get_intrinsics()
            else:
                ok, frame = camera.read()
                if not ok:
                    continue
                depth_frame = None
                intrinsics = None

            results = find_objects(
                frame,
                args.saturation_threshold,
                args.min_area_ratio,
                args.closing_size,
            )
            if args.camera == "realsense":
                for result in results:
                    measured = realsense_measurement(result.quad, depth_frame, intrinsics)
                    if measured is not None:
                        result.width_mm, result.height_mm, distance_m = measured
                        result.depth_available = True

            output = draw_measurements(frame, results)
            cv2.imshow("Ergebnis", output)
            cv2.imshow(
                "Binarmaske",
                find_object_mask(frame, args.saturation_threshold, args.closing_size),
            )

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("+") or key == ord("="):
                args.saturation_threshold = min(255, args.saturation_threshold + 5)
            if key == ord("-"):
                args.saturation_threshold = max(0, args.saturation_threshold - 5)
    finally:
        if args.camera == "realsense":
            camera.stop()
        else:
            camera.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
