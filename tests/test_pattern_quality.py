import unittest
from unittest.mock import patch

import cv2
import numpy as np

from pattern_quality import (
    PATTERN_AGREEMENT_THRESHOLD,
    _analyze_aligned_pattern,
    _best_template_offset,
    _find_homography,
    compare_aligned_pattern,
    detect_pattern_region,
    extract_defect_polygons,
    locate_pattern_in_reference,
    map_mask_outline_to_reference,
    pattern_agreement_score,
    PatternQualityInspector,
)
from rectangle_measurement import (
    QuadMeasurement,
    draw_measurements,
    find_fabric_objects,
    segment_fabric,
)


class FabricSegmentationTests(unittest.TestCase):
    def test_white_and_patterned_areas_share_one_cloth_mask(self) -> None:
        frame = np.full((300, 400, 3), 20, dtype=np.uint8)
        frame[60:240, 80:320] = (30, 70, 180)
        frame[110:190, 160:250] = (255, 255, 255)
        frame[120:180, 90:120] = (20, 20, 20)

        mask = segment_fabric(frame, background_threshold=25, closing_size=7)
        objects = find_fabric_objects(
            frame,
            min_area_ratio=0.01,
            closing_size=7,
            background_threshold=25,
        )

        self.assertEqual(mask[150, 200], 255)
        self.assertEqual(mask[150, 100], 255)
        self.assertEqual(mask[40, 100], 0)
        self.assertEqual(len(objects), 1)
        self.assertGreater(objects[0].width_px, 200)

    def test_non_rectangular_contour_is_returned_with_shape_warning(self) -> None:
        frame = np.full((300, 400, 3), 20, dtype=np.uint8)
        points = np.array(
            [[80, 60], [320, 60], [350, 240], [200, 280], [50, 220]],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(frame, points, (30, 70, 180))

        objects = find_fabric_objects(
            frame,
            min_area_ratio=0.01,
            closing_size=7,
            background_threshold=25,
        )

        self.assertEqual(len(objects), 1)
        self.assertEqual(objects[0].shape_warning, "Kontur ist nicht rechteckig")


class PatternComparisonTests(unittest.TestCase):
    def setUp(self) -> None:
        self.expected = np.full((180, 240, 3), (30, 60, 170), dtype=np.uint8)
        self.expected[::12, :] = (20, 180, 50)
        self.expected[:, ::15] = (180, 40, 160)
        self.mask = np.full((180, 240), 255, dtype=np.uint8)

    def test_matching_pattern_has_no_warning(self) -> None:
        self.assertEqual(
            compare_aligned_pattern(self.expected, self.mask, self.expected),
            "",
        )
        self.assertEqual(
            pattern_agreement_score(self.expected, self.mask, self.expected),
            100.0,
        )

    def test_good_part_threshold_is_95_percent(self) -> None:
        self.assertEqual(PATTERN_AGREEMENT_THRESHOLD, 95.0)

    def test_white_patch_is_reported_as_missing_print(self) -> None:
        frame = self.expected.copy()
        frame[50:100, 80:140] = (255, 255, 255)

        warning = compare_aligned_pattern(frame, self.mask, self.expected)

        self.assertIn("Muster fehlt teilweise", warning)
        self.assertNotIn("Heller Strich", warning)

    def test_small_white_area_is_accepted_at_85_percent_threshold(self) -> None:
        frame = self.expected.copy()
        frame[70:90, 100:130] = (255, 255, 255)

        warning = compare_aligned_pattern(frame, self.mask, self.expected)

        self.assertNotIn("Muster fehlt teilweise", warning)
        self.assertNotIn("Musterabweichung", warning)

    def test_long_bright_line_is_reported(self) -> None:
        frame = self.expected.copy()
        frame[90:93, 25:215] = (255, 255, 255)

        warning = compare_aligned_pattern(frame, self.mask, self.expected)

        self.assertIn("Heller Strich im Muster erkannt", warning)
        self.assertNotIn("Muster fehlt teilweise", warning)

    def test_large_saturated_color_patch_reduces_agreement_below_threshold(self) -> None:
        frame = self.expected.copy()
        frame[50:130, 70:170] = (255, 0, 0)

        warning = compare_aligned_pattern(frame, self.mask, self.expected)

        self.assertIn("Musterabweichung", warning)
        self.assertLess(
            pattern_agreement_score(frame, self.mask, self.expected),
            PATTERN_AGREEMENT_THRESHOLD,
        )

    def test_template_matching_finds_best_translation(self) -> None:
        rng = np.random.default_rng(42)
        expected = np.zeros((80, 90, 3), dtype=np.uint8)
        expected[18:58, 20:65] = rng.integers(
            0,
            256,
            size=(40, 45, 3),
            dtype=np.uint8,
        )
        frame = np.zeros_like(expected)
        frame[15:55, 23:68] = expected[18:58, 20:65]
        mask = np.zeros(expected.shape[:2], dtype=np.uint8)
        mask[18:58, 20:65] = 255

        self.assertEqual(
            _best_template_offset(frame, expected, mask),
            (3, -3),
        )

    def test_cloth_outline_is_mapped_into_reference_coordinates(self) -> None:
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[20:61, 10:41] = 255
        frame_to_reference = np.array(
            [[1, 0, 100], [0, 1, 30], [0, 0, 1]],
            dtype=np.float64,
        )

        outline = map_mask_outline_to_reference(
            mask,
            frame_to_reference,
            (300, 300, 3),
        )

        self.assertIsNotNone(outline)
        points = outline.reshape(-1, 2)
        self.assertEqual(tuple(points.min(axis=0)), (110.0, 50.0))
        self.assertEqual(tuple(points.max(axis=0)), (140.0, 90.0))

    def test_collapsed_outline_is_rejected(self) -> None:
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[20:81, 10:91] = 255
        collapsed_homography = np.array(
            [[1, 0, 0], [0, 0, 0], [0, 0, 1]],
            dtype=np.float64,
        )

        outline = map_mask_outline_to_reference(
            mask,
            collapsed_homography,
            (300, 300, 3),
        )

        self.assertIsNone(outline)

    def test_homography_tries_multiple_ransac_calls(self) -> None:
        frame_points = np.float32([[10, 10], [20, 10], [20, 20], [10, 20]])
        reference_points = np.float32([[0, 0], [10, 0], [10, 10], [0, 10]])
        valid = np.eye(3, dtype=np.float64)
        inliers = np.ones((4, 1), dtype=np.uint8)
        bad = np.full((3, 3), 1e18, dtype=np.float64)

        with patch(
            "pattern_quality.cv2.findHomography",
            side_effect=[(bad, inliers)] * 9
            + [(valid, inliers)],
        ) as find_homography:
            homography, _ = _find_homography(
                frame_points,
                reference_points,
                4,
            )

        self.assertIs(homography, valid)
        self.assertEqual(find_homography.call_count, 10)

    def test_reference_outline_is_rectangle_after_template_offset(self) -> None:
        reference = np.random.default_rng(7).integers(
            0,
            256,
            size=(300, 400, 3),
            dtype=np.uint8,
        )
        frame = reference.copy()
        cloth_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cloth_mask[20:280, 20:380] = 255
        validated_homography = np.eye(3, dtype=np.float64)
        def return_validated_homography(frame_points, *_):
            return (
                validated_homography,
                np.ones((len(frame_points), 1), dtype=np.uint8),
            )

        with patch(
            "pattern_quality._find_homography",
            side_effect=return_validated_homography,
        ), patch(
            "pattern_quality._best_template_offset",
            return_value=(8, 8),
        ):
            inspection = PatternQualityInspector(reference).inspect_with_location(
                frame,
                cloth_mask,
            )

        points = inspection.reference_outline.reshape(-1, 2)
        np.testing.assert_array_equal(points.min(axis=0), [0, 0])
        np.testing.assert_array_equal(points.max(axis=0), [399, 299])

    def test_inspector_maps_perspective_cloth_outline_to_reference(self) -> None:
        rng = np.random.default_rng(7)
        reference = rng.integers(
            0,
            256,
            size=(300, 400, 3),
            dtype=np.uint8,
        )
        reference[30:270, 30:370] = (
            reference[30:270, 30:370] * 0.35
            + np.array([180, 80, 40]) * 0.65
        ).astype(np.uint8)
        reference_to_frame = np.array(
            [
                [1.05, 0.08, 25.0],
                [0.03, 0.95, 15.0],
                [0.0002, 0.0001, 1.0],
            ],
            dtype=np.float64,
        )
        frame = cv2.warpPerspective(
            reference,
            reference_to_frame,
            (640, 480),
        )
        reference_corners = np.float32(
            [[0, 0], [400, 0], [400, 300], [0, 300]]
        )
        frame_corners = cv2.perspectiveTransform(
            reference_corners[None, ...],
            reference_to_frame,
        )[0].astype(np.int32)
        cloth_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(cloth_mask, frame_corners, 255)

        inspection = PatternQualityInspector(reference).inspect_with_location(
            frame,
            cloth_mask,
        )

        self.assertIsNotNone(inspection.reference_outline)
        points = inspection.reference_outline.reshape(-1, 2)
        self.assertGreater(cv2.contourArea(inspection.reference_outline), 100000)
        self.assertLess(float(points.min(axis=0)[0]), 5.0)
        self.assertLess(float(points.min(axis=0)[1]), 5.0)
        self.assertGreater(float(points.max(axis=0)[0]), 395.0)
        self.assertGreater(float(points.max(axis=0)[1]), 295.0)


class PatternRegionTests(unittest.TestCase):
    def test_partial_pattern_region_starts_at_long_edge(self) -> None:
        frame = np.full((200, 300, 3), 255, dtype=np.uint8)
        frame[:100] = (0, 255, 0)
        mask = np.full((200, 300), 255, dtype=np.uint8)

        region, coverage, edge = detect_pattern_region(frame, mask)

        self.assertEqual(edge, "top")
        self.assertAlmostEqual(coverage, 0.5)
        self.assertEqual(np.count_nonzero(region[:100]), 30000)
        self.assertEqual(np.count_nonzero(region[100:]), 0)

    def test_white_cloth_has_no_pattern_region(self) -> None:
        frame = np.full((200, 300, 3), 255, dtype=np.uint8)
        mask = np.full((200, 300), 255, dtype=np.uint8)

        region, coverage, edge = detect_pattern_region(frame, mask)

        self.assertEqual(edge, "none")
        self.assertEqual(coverage, 0.0)
        self.assertEqual(np.count_nonzero(region), 0)

    def test_matching_uses_reference_content_without_filename_labels(self) -> None:
        reference = np.random.default_rng(7).integers(
            0,
            256,
            size=(300, 400, 3),
            dtype=np.uint8,
        )
        frame = reference.copy()
        mask = np.full((300, 400), 255, dtype=np.uint8)
        candidate = PatternQualityInspector(reference)
        inspector = PatternQualityInspector(
            reference,
            matching_inspectors=[candidate],
        )

        good = inspector.inspect_with_location(frame, mask)
        bad = reference.copy()
        bad[50:250, 50:350] = (255, 255, 255)
        bad_result = inspector.inspect_with_location(bad, mask)

        self.assertEqual(good.warning, "")
        self.assertEqual(good.agreement, 100.0)
        self.assertIn("Musterabweichung", bad_result.warning)
        self.assertLess(bad_result.agreement, PATTERN_AGREEMENT_THRESHOLD)

    def test_locate_pattern_in_reference_frames_only_printed_subregion(self) -> None:
        rng = np.random.default_rng(123)
        reference = rng.integers(0, 256, size=(200, 900, 3), dtype=np.uint8)
        reference = cv2.GaussianBlur(reference, (5, 5), 0)

        # Extract a sub-region representing a full cloth (scaled up 2x in camera)
        sub_x, sub_y, sub_w, sub_h = 340, 40, 140, 120
        sub_patch = reference[sub_y:sub_y + sub_h, sub_x:sub_x + sub_w]
        cloth_img = cv2.resize(sub_patch, (sub_w * 2, sub_h * 2), interpolation=cv2.INTER_LINEAR)
        cloth_img = cv2.rotate(cloth_img, cv2.ROTATE_180)

        # Place on a dark background with only the bottom half printed (simulating missing print)
        frame = np.full((340, 380, 3), 20, dtype=np.uint8)
        frame[50:50 + cloth_img.shape[0], 50:50 + cloth_img.shape[1]] = cloth_img
        cloth_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cloth_mask[50:50 + cloth_img.shape[0], 50:50 + cloth_img.shape[1]] = 255

        # Top half of cloth_img (which is bottom half of sub_patch due to 180° rotation)
        pattern_region = np.zeros_like(cloth_mask)
        half_h = cloth_img.shape[0] // 2
        pattern_region[50:50 + half_h, 50:50 + cloth_img.shape[1]] = 255

        outline = locate_pattern_in_reference(frame, cloth_mask, pattern_region, reference)

        self.assertIsNotNone(outline)
        pts = outline.reshape(-1, 2)
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        # Must NOT span the full reference width (900)
        self.assertLess(x1 - x0, sub_w + 30)
        self.assertAlmostEqual(x0, sub_x, delta=15)
        self.assertAlmostEqual(x1, sub_x + sub_w - 1, delta=15)
        self.assertAlmostEqual(y0, sub_y + sub_h // 2, delta=15)
        self.assertAlmostEqual(y1, sub_y + sub_h - 1, delta=15)

    def test_defect_polygons_mark_missing_print_area(self) -> None:
        expected = np.full((180, 240, 3), (30, 60, 170), dtype=np.uint8)
        frame = expected.copy()
        frame[40:120, 60:160] = (255, 255, 255)
        mask = np.full((180, 240), 255, dtype=np.uint8)

        warning, _, defect_mask = _analyze_aligned_pattern(frame, mask, expected)
        polygons = extract_defect_polygons(defect_mask, cloth_area=int(mask.size))

        self.assertIn("Muster fehlt teilweise", warning)
        self.assertEqual(len(polygons), 1)
        pts = polygons[0].reshape(-1, 2)
        self.assertAlmostEqual(float(pts[:, 0].min()), 60.0, delta=5.0)
        self.assertAlmostEqual(float(pts[:, 0].max()), 159.0, delta=5.0)
        self.assertAlmostEqual(float(pts[:, 1].min()), 40.0, delta=5.0)
        self.assertAlmostEqual(float(pts[:, 1].max()), 119.0, delta=5.0)

    def test_draw_measurements_draws_red_defect_polygon(self) -> None:
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        quad = np.array([[20, 20], [180, 20], [180, 180], [20, 180]], dtype=np.float32)
        polygon = np.array([[[60, 60]], [[140, 60]], [[140, 140]], [[60, 140]]], dtype=np.float32)
        measurement = QuadMeasurement(
            quad=quad,
            mask=np.full((200, 200), 255, dtype=np.uint8),
            contour=quad.reshape(-1, 1, 2).astype(np.int32),
            width_px=160.0,
            height_px=160.0,
            defect_polygons=[polygon],
        )

        rendered = draw_measurements(frame, [measurement])

        # Edge of the defect polygon should be drawn in pure red (BGR: 0, 0, 255)
        self.assertEqual(tuple(int(v) for v in rendered[60, 100]), (0, 0, 255))


if __name__ == "__main__":
    unittest.main()
