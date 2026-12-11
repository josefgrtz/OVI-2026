import unittest

import numpy as np

from pattern_quality import (
    compare_aligned_pattern,
    map_mask_outline_to_reference,
)
from rectangle_measurement import find_fabric_objects, segment_fabric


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

    def test_white_patch_is_reported_as_missing_print(self) -> None:
        frame = self.expected.copy()
        frame[50:100, 80:140] = (255, 255, 255)

        warning = compare_aligned_pattern(frame, self.mask, self.expected)

        self.assertIn("Muster fehlt teilweise", warning)
        self.assertNotIn("Heller Strich", warning)

    def test_small_white_area_does_not_trigger_missing_print_warning(self) -> None:
        frame = self.expected.copy()
        frame[70:90, 100:130] = (255, 255, 255)

        warning = compare_aligned_pattern(frame, self.mask, self.expected)

        self.assertEqual(warning, "")

    def test_long_bright_line_is_reported(self) -> None:
        frame = self.expected.copy()
        frame[90:93, 25:215] = (255, 255, 255)

        warning = compare_aligned_pattern(frame, self.mask, self.expected)

        self.assertIn("Heller Strich im Muster erkannt", warning)
        self.assertNotIn("Muster fehlt teilweise", warning)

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


if __name__ == "__main__":
    unittest.main()
