import unittest

import numpy as np

from backend import (
    QualityWarningFilter,
    median_frames,
    part_classification,
    pylon_dimension_warning,
)


class QualityWarningFilterTests(unittest.TestCase):
    def test_isolated_warning_does_not_flag_good_part(self) -> None:
        warning_filter = QualityWarningFilter()
        observed = [
            warning_filter.update([""]),
            warning_filter.update(["Muster fehlt teilweise"]),
            warning_filter.update([""]),
            warning_filter.update(["Musterabgleich nicht moeglich"]),
            warning_filter.update([""]),
        ]

        self.assertEqual(observed, [[""], [""], [""], [""], [""]])

    def test_persistent_defect_is_reported_and_cleared_after_clean_frames(self) -> None:
        warning_filter = QualityWarningFilter()
        missing = "Muster fehlt teilweise"

        self.assertEqual(warning_filter.update([missing]), [""])
        self.assertEqual(warning_filter.update([missing]), [""])
        self.assertEqual(warning_filter.update([missing]), [missing])
        self.assertEqual(warning_filter.update([""]), [missing])
        self.assertEqual(warning_filter.update([""]), [missing])
        self.assertEqual(warning_filter.update([""]), [""])

    def test_persistent_match_failure_is_reported_as_uncertain(self) -> None:
        warning_filter = QualityWarningFilter()
        no_match = "Musterabgleich nicht moeglich"

        self.assertEqual(warning_filter.update([no_match]), [""])
        self.assertEqual(warning_filter.update([no_match]), [""])
        self.assertEqual(
            warning_filter.update([no_match]),
            ["Musterabgleich instabil - Ergebnis unsicher"],
        )

    def test_persistent_low_pattern_agreement_is_reported(self) -> None:
        warning_filter = QualityWarningFilter()
        mismatch = "Musterabweichung (98.0 %)"

        self.assertEqual(warning_filter.update([mismatch]), [""])
        self.assertEqual(warning_filter.update([mismatch]), [""])
        self.assertEqual(
            warning_filter.update([mismatch]),
            ["Musterabweichung erkannt"],
        )


class MedianFramesTests(unittest.TestCase):
    def test_median_uses_middle_value_for_each_pixel(self) -> None:
        frames = [
            np.full((2, 3, 3), 10, dtype=np.uint8),
            np.full((2, 3, 3), 30, dtype=np.uint8),
            np.full((2, 3, 3), 20, dtype=np.uint8),
            np.full((2, 3, 3), 100, dtype=np.uint8),
            np.full((2, 3, 3), 40, dtype=np.uint8),
        ]

        result = median_frames(frames)

        np.testing.assert_array_equal(result, np.full((2, 3, 3), 30))


class PartClassificationTests(unittest.TestCase):
    def test_empty_quality_warning_is_good_part(self) -> None:
        self.assertEqual(part_classification(""), "Gutteil")

    def test_quality_warning_is_bad_part(self) -> None:
        self.assertEqual(
            part_classification("Musterabweichung (82.0 %)"),
            "Schlechtteil",
        )

    def test_pylon_pixel_dimensions_within_range_are_good_part(self) -> None:
        self.assertEqual(pylon_dimension_warning(1830.0, 1560.0), "")
        self.assertEqual(pylon_dimension_warning(1837.5, 1567.5), "")
        self.assertEqual(pylon_dimension_warning(1845.0, 1575.0), "")
        self.assertEqual(
            part_classification(pylon_dimension_warning(1837.5, 1567.5)),
            "Gutteil",
        )

    def test_pylon_pixel_dimensions_outside_range_are_bad_part(self) -> None:
        for width, height in (
            (1829.9, 1567.5),
            (1845.1, 1567.5),
            (1837.5, 1559.9),
            (1837.5, 1575.1),
        ):
            warning = pylon_dimension_warning(width, height)
            self.assertNotEqual(warning, "")
            self.assertEqual(part_classification(warning), "Schlechtteil")


if __name__ == "__main__":
    unittest.main()
