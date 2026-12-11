import unittest
from unittest.mock import Mock, patch

from rectangle_measurement import open_camera


class OpenCameraTests(unittest.TestCase):
    def test_prefers_secondary_camera_index(self) -> None:
        external_camera = Mock()
        external_camera.isOpened.return_value = True

        with patch(
            "rectangle_measurement.cv2.VideoCapture",
            return_value=external_camera,
        ) as video_capture:
            camera, align, profile, rs = open_camera("webcam")

        self.assertEqual(video_capture.call_args.args[0], 1)
        self.assertIs(camera, external_camera)
        self.assertIsNone(align)
        self.assertIsNone(profile)
        self.assertIsNone(rs)

    def test_falls_back_to_default_camera_index(self) -> None:
        unavailable_camera = Mock()
        unavailable_camera.isOpened.return_value = False
        internal_camera = Mock()
        internal_camera.isOpened.return_value = True

        with patch(
            "rectangle_measurement.cv2.VideoCapture",
            side_effect=[unavailable_camera, internal_camera],
        ) as video_capture:
            camera, _, _, _ = open_camera("webcam")

        self.assertEqual(
            [call.args[0] for call in video_capture.call_args_list],
            [1, 0],
        )
        unavailable_camera.release.assert_called_once()
        self.assertIs(camera, internal_camera)


if __name__ == "__main__":
    unittest.main()
