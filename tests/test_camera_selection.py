import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from rectangle_measurement import PylonCapture, open_camera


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

    def test_opens_first_pylon_camera_with_bgr_conversion(self) -> None:
        pylon = Mock()
        pylon.TlFactory.GetInstance.return_value.CreateFirstDevice.return_value = "device"
        pylon.PixelType_BGR8packed = "BGR8"
        pylon.OutputBitAlignment_MsbAligned = "MsbAligned"
        pylon.GrabStrategy_LatestImageOnly = "LatestImageOnly"
        pylon_camera = Mock()
        pylon_camera.IsOpen.return_value = True
        converter = Mock()
        pylon.InstantCamera.return_value = pylon_camera
        pylon.ImageFormatConverter.return_value = converter

        with patch.dict(sys.modules, {"pypylon": SimpleNamespace(pylon=pylon)}):
            camera, align, profile, rs = open_camera("pylon")

        self.assertIsInstance(camera, PylonCapture)
        self.assertIsNone(align)
        self.assertIsNone(profile)
        self.assertIsNone(rs)
        pylon_camera.Open.assert_called_once()
        pylon_camera.StartGrabbing.assert_called_once_with("LatestImageOnly")
        self.assertEqual(converter.OutputPixelFormat, "BGR8")
        self.assertEqual(converter.OutputBitAlignment.Value, "MsbAligned")

    def test_pylon_capture_returns_a_copy_and_releases_grab_result(self) -> None:
        pylon = Mock()
        pylon.TimeoutHandling_ThrowException = "throw"
        pylon_camera = Mock()
        converter = Mock()
        grab_result = Mock()
        grab_result.GrabSucceeded.return_value = True
        pylon_camera.RetrieveResult.return_value = grab_result
        frame = np.ones((4, 5, 3), dtype=np.uint8)
        converter.Convert.return_value.GetArray.return_value = frame
        capture = PylonCapture(pylon_camera, converter, pylon)

        ok, captured_frame = capture.read()

        self.assertTrue(ok)
        np.testing.assert_array_equal(captured_frame, frame)
        self.assertIsNot(captured_frame, frame)
        grab_result.Release.assert_called_once()
        pylon_camera.RetrieveResult.assert_called_once_with(1000, "throw")


if __name__ == "__main__":
    unittest.main()
