import hashlib
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from benchmarks.lane.hailo_tiny_unet import describe_hef, open_segmenter


def stream(name, channels, scale, zero):
    return SimpleNamespace(name=name, shape=(224, 640, channels),
                           format=SimpleNamespace(type="UINT8", order="NHWC"),
                           quant_info=SimpleNamespace(qp_scale=scale, qp_zp=zero))


class HailoTinyTests(unittest.TestCase):
    def setUp(self):
        self.hp = MagicMock(__version__="4.23.0")
        self.hp.FormatType.UINT8 = "UINT8"
        self.hp.FormatOrder.NHWC = "NHWC"
        self.source = stream("rgb", 3, 1., 0.)
        self.output = stream("logits", 1, 0.0912012830376625, 177.)
        self.hef = self.hp.HEF.return_value
        self.hef.get_network_group_names.return_value = ["tiny_unet"]
        self.hef.get_input_vstream_infos.return_value = [self.source]
        self.hef.get_output_vstream_infos.return_value = [self.output]
        self.path = Mock()
        self.path.read_bytes.return_value = b"model"
        self.device = self.hp.VDevice.return_value
        self.model = self.device.__enter__.return_value.create_infer_model.return_value
        self.context = self.model.configure.return_value
        self.configured = self.context.__enter__.return_value

    def test_native_uint8_cutoff_and_reused_bindings(self):
        def infer(bindings, callback):
            self.assertEqual(bindings, [self.configured.create_bindings.return_value])
            buffers = self.configured.create_bindings.call_args.kwargs
            rgb = buffers["input_buffers"]["rgb"]
            self.assertTrue(rgb.flags.c_contiguous)
            self.assertEqual(rgb[0, 0].tolist(), [255, 17, 0])
            out = buffers["output_buffers"]["logits"]
            out.fill(192)
            if self.configured.run_async.call_count == 1:
                out[0, 1, 0] = 193
            callback(completion_info=SimpleNamespace(exception=None))
            return self.configured.run_async.return_value

        image = np.zeros((224, 640, 3), dtype=np.uint8)
        image[0, 0] = (0, 17, 255)
        self.configured.run_async.side_effect = infer
        with patch.dict(sys.modules, hailo_platform=self.hp):
            with open_segmenter(self.path, 224, 640, 0.8) as (segment, meta):
                self.assertEqual(meta["mask_cutoff_uint8"], 193)
                self.assertEqual(meta["hef_sha256"], hashlib.sha256(b"model").hexdigest())
                first = segment(image)
                second = segment(image)
                self.assertFalse(second.any())
                self.assertTrue(first[0, 1])
                self.assertEqual(first.sum(), 1)
                self.assertEqual(first.shape, (224, 640))
                self.assertEqual(image[0, 0].tolist(), [0, 17, 255])
                with self.assertRaises(ValueError):
                    segment(image.astype(np.float32))
        params = self.hp.VDevice.create_params.return_value
        self.assertIs(params.scheduling_algorithm, self.hp.HailoSchedulingAlgorithm.ROUND_ROBIN)
        self.hp.VDevice.assert_called_once_with(params)
        self.model.set_batch_size.assert_called_once_with(1)
        self.configured.create_bindings.assert_called_once()
        self.assertEqual(self.configured.run_async.call_count, 2)
        self.assertEqual(self.configured.run_async.return_value.wait.call_count, 2)
        self.context.__exit__.assert_called_once()
        self.device.__exit__.assert_called_once()

    def test_invalid_hef_or_quantization(self):
        for obj, key, value in [
            (self.source, "shape", (640, 224, 3)),
            (self.output.format, "order", "NCHW"),
            (self.output.format, "type", "FLOAT32"),
            (self.source.quant_info, "qp_scale", 1/255),
            (self.output.quant_info, "qp_scale", float("nan")),
            (self.output.quant_info, "qp_scale", 0),
            (self.output.quant_info, "qp_zp", 255),
            (self.hef.get_output_vstream_infos, "return_value", []),
            (self.hef.get_network_group_names, "return_value", ["classifier"]),
        ]:
            with self.subTest(key=key, value=value), patch.object(obj, key, value):
                with self.assertRaises(ValueError):
                    describe_hef(self.hp, b"model", 224, 640, 0.8)

    def test_cutoff_tracks_hef_scale(self):
        self.output.quant_info.qp_scale = .5
        self.assertEqual(describe_hef(self.hp, b"model", 224, 640, .8)["mask_cutoff_uint8"], 180)

    def test_failed_completion_does_not_reuse_previous_mask(self):
        def infer(bindings, callback):
            error = None
            if self.configured.run_async.call_count == 1:
                self.configured.create_bindings.call_args.kwargs["output_buffers"]["logits"].fill(255)
            else:
                error = RuntimeError("HAILO_STREAM_NOT_ACTIVATED")
            callback(completion_info=SimpleNamespace(exception=error))
            return self.configured.run_async.return_value

        self.configured.run_async.side_effect = infer
        image = np.zeros((224, 640, 3), dtype=np.uint8)
        with patch.dict(sys.modules, hailo_platform=self.hp), self.assertRaisesRegex(RuntimeError, "NOT_ACTIVATED"):
            with open_segmenter(self.path, 224, 640, .8) as (segment, _):
                self.assertTrue(segment(image).all())
                segment(image)
        self.context.__exit__.assert_called_once()
        self.device.__exit__.assert_called_once()

    def test_missing_completion_rejected(self):
        with patch.dict(sys.modules, hailo_platform=self.hp), self.assertRaisesRegex(RuntimeError, "Missing Hailo"):
            with open_segmenter(self.path, 224, 640, .8) as (segment, _):
                segment(np.zeros((224, 640, 3), dtype=np.uint8))

    def test_timeout_propagates_and_releases_device(self):
        self.configured.run_async.return_value.wait.side_effect = TimeoutError("device timeout")
        with patch.dict(sys.modules, hailo_platform=self.hp), self.assertRaises(TimeoutError):
            with open_segmenter(self.path, 224, 640, .8) as (segment, _):
                segment(np.zeros((224, 640, 3), dtype=np.uint8))
        self.context.__exit__.assert_called_once()
        self.device.__exit__.assert_called_once()

    def test_missing_runtime_explicit(self):
        with patch.dict(sys.modules, hailo_platform=None), self.assertRaisesRegex(RuntimeError, "hailo_platform"):
            with open_segmenter(self.path, 224, 640, .8):
                self.fail("HailoRT cannot silently fall back to CPU")
