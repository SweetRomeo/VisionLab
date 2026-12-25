"""Batch-one HailoRT inference for the RGB /255 Tiny U-Net logit HEF."""

from contextlib import contextmanager
import hashlib
import math

import numpy as np


def _stream(streams, shape, hp):
    if len(streams) != 1:
        raise ValueError("Expected one Tiny U-Net input and one output")
    stream = streams[0]
    if (tuple(stream.shape) != shape or stream.format.type != hp.FormatType.UINT8
            or stream.format.order != hp.FormatOrder.NHWC):
        raise ValueError(f"Expected UINT8 NHWC {shape} for {stream.name}")
    q = stream.quant_info
    scale, zp = float(q.qp_scale), float(q.qp_zp)
    if not math.isfinite(scale) or scale <= 0 or not 0 <= zp <= 255:
        raise ValueError(f"Invalid quantization parameters for {stream.name}")
    return dict(name=stream.name, shape=list(shape), dtype="uint8", layout="NHWC",
                scale=scale, zero_point=zp)


def describe_hef(hp, data, height, width, threshold):
    """Read the exact HEF bytes used for inference, without claiming a device."""
    hef = hp.HEF(data)
    if list(hef.get_network_group_names()) != ["tiny_unet"]:
        raise ValueError("Expected the tiny_unet network group")
    src = _stream(hef.get_input_vstream_infos(), (height, width, 3), hp)
    dst = _stream(hef.get_output_vstream_infos(), (height, width, 1), hp)
    if src["scale"] != 1 or src["zero_point"] != 0:
        raise ValueError("Expected raw RGB bytes with normalization in the HEF")
    # sigmoid(logit) >= threshold, evaluated in the output's integer domain.
    logit = math.log(threshold / (1 - threshold))
    cutoff = math.ceil(logit / dst["scale"] + dst["zero_point"])
    if not 1 <= cutoff <= 255:
        raise ValueError("Mask threshold is outside the HEF's usable logit range")
    return dict(hef_sha256=hashlib.sha256(data).hexdigest(), hailort=hp.__version__,
                batch_size=1, input=src, output=dst, mask_cutoff_uint8=cutoff)


@contextmanager
def open_segmenter(path, height, width, threshold):
    """Keep device, configured model and synchronous buffers alive across clips."""
    try:
        import hailo_platform as hp
    except ImportError as exc:
        raise RuntimeError("--hef requires the HailoRT Python bindings (hailo_platform)") from exc

    data = path.read_bytes()
    info = describe_hef(hp, data, height, width, threshold)
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    logits = np.empty((height, width, 1), dtype=np.uint8)
    # Let the scheduler activate the network, independent of runtime defaults.
    params = hp.VDevice.create_params()
    params.scheduling_algorithm = hp.HailoSchedulingAlgorithm.ROUND_ROBIN
    with hp.VDevice(params) as device:
        model = device.create_infer_model(data)
        model.set_batch_size(1)
        model.input().set_format_type(hp.FormatType.UINT8)
        model.output().set_format_type(hp.FormatType.UINT8)
        with model.configure() as configured:
            bindings = configured.create_bindings(
                input_buffers={info["input"]["name"]: rgb},
                output_buffers={info["output"]["name"]: logits},
            )

            def segment(bgr):
                if bgr.shape != rgb.shape or bgr.dtype != np.uint8:
                    raise ValueError(f"Expected uint8 BGR image of shape {rgb.shape}")
                rgb[:] = bgr[:, :, ::-1]
                # HailoRT 4.23 can report a stream failure only via the
                # completion callback. Never score an unwritten or stale mask.
                completion = []

                def on_complete(completion_info):
                    completion.append(completion_info.exception)

                job = configured.run_async([bindings], callback=on_complete)
                job.wait(10000)
                if not completion:
                    raise RuntimeError("Missing Hailo inference completion")
                if completion[0] is not None:
                    raise completion[0]
                return logits[:, :, 0] >= info["mask_cutoff_uint8"]

            yield segment, info
