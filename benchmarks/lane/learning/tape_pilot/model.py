"""Offline, restricted loader for trusted YOLO11 segment checkpoints."""

import os

os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"
import cv2
import numpy as np
import torch
from ultralytics.nn.modules import block as m
from ultralytics.nn.modules import conv, head
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils import nms, ops

allow = [
    SegmentationModel,
    m.Attention,
    m.Bottleneck,
    m.C2PSA,
    m.C3k,
    m.C3k2,
    m.DFL,
    m.PSABlock,
    m.Proto,
    m.SPPF,
    conv.Concat,
    conv.Conv,
    conv.DWConv,
    head.Segment,
    torch.Size,
    set,
]
allow += [
    getattr(torch.nn, k)
    for k in [
        "SiLU",
        "BatchNorm2d",
        "ModuleList",
        "Sequential",
        "Conv2d",
        "ConvTranspose2d",
        "Identity",
        "MaxPool2d",
        "Upsample",
    ]
]


def load(p, device, expected_labels=None):
    with torch.serialization.safe_globals(allow):
        ck = torch.load(p, map_location="cpu", weights_only=True)
    if (
        expected_labels is not None
        and "visionlab" in ck
        and ck["visionlab"]["evaluation"] != expected_labels
    ):
        raise ValueError(
            "Checkpoint was trained with a different evaluation exclusion list"
        )
    net = ck["model"].float().eval().to(device)
    if (
        not isinstance(net, SegmentationModel)
        or net.names[0].replace(" ", "_") != "black_line"
    ):
        raise ValueError(
            "Expected a segmentation checkpoint with black_line at class 0"
        )
    if not all(torch.isfinite(t).all() for t in net.state_dict().values()):
        raise ValueError("Nonfinite weights")
    return net


def input_img(img):
    return cv2.copyMakeBorder(
        cv2.resize(img, (640, 360)),
        12,
        12,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )


def as_tensor(images, device):
    return (
        torch.from_numpy(np.stack(images)[..., ::-1].copy())
        .permute(0, 3, 1, 2)
        .to(device)
        .float()
        / 255
    )


@torch.no_grad()
def infer(net, images, padding=12):
    net.eval()
    pred, proto = net(as_tensor(images, next(net.parameters()).device))[0]
    if not torch.isfinite(pred).all() or not torch.isfinite(proto).all():
        raise ValueError("Nonfinite prediction")
    boxes = nms.non_max_suppression(
        pred, conf_thres=0.25, iou_thres=0.7, nc=len(net.names), max_time_img=4
    )
    result = []
    for i, b in enumerate(boxes):
        rows = []
        if len(b):
            mask = (
                ops.process_mask(
                    proto[i], b[:, 6:], b[:, :4], images[0].shape[:2], upsample=True
                )
                .cpu()
                .numpy()
            )
            for bb, a in zip(b.cpu().numpy(), mask):
                if padding:
                    a[:padding] = 0
                    a[-padding:] = 0
                if a.any():
                    rows.append((int(bb[5]), float(bb[4]), a))
        result.append(rows)
    return result
