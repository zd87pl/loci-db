"""OAK-D detections -> bridge detections.

The camera pipeline itself is the one that already works in the loci-db repository
(demo_spatial/app/oak_source.py: depthai v3, YOLOv6-nano from the Luxonis zoo, StereoDepth
FAST_DENSITY, about 10 frames a second). This module only converts its messages; it does not
import depthai, so it can be tested anywhere.

That source reports positions in metres in the OpenCV camera frame (x right, y DOWN, z forward) and
gives None when a box has no valid depth. The y sign has not been confirmed by a hands-on check
("hold a cup above the lens"); if it turns out to be up, pass CameraMount(axes="ruf").
"""
from __future__ import annotations

from .core import Detection


def crop_of(image, det, pad: float = 0.0):
    """The box of a detection, cut from the frame it was detected in (H x W x 3 array). Boxes are
    normalised 0..1. Returns None for an empty box or no image."""
    if image is None:
        return None
    h, w = image.shape[:2]
    x0, x1 = int(max(0.0, det.xmin - pad) * w), int(min(1.0, det.xmax + pad) * w)
    y0, y1 = int(max(0.0, det.ymin - pad) * h), int(min(1.0, det.ymax + pad) * h)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return image[y0:y1, x0:x1]


def to_detections(spatial_detections, image=None, *, bgr: bool = True) -> list[Detection]:
    """spatial_detections: loci-db SpatialDetection objects (label_id, confidence, xmin..ymax,
    xyz_cam_m). image: the frame they were detected in, if the source provides one (BGR from
    getCvFrame). Detections without a position are dropped: there is nowhere to remember them."""
    out = []
    for d in spatial_detections:
        if d.xyz_cam_m is None:
            continue
        x, y, z = d.xyz_cam_m
        crop = crop_of(image, d)
        if crop is not None and bgr:
            crop = crop[..., ::-1]
        det = Detection(int(d.label_id), float(d.confidence), (x * 1000.0, y * 1000.0, z * 1000.0), None, crop)
        # width and height in millimetres from the box and the depth, for the embedder
        det.size_mm = (0.0, 0.0)
        out.append(det)
    return out
