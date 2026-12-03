"""``LOCI_DETECTION_SOURCE=rover``: the MentorPi as a LOCI detection source.

Every camera frame becomes a :class:`DetectionFrame` whose ``oracle_pose`` is the colour
camera's pose in the room frame, computed from the SLAM pose at the frame's capture time:

``T_room_cam = T_room_map @ T_map_base(x, y, yaw) @ T_base_cam``

* ``map``: SLAM frame, z up (REP-103).  ``room``: LOCI's room frame, y up, right-handed, so
  ``room = (map_x, map_z, -map_y)``.  The room's extents must cover the map (see
  ``deploy/rover/rooms.json``).
* ``T_base_cam``: OpenCV optical frame (x right, y down, z forward) mounted at
  ``LOCI_ROVER_CAM_XYZ`` on base_link, pitched down by ``LOCI_ROVER_CAM_PITCH_DEG``.

Frames taken while the robot turns fast, or while SLAM is lost, carry an *unanchored* pose so
the runtime shows the boxes but does not store positions it cannot trust.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import numpy as np

from demo_spatial.app.detection_source import (
    CameraPose,
    DetectionFrame,
    SourceStatus,
    SpatialDetection,
)

from .camera import Hp60cCamera, RgbdFrame, box_xyz
from .detector import COCO80, YoloOnnx
from .robot import Rover, RoverConfig

logger = logging.getLogger(__name__)

#: Household objects worth remembering (COCO names).  People are left out on purpose: they walk
#: around and would fill "what changed" with noise; set LOCI_ROVER_CLASSES to override.
DEFAULT_CLASSES = (
    "backpack,umbrella,handbag,suitcase,bottle,wine glass,cup,bowl,banana,apple,orange,"
    "chair,couch,potted plant,bed,dining table,tv,laptop,mouse,remote,keyboard,cell phone,"
    "microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,"
    "sports ball,cat,dog,bicycle,toilet"
)

R_ROOM_MAP = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
R_BASE_OPT = np.array([[0, 0, 1.0], [-1.0, 0, 0], [0, -1.0, 0]])  # optical -> base (no pitch)


def T_base_cam(xyz: tuple[float, float, float], pitch_deg: float) -> np.ndarray:
    p = math.radians(pitch_deg)  # positive = camera looks down
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    T = np.eye(4)
    T[:3, :3] = Ry @ R_BASE_OPT
    T[:3, 3] = xyz
    return T


def T_map_base(x: float, y: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = (x, y, 0.0)
    return T


def T_room_map() -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R_ROOM_MAP
    return T


def map_to_room(xyz) -> tuple[float, float, float]:
    x, y, z = xyz
    return (float(x), float(z), float(-y))


def room_to_map(xyz) -> tuple[float, float, float]:
    x, y, z = xyz
    return (float(x), float(-z), float(y))


@dataclass
class RoverSourceConfig:
    room: str = "home"
    model_path: str = ""
    conf: float = 0.45
    fps: float = 6.0
    max_turn_rad_s: float = 0.6
    max_pose_age_s: float = 0.25
    min_depth_mm: int = 250
    max_depth_mm: int = 4500
    classes: tuple[str, ...] = tuple(DEFAULT_CLASSES.split(","))
    locus: str = "auto"  # auto | off | /dev/ttyACMx: LOCUS memory co-processor (ESP32-S3)
    locus_host: str = ""

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> RoverSourceConfig:
        home = env.get("LOCI_HOME", os.path.expanduser("~/loci-handheld"))
        return cls(
            room=env.get("LOCI_ROVER_ROOM", "home") or "home",
            model_path=env.get("LOCI_ROVER_MODEL", "")
            or os.path.join(home, "models", "yolov8n-416.onnx"),
            conf=float(env.get("LOCI_ROVER_CONF", "0.45") or 0.45),
            fps=float(env.get("LOCI_ROVER_FPS", "6") or 6),
            max_turn_rad_s=float(env.get("LOCI_ROVER_MAX_TURN", "0.6") or 0.6),
            min_depth_mm=int(env.get("LOCI_ROVER_DEPTH_MIN_MM", "250") or 250),
            max_depth_mm=int(env.get("LOCI_ROVER_DEPTH_MAX_MM", "4500") or 4500),
            classes=tuple(
                c.strip()
                for c in (env.get("LOCI_ROVER_CLASSES") or DEFAULT_CLASSES).split(",")
                if c.strip()
            ),
            locus=(env.get("LOCI_ROVER_LOCUS", "auto") or "auto").strip(),
            locus_host=env.get("LOCI_ROVER_LOCUS_HOST", "") or os.path.expanduser("~/locus/host"),
        )


class RoverDetectionSource:
    name = "rover"

    def __init__(self, rcfg: RoverConfig, scfg: RoverSourceConfig) -> None:
        self.rcfg = rcfg
        self.scfg = scfg
        self.classes = [c for c in COCO80 if c in set(scfg.classes)] or list(COCO80)
        self.rover: Rover | None = None
        self.camera: Hp60cCamera | None = None
        self.detector: YoloOnnx | None = None
        self.T_bc = T_base_cam(rcfg.cam_xyz_m, rcfg.cam_pitch_deg)
        self.state = "init"
        self.error: str | None = None
        self.frames = 0
        self.det_ms = 0.0
        self.fps = 0.0
        self.skipped_motion = 0
        self.latest_jpeg: bytes | None = None
        self.latest_boxes: list[dict] = []
        self.locus = None  # LocusMemory when the board and its host code are present
        #: set by the app: () -> [(label, (map x, y, z) m, t_ms, conf)], LOCUS refills from it
        self.locus_backfill = None
        self._stop = threading.Event()

    # -- DetectionSource protocol -------------------------------------------------------
    def start(self) -> None:
        try:
            self.rover = Rover(self.rcfg)
        except Exception as exc:
            self.state, self.error = "error", f"rover: {exc}"
            logger.error("rover start failed: %s", exc)
            raise
        self.camera = Hp60cCamera()
        self.camera.start()
        try:
            self.detector = YoloOnnx(self.scfg.model_path, conf=self.scfg.conf)
            self.detector.set_classes(self.classes)
        except Exception as exc:
            self.error = f"detector: {exc}"
            logger.error("detector unavailable: %s", exc)
        self._start_locus()
        self.state = "running"

    def _start_locus(self) -> None:
        mode = self.scfg.locus
        if mode.lower() in ("off", "0", "none", ""):
            return
        if not os.path.isfile(os.path.join(self.scfg.locus_host, "pt_client.py")):
            logger.info("LOCUS host code not at %s; LOCUS off", self.scfg.locus_host)
            return
        from .locus import LocusMemory

        self.locus = LocusMemory(
            self.scfg.locus_host,
            port="auto" if mode.lower() == "auto" else mode,
            cam_xyz_m=self.rcfg.cam_xyz_m,
            cam_pitch_deg=self.rcfg.cam_pitch_deg,
            min_conf=self.scfg.conf,
            backfill=lambda: self.locus_backfill() if self.locus_backfill else [],
        )

    def stop(self) -> None:
        self._stop.set()
        if self.camera:
            self.camera.stop()
        if self.locus:
            self.locus.close()
        if self.rover:
            self.rover.close()

    def set_vocabulary(self, classes: list[str]) -> None:
        if self.detector is not None:
            want = set(self.classes)
            self.detector.set_classes([c for c in classes if c in want] or self.classes)

    def pose_for(self, t: float) -> CameraPose:
        rv = self.rover
        got = rv.pose_at(t) if rv is not None else None
        if got is None:
            return CameraPose(None, "camera", None, False, 0.0, (), float("inf"))
        (x, y, yaw), age = got
        T = T_room_map() @ T_map_base(x, y, yaw) @ self.T_bc
        trusted = (
            age <= self.scfg.max_pose_age_s
            and not rv.slam.lost
            and rv.angular_speed() <= self.scfg.max_turn_rad_s
        )
        return CameraPose(
            self.scfg.room, "room", T, trusted, 1.0 if trusted else 0.0, (), float(age)
        )

    def events(self) -> Iterator[DetectionFrame]:
        assert self.camera is not None
        seq = 0
        period = 1.0 / max(0.5, self.scfg.fps)
        t_fps, n_fps = time.monotonic(), 0
        while not self._stop.is_set():
            t_loop = time.monotonic()
            fr = self.camera.wait(seq, timeout=1.0)
            if fr is None:
                continue
            seq = fr.seq
            dets, boxes = self._detect(fr)
            pose = self.pose_for(fr.t)
            if not pose.anchored:
                self.skipped_motion += 1
            elif self.locus is not None and dets and self.rover is not None:
                got = self.rover.pose_at(fr.t)
                if got is not None:
                    self.locus.observe(fr.bgr, dets, got[0], fr.unix_ms)
            self.latest_jpeg = fr.jpeg
            self.latest_boxes = boxes
            self.frames += 1
            n_fps += 1
            if time.monotonic() - t_fps > 2.0:
                self.fps = n_fps / (time.monotonic() - t_fps)
                t_fps, n_fps = time.monotonic(), 0
            yield DetectionFrame(
                timestamp_ms=fr.unix_ms,
                seq=fr.seq,
                detections=dets,
                source=self.name,
                oracle_pose=pose,
            )
            time.sleep(max(0.0, period - (time.monotonic() - t_loop)))

    def _detect(self, fr: RgbdFrame) -> tuple[list[SpatialDetection], list[dict]]:
        if self.detector is None:
            return [], []
        t0 = time.monotonic()
        boxes = self.detector(fr.bgr)
        self.det_ms = (time.monotonic() - t0) * 1000.0
        H, W = fr.bgr.shape[:2]
        out, ui = [], []
        for b in boxes:
            xyz = box_xyz(
                fr,
                (b.x0, b.y0, b.x1, b.y1),
                min_mm=self.scfg.min_depth_mm,
                max_mm=self.scfg.max_depth_mm,
            )
            out.append(
                SpatialDetection(
                    b.label, b.label_id, b.score, b.x0 / W, b.y0 / H, b.x1 / W, b.y1 / H, xyz
                )
            )
            ui.append(
                {
                    "label": b.label,
                    "score": round(b.score, 2),
                    "box": [b.x0 / W, b.y0 / H, b.x1 / W, b.y1 / H],
                    "z_m": None if xyz is None else round(xyz[2], 2),
                }
            )
        return out, ui

    def status(self) -> SourceStatus:
        cam = self.camera
        return SourceStatus(
            state=self.state,
            fps=round(self.fps, 1),
            frames=self.frames,
            reconnects=cam.reconnects if cam else 0,
            last_frame_age_s=None
            if cam is None or cam.latest is None
            else round(time.monotonic() - cam.latest.t, 2),
            usb_speed=None,
            device=cam.device if cam else None,
            error=self.error or (cam.error if cam else None),
        )

    def extra_status(self) -> dict:
        return {
            "detector_ms": round(self.det_ms, 1),
            "camera_fps": round(self.camera.fps, 1) if self.camera else None,
            "skipped_untrusted": self.skipped_motion,
            "robot": self.rover.status() if self.rover else None,
            "locus": self.locus.status() if self.locus else None,
        }


def make_rover_source(env: Mapping[str, str]) -> RoverDetectionSource:
    return RoverDetectionSource(RoverConfig.from_env(env), RoverSourceConfig.from_env(env))
