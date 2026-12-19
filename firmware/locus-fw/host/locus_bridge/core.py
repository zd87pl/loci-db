"""The bridge's logic, free of ROS and camera code.

Frames (millimetres):
  camera   as the OAK-D reports spatial detections with depthai v3: x right, y DOWN, z forward
           ("rdf", the OpenCV convention). CameraMount(axes="ruf") is for a source that reports y up.
  base     the robot (ROS REP-103): x forward, y left, z up
  map      the fixed world frame the robot localises in; LOCUS stores positions in it

A detection becomes a memory when it is new to that place: the device scores each observation
against the memories within 300 mm of it (NOVELTY) and the bridge stores it only when that score is
high enough, or when the place has not been refreshed for a while. So a cup seen 500 times is one
memory with a fresh timestamp now and then, and a cup that has moved is a new memory there.
"""
from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field


@dataclass
class Pose:
    """Where the robot's base is in the map."""
    x_mm: float
    y_mm: float
    yaw_rad: float
    z_mm: float = 0.0
    t_ns: int = 0
    frame_id: int = 0                 # FRAME_MAP or FRAME_ODOM: memories from the two are kept apart


FRAME_MAP = 0     # a lidar-corrected pose (SLAM or AMCL is running)
FRAME_ODOM = 1    # dead reckoning only; drifts, and on the MentorPi it integrates commanded speed


@dataclass
class Detection:
    label: int
    conf: float                       # 0..1
    cam_xyz_mm: tuple                 # in the camera frame
    emb: list | None = None           # 128 int8 values, or None to let the bridge's embedder make one
    crop: object = None               # whatever the embedder takes (an image crop)


@dataclass
class CameraMount:
    """Camera position on the robot, in the base frame, and how far it is turned and tipped."""
    x_mm: float = 0.0
    y_mm: float = 0.0
    z_mm: float = 0.0
    yaw_rad: float = 0.0              # positive = turned left
    pitch_rad: float = 0.0            # positive = tipped down
    axes: str = "rdf"                 # the ONE place the camera's y sign lives: "rdf" = y down, "ruf" = y up

    def to_base(self, cam_xyz_mm) -> tuple:
        cx, cy, cz = cam_xyz_mm
        if self.axes == "rdf":
            cy = -cy
        elif self.axes != "ruf":
            raise ValueError(f"unknown camera axes {self.axes!r}")
        fx, fy, fz = cz, -cx, cy                                  # camera right/up/forward -> forward, left, up
        cp, sp = math.cos(self.pitch_rad), math.sin(self.pitch_rad)
        fx, fz = fx * cp + fz * sp, -fx * sp + fz * cp            # tipped down by pitch
        cyaw, syaw = math.cos(self.yaw_rad), math.sin(self.yaw_rad)
        fx, fy = fx * cyaw - fy * syaw, fx * syaw + fy * cyaw
        return (fx + self.x_mm, fy + self.y_mm, fz + self.z_mm)


@dataclass
class Policy:
    min_conf: float = 0.5             # ignore weaker detections
    min_range_mm: float = 200.0       # depth is unreliable closer than this
    max_range_mm: float = 6000.0      # and further than this
    store_novelty: int = 40           # store when the device's surprise score (0..255) is at least this
    refresh_s: float = 30.0           # a familiar thing is re-stored this often, so its timestamp stays fresh
    cell_mm: int = 300                # "the same place" for the refresh timer
    hazard_labels: frozenset = frozenset()   # labels that are dangers: stored with negative valence (pinned, persisted)
    hazard_valence: int = -100
    hazard_stop_zone: bool = True     # and guarded by a stop zone
    hazard_radius_mm: int = 500
    pose_stale_s: float = 0.25        # the heartbeat stops if the pose is older than this (so the device stops the robot)


@dataclass
class Outcome:
    stored: bool
    reason: str                       # "novel", "refresh", "hazard", "familiar", "weak", "range", "error: ..."
    pos_mm: tuple = (0, 0, 0)
    novelty: int = 0
    id: int | None = None
    zone: int | None = None           # stop zone slot, for a hazard


def to_map(pose: Pose, base_xyz_mm) -> tuple:
    bx, by, bz = base_xyz_mm
    c, s = math.cos(pose.yaw_rad), math.sin(pose.yaw_rad)
    return (int(round(pose.x_mm + bx * c - by * s)), int(round(pose.y_mm + bx * s + by * c)), int(round(pose.z_mm + bz)))


def heading_u16(yaw_rad: float) -> int:
    return int(round((yaw_rad % (2 * math.pi)) / (2 * math.pi) * 65536)) & 0xFFFF


@dataclass
class Stats:
    seen: int = 0
    stored: int = 0
    hazards: int = 0
    skipped_familiar: int = 0
    skipped_weak: int = 0
    skipped_range: int = 0
    errors: int = 0
    poses: int = 0
    heartbeats_withheld: int = 0
    estops: int = 0
    last_error: str = ""
    extra: dict = field(default_factory=dict)


class Bridge:
    """dev: a PTMuxClient (or a PTClient if only one thread uses it)."""

    def __init__(self, dev, *, mount: CameraMount | None = None, policy: Policy | None = None, embedder=None,
                 on_estop=None, clock=time.time_ns):
        self.dev = dev
        self.mount = mount or CameraMount()
        self.policy = policy or Policy()
        self.embedder = embedder
        self.on_estop = on_estop          # called with True/False when the device's e-stop state changes
        self.clock = clock
        self.stats = Stats()
        self.estop = False
        self._pose: Pose | None = None
        self._pose_at = 0.0
        self._refresh: OrderedDict = OrderedDict()   # (label, cell) -> time last stored
        self._hazards: list = []                     # (label, pos, record id): a hazard is stored once
        self._lock = threading.Lock()
        self._hb: threading.Thread | None = None
        self._hb_stop = threading.Event()

    # ---- pose and heartbeat ----

    def update_pose(self, pose: Pose) -> bool:
        """Tell the device where the robot is. Returns True if the e-stop is asserted. Call this from
        the localisation callback; the heartbeat thread repeats the last pose in between."""
        with self._lock:
            self._pose = pose
            self._pose_at = time.monotonic()
        return self._send_pose(pose)

    def _send_pose(self, pose: Pose) -> bool:
        try:
            es = self.dev.pose((int(round(pose.x_mm)), int(round(pose.y_mm)), int(round(pose.z_mm))),
                               frame_id=pose.frame_id, heading=heading_u16(pose.yaw_rad), t_ns=pose.t_ns or self.clock())
        except Exception as e:                        # the link is down: nothing to report, the device will stop the robot
            self._error(e)
            return self.estop
        self.stats.poses += 1
        if es != self.estop:
            self.estop = es
            if es:
                self.stats.estops += 1
            if self.on_estop:
                self.on_estop(es)
        return es

    def start_heartbeat(self, rate_hz: float = 25.0):
        """Repeat the last pose so the device's 100 ms watchdog stays fed between localisation updates.
        If the pose goes stale (localisation died), the heartbeat is withheld on purpose: a robot that
        no longer knows where it is should be stopped by the device."""
        def run():
            period = 1.0 / rate_hz
            while not self._hb_stop.wait(period):
                with self._lock:
                    pose, age = self._pose, time.monotonic() - self._pose_at
                if pose is None:
                    continue
                if age > self.policy.pose_stale_s:
                    self.stats.heartbeats_withheld += 1
                    continue
                self._send_pose(pose)
        self._hb_stop.clear()
        self._hb = threading.Thread(target=run, name="locus-heartbeat", daemon=True)
        self._hb.start()

    def stop_heartbeat(self):
        self._hb_stop.set()
        if self._hb:
            self._hb.join(timeout=2.0)

    def clear_estop(self):
        self.dev.reflex_clear()

    # ---- observations ----

    def observe(self, detections, pose: Pose | None = None) -> list[Outcome]:
        """Turn one frame's detections into memories. pose: where the robot was when the frame was
        taken (defaults to the last pose given to update_pose)."""
        if pose is None:
            with self._lock:
                pose = self._pose
        if pose is None:
            return [Outcome(False, "error: no pose yet") for _ in detections]
        return [self._observe_one(d, pose) for d in detections]

    def _observe_one(self, d: Detection, pose: Pose) -> Outcome:
        p = self.policy
        self.stats.seen += 1
        if d.conf < p.min_conf:
            self.stats.skipped_weak += 1
            return Outcome(False, "weak")
        rng = math.sqrt(sum(float(v) * float(v) for v in d.cam_xyz_mm))
        if not (p.min_range_mm <= rng <= p.max_range_mm):
            self.stats.skipped_range += 1
            return Outcome(False, "range")
        pos = to_map(pose, self.mount.to_base(d.cam_xyz_mm))
        emb = d.emb
        if emb is None:
            if self.embedder is None:
                return self._fail("no embedding and no embedder", pos)
            emb = self.embedder(d)
        t_ns = pose.t_ns or self.clock()
        key = (d.label, pos[0] // p.cell_mm, pos[1] // p.cell_mm, pos[2] // p.cell_mm)
        hazard = d.label in p.hazard_labels
        try:
            if hazard:                                # already a pinned memory with its stop zone? (by distance: a
                for hl, hp, hid in self._hazards:     # noisy position can fall either side of any grid line)
                    if hl == d.label and all(abs(a - b) <= p.hazard_radius_mm for a, b in zip(hp, pos)):
                        self.stats.skipped_familiar += 1
                        return Outcome(False, "familiar", pos, 0, hid)
            novelty = self.dev.novelty(pos, emb, frame_id=pose.frame_id)
            now = time.monotonic()
            last = self._refresh.get(key)
            if novelty >= p.store_novelty:            # hazards too: after a restart the device still knows them
                reason = "hazard" if hazard else "novel"
            elif last is not None and now - last >= p.refresh_s:
                reason = "refresh"
            else:
                if last is None:                      # the device already knows it; start this place's refresh timer
                    self._touch(key, now)
                self.stats.skipped_familiar += 1
                return Outcome(False, "familiar", pos, novelty)
            conf = max(0, min(255, int(round(d.conf * 255))))
            rid, nov = self.dev.remember(pos, t_ns, emb, frame_id=pose.frame_id, heading=heading_u16(pose.yaw_rad),
                                         conf=conf, salience=conf, label=d.label,
                                         valence=p.hazard_valence if hazard else 0)
            self._touch(key, now)
            self.stats.stored += 1
            zone = None
            if hazard:
                self.stats.hazards += 1
                self._hazards.append((d.label, pos, rid))
                if p.hazard_stop_zone:
                    zone = self.dev.tag(rid, p.hazard_valence, pin=True, reflex=True, radius_mm=p.hazard_radius_mm)
            return Outcome(True, reason, pos, nov, rid, zone)
        except Exception as e:
            return self._fail(str(e), pos)

    def _touch(self, key, now):
        self._refresh[key] = now
        self._refresh.move_to_end(key)
        while len(self._refresh) > 20000:
            self._refresh.popitem(last=False)

    def _fail(self, msg, pos) -> Outcome:
        self._error(msg)
        return Outcome(False, f"error: {msg}", pos)

    def _error(self, e):
        self.stats.errors += 1
        self.stats.last_error = str(e)

    # ---- questions ----

    def where(self, emb, *, label=None, k=3):
        """Where did I last see this? Newest first. A whole-memory search: about 75-170 ms on the device."""
        return self.dev.where(emb, label=label, k=k)

    def nearby(self, pose: Pose, radius_mm=1500, *, label=None, k=16, height_mm=(-500, 2500)):
        """What do I remember around here?"""
        box = ((int(pose.x_mm - radius_mm), int(pose.y_mm - radius_mm), int(pose.z_mm + height_mm[0])),
               (int(pose.x_mm + radius_mm), int(pose.y_mm + radius_mm), int(pose.z_mm + height_mm[1])))
        return self.dev.recall(None, box=box, frame_id=pose.frame_id, label=label, k=k)
