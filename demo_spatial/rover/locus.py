"""LOCUS on an ESP32-S3: the rover's on-device spatial memory, for answers in milliseconds.

LOCUS (``~/code/locus-fw``) turns an ESP32 into a Perception Tensor co-processor: records with a
position, time, label and a 128-value appearance embedding, Hilbert-indexed so that box and
"where did I last see it" queries take microseconds to a few milliseconds on the chip.  Its host
side (``host/pt_client.py`` + ``host/locus_bridge``) lives in that repository and is loaded from
``LOCI_ROVER_LOCUS_HOST`` at run time; deploy_rover.sh copies it to the Pi.

What this module does:

* finds the board by USB id (Espressif USB Serial/JTAG, ``303a:1001``) and reconnects after an
  unplug.  Opening the port resets the board and LOCUS keeps ordinary memories in RAM only, so
  every (re)connect refills it from LOCI's memory (the durable copy, mirrored to LOCI Cloud);
* feeds each camera frame's detections, the robot's map pose and RGB crops through the LOCUS
  bridge on a worker thread (never blocking the camera loop).  The device's NOVELTY score decides
  what is stored: a chair seen 500 times is one memory refreshed now and then;
* answers ``where(label)`` (newest sightings of a class) and ``around(pose)`` (box recall).

No stop zones are armed, so the device's pose watchdog never stops the car.
"""

from __future__ import annotations

import contextlib
import glob
import logging
import os
import queue
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .detector import COCO80

logger = logging.getLogger(__name__)


def find_locus_port() -> str | None:
    for p in sorted(glob.glob("/dev/serial/by-id/*Espressif*")):
        return os.path.realpath(p)
    return None


class _Locked:
    """Serialises every call on one ``PTClient``.  (``PTMuxClient`` multiplexes replies with a
    reader thread, but its ``remember_many`` then times out reading the same port: measured on
    the S3 2026-12-03.  Calls take 1-4 ms, so a lock costs nothing here.)"""

    def __init__(self, dev) -> None:
        self._dev = dev
        self._lock = threading.Lock()

    def __getattr__(self, name):
        attr = getattr(self._dev, name)
        if not callable(attr):
            return attr

        def call(*a, **kw):
            with self._lock:
                return attr(*a, **kw)

        return call


@dataclass
class LocusHit:
    label: str
    x_m: float
    y_m: float
    z_m: float
    t_ms: int
    novelty: int


class LocusMemory:
    def __init__(
        self,
        host_dir: str,
        *,
        port: str = "auto",
        cam_xyz_m: tuple[float, float, float] = (0.09, 0.0, 0.12),
        cam_pitch_deg: float = 0.0,
        min_conf: float = 0.45,
        backfill: Callable[[], list[tuple[str, tuple[float, float, float], int, float]]]
        | None = None,
    ) -> None:
        self.host_dir = host_dir
        self.port_cfg = port
        self.cam_xyz_m = cam_xyz_m
        self.cam_pitch_deg = cam_pitch_deg
        self.min_conf = min_conf
        self.backfill = backfill
        self.port: str | None = None
        self.dev: Any = None
        self.bridge: Any = None
        self._mod: dict[str, Any] = {}
        self.ok = False
        self.error: str | None = None
        self.connects = 0
        self.stored = 0
        self.seen = 0
        self.backfilled = 0
        self.last_query_ms: float | None = None
        self.capacity: int | None = None
        self._q: queue.Queue = queue.Queue(maxsize=2)
        self._need_refill = False
        self._refill_deadline = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        threading.Thread(target=self._run, name="locus", daemon=True).start()

    # -- connection ----------------------------------------------------------------------
    def _load(self) -> None:
        if self._mod:
            return
        if self.host_dir not in sys.path:
            sys.path.insert(0, self.host_dir)
        import locus_bridge  # noqa: PLC0415  (the LOCUS repo's host package)
        from locus_bridge.core import FRAME_MAP, Detection, Pose  # noqa: PLC0415
        from locus_bridge.embed import CropEmbedder, label_only  # noqa: PLC0415
        from pt_client import PTClient  # noqa: PLC0415

        self._mod = {
            "Bridge": locus_bridge.Bridge,
            "CameraMount": locus_bridge.CameraMount,
            "Policy": locus_bridge.Policy,
            "PTClient": PTClient,
            "Detection": Detection,
            "Pose": Pose,
            "FRAME_MAP": FRAME_MAP,
            "CropEmbedder": CropEmbedder,
            "label_only": label_only,
        }

    def _connect(self) -> bool:
        port = find_locus_port() if self.port_cfg == "auto" else self.port_cfg
        if not port:
            self.error = "no LOCUS board (Espressif 303a:1001) on USB"
            return False
        try:
            self._load()
            m = self._mod
            dev = _Locked(m["PTClient"].serial(port, timeout=2.0))
            x, y, z = self.cam_xyz_m
            import math  # noqa: PLC0415

            mount = m["CameraMount"](
                x_mm=x * 1000,
                y_mm=y * 1000,
                z_mm=z * 1000,
                pitch_rad=math.radians(self.cam_pitch_deg),
            )
            policy = m["Policy"](min_conf=self.min_conf, max_range_mm=4500.0, refresh_s=20.0)
            bridge = m["Bridge"](dev, mount=mount, policy=policy, embedder=m["CropEmbedder"]())
            st = dev.memory_stats()
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            logger.warning("LOCUS connect on %s failed: %s", port, self.error)
            return False
        with self._lock:
            self.dev, self.bridge, self.port = dev, bridge, port
            self.capacity = int(st.get("capacity", 0)) if isinstance(st, dict) else None
            self.ok, self.error = True, None
            self.connects += 1
        logger.info("LOCUS up on %s (capacity %s)", port, self.capacity)
        # LOCI may still be restoring its memory from disk: keep trying for a minute
        self._need_refill, self._refill_deadline = True, time.monotonic() + 60.0
        self._refill()
        return True

    def _refill(self) -> None:
        """LOCUS forgets ordinary memories on reset: put LOCI's current objects back."""
        if self.backfill is None:
            self._need_refill = False
            return
        try:
            items = self.backfill()
        except Exception as exc:
            logger.warning("LOCUS backfill source failed: %s", exc)
            return
        m = self._mod
        recs = []
        for label, (x, y, z), t_ms, conf in items:
            if label not in COCO80:
                continue
            lid = COCO80.index(label)
            pos = (int(round(x * 1000)), int(round(y * 1000)), int(round(z * 1000)))
            fields = {
                "frame_id": m["FRAME_MAP"],
                "label": lid,
                "conf": int(conf * 255),
                "salience": int(conf * 255),
            }
            recs.append((pos, int(t_ms) * 1_000_000, m["label_only"](lid), fields))
        if not recs:
            if time.monotonic() > self._refill_deadline:
                self._need_refill = False  # LOCI really is empty
            return
        try:
            self.dev.remember_many(recs)
            self._need_refill = False
            self.backfilled += len(recs)
            logger.info("LOCUS refilled with %d memories from LOCI", len(recs))
        except Exception as exc:
            logger.warning("LOCUS backfill failed: %s", exc)

    def _drop(self, exc: Exception) -> None:
        with self._lock:
            self.ok = False
            self.error = f"{type(exc).__name__}: {exc}"
            dev, self.dev, self.bridge = self.dev, None, None
        if dev is not None:
            try:
                dev.close()
            except Exception as e2:  # already gone
                logger.debug("LOCUS close: %s", e2)
        logger.warning("LOCUS link lost: %s", self.error)

    # -- write path ---------------------------------------------------------------------
    def observe(
        self, frame_bgr, detections, pose_xyyaw: tuple[float, float, float], t_ms: int
    ) -> None:
        """Queue one frame (latest wins). ``detections``: SpatialDetection with normalised boxes
        and ``xyz_cam_m`` in the OpenCV camera frame."""
        if not self.ok or not detections:
            return
        item = (frame_bgr, list(detections), pose_xyyaw, t_ms)
        try:
            self._q.put_nowait(item)
        except queue.Full:
            with contextlib.suppress(queue.Empty):
                self._q.get_nowait()  # drop the older frame: the newest one wins
            with contextlib.suppress(queue.Full):
                self._q.put_nowait(item)

    def _feed(self, item) -> None:
        frame, dets, (x, y, yaw), t_ms = item
        m = self._mod
        H, W = frame.shape[:2]
        out = []
        for d in dets:
            if d.xyz_cam_m is None or d.label not in COCO80:
                continue
            x0, y0 = int(d.xmin * W), int(d.ymin * H)
            x1, y1 = max(x0 + 1, int(d.xmax * W)), max(y0 + 1, int(d.ymax * H))
            crop = frame[y0:y1, x0:x1, ::-1]  # RGB
            out.append(
                m["Detection"](
                    label=COCO80.index(d.label),
                    conf=float(d.confidence),
                    cam_xyz_mm=tuple(v * 1000.0 for v in d.xyz_cam_m),
                    crop=crop,
                )
            )
        if not out:
            return
        pose = m["Pose"](
            x_mm=x * 1000,
            y_mm=y * 1000,
            yaw_rad=yaw,
            t_ns=t_ms * 1_000_000,
            frame_id=m["FRAME_MAP"],
        )
        res = self.bridge.observe(out, pose)
        self.seen += len(out)
        self.stored += sum(1 for r in res if r.stored)
        errs = [r.reason for r in res if r.reason.startswith("error")]
        if errs:
            raise RuntimeError(errs[0])

    def _run(self) -> None:
        while not self._stop.is_set():
            if not self.ok:
                if not self._connect():
                    time.sleep(2.0)
                continue
            if self._need_refill:
                self._refill()
            try:
                item = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._feed(item)
            except Exception as exc:
                self._drop(exc)

    # -- read path ----------------------------------------------------------------------
    def _hits(self, hits) -> list[LocusHit]:
        out = []
        for h in hits:
            lab = COCO80[h.label] if 0 <= h.label < len(COCO80) else f"class {h.label}"
            out.append(
                LocusHit(
                    lab,
                    h.pos[0] / 1000,
                    h.pos[1] / 1000,
                    h.pos[2] / 1000,
                    int(h.t_ns // 1_000_000),
                    h.novelty,
                )
            )
        return out

    def where(self, label: str, k: int = 3) -> list[LocusHit]:
        """Newest sightings of one class, straight from the device."""
        if not self.ok or label not in COCO80:
            return []
        t0 = time.perf_counter()
        try:
            hits = self.dev.where(None, label=COCO80.index(label), k=k)
        except Exception as exc:
            self._drop(exc)
            return []
        self.last_query_ms = (time.perf_counter() - t0) * 1000
        return self._hits(hits)

    def around(self, x: float, y: float, radius_m: float = 12.0, k: int = 32) -> list[LocusHit]:
        """Everything remembered within ``radius_m`` of a map point, newest first."""
        if not self.ok:
            return []
        r = int(radius_m * 1000)
        box = (
            (int(x * 1000) - r, int(y * 1000) - r, -500),
            (int(x * 1000) + r, int(y * 1000) + r, 2500),
        )
        t0 = time.perf_counter()
        try:
            hits = self.dev.recall(None, box=box, frame_id=self._mod["FRAME_MAP"], k=k)
        except Exception as exc:
            self._drop(exc)
            return []
        self.last_query_ms = (time.perf_counter() - t0) * 1000
        return sorted(self._hits(hits), key=lambda h: -h.t_ms)

    def status(self) -> dict:
        return {
            "ok": self.ok,
            "port": self.port,
            "error": self.error,
            "capacity": self.capacity,
            "connects": self.connects,
            "seen": self.seen,
            "stored": self.stored,
            "backfilled": self.backfilled,
            "last_query_ms": None if self.last_query_ms is None else round(self.last_query_ms, 2),
        }

    def close(self) -> None:
        self._stop.set()
        if self.dev is not None:
            try:
                self.dev.close()
            except Exception as exc:
                logger.debug("LOCUS close: %s", exc)
