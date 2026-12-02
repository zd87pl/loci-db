"""Small 2D lidar SLAM for the rover: occupancy grid + correlative scan-to-map matching.

No ROS.  Each scan is matched against a likelihood field built from the current map, searched
around a motion prior (commanded velocity + gyro yaw), coarse-to-fine.  The map is updated
only after the robot has moved a little, which keeps a parked robot from smearing it.  No loop
closure: good for a room or an apartment loop at walking speed, which is the demo.

Frames: ``map`` is fixed at the pose where SLAM started, x forward, y left, z up (REP-103).
Pose is ``(x, y, yaw)`` of ``base_link`` in ``map``.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import cv2
import numpy as np

from .lidar import Scan


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class SlamConfig:
    resolution: float = 0.05  # m per cell
    size_m: float = 24.0  # square map, centred on the start pose
    max_range: float = 8.0
    min_range: float = 0.12  # ignore hits on the robot's own body
    sigma_m: float = 0.08  # likelihood-field width
    hit: float = 0.9  # log-odds increments
    miss: float = -0.35
    clamp: float = 6.0
    occ_threshold: float = 0.6  # below one hit (+0.9) so the first scan seeds the map
    search_xy_m: float = 0.25
    search_yaw_deg: float = 12.0
    update_dist_m: float = 0.08
    update_yaw_deg: float = 4.0
    min_points: int = 60
    laser_x_m: float = 0.0  # laser position on base_link
    laser_y_m: float = 0.0


class GridSlam:
    def __init__(self, cfg: SlamConfig | None = None) -> None:
        self.cfg = c = cfg or SlamConfig()
        self.n = int(round(c.size_m / c.resolution))
        self.origin = -c.size_m / 2.0  # world coord of cell (0, 0) corner, both axes
        self.logodds = np.zeros((self.n, self.n), np.float32)  # [row=y, col=x]
        self.field = np.zeros((self.n, self.n), np.float32)
        self.pose = np.zeros(3)  # x, y, yaw
        self._last_update_pose: np.ndarray | None = None
        self.scans = 0
        self.updates = 0
        self.last_score = 0.0
        self.last_quality = 0.0
        self.lost = False
        self.lock = threading.Lock()
        self.trail: list[tuple[float, float]] = []

    # -- geometry --------------------------------------------------------------------
    def _laser_points(self, scan: Scan) -> np.ndarray:
        c = self.cfg
        r = scan.ranges
        ok = np.isfinite(r) & (r > c.min_range) & (r < c.max_range)
        a = scan.angle_min + np.nonzero(ok)[0] * scan.angle_inc
        rr = r[ok]
        pts = np.stack([rr * np.cos(a) + c.laser_x_m, rr * np.sin(a) + c.laser_y_m], axis=1)
        return pts

    def world_to_cell(self, xy: np.ndarray) -> np.ndarray:
        return np.floor((xy - self.origin) / self.cfg.resolution).astype(np.int32)

    @staticmethod
    def _transform(pts: np.ndarray, pose: np.ndarray) -> np.ndarray:
        cy, sy = math.cos(pose[2]), math.sin(pose[2])
        R = np.array([[cy, -sy], [sy, cy]])
        return pts @ R.T + pose[:2]

    # -- scoring ---------------------------------------------------------------------
    def _rebuild_field(self) -> None:
        occ = (self.logodds > self.cfg.occ_threshold).astype(np.uint8)
        if not occ.any():
            self.field[:] = 0
            return
        d = cv2.distanceTransform(1 - occ, cv2.DIST_L2, 5) * self.cfg.resolution
        self.field = np.exp(-(d * d) / (2 * self.cfg.sigma_m**2)).astype(np.float32)

    def _score_many(self, pts: np.ndarray, poses: np.ndarray) -> np.ndarray:
        """Mean likelihood of ``pts`` (N,2 in base) for each of ``poses`` (M,3)."""
        res = self.cfg.resolution
        out = np.empty(len(poses), np.float32)
        # group by yaw so the rotation is computed once per yaw
        yaws = np.unique(poses[:, 2])
        for yaw in yaws:
            sel = np.nonzero(poses[:, 2] == yaw)[0]
            cy, sy = math.cos(yaw), math.sin(yaw)
            rp = pts @ np.array([[cy, -sy], [sy, cy]]).T  # (N,2)
            txy = poses[sel, :2]  # (K,2)
            w = rp[None, :, :] + txy[:, None, :]  # (K,N,2)
            ij = np.floor((w - self.origin) / res).astype(np.int32)
            inb = (
                (ij[..., 0] >= 0)
                & (ij[..., 0] < self.n)
                & (ij[..., 1] >= 0)
                & (ij[..., 1] < self.n)
            )
            ij = np.clip(ij, 0, self.n - 1)
            vals = self.field[ij[..., 1], ij[..., 0]] * inb
            out[sel] = vals.mean(axis=1)
        return out

    def _search(self, pts: np.ndarray, prior: np.ndarray) -> tuple[np.ndarray, float]:
        c = self.cfg
        best = prior.copy()
        best_s = -1.0
        # coarse -> fine: (xy half-width, xy step, yaw half-width, yaw step)
        stages = [
            (c.search_xy_m, 0.05, math.radians(c.search_yaw_deg), math.radians(2.0)),
            (0.05, 0.0125, math.radians(2.0), math.radians(0.5)),
            (0.0125, 0.005, math.radians(0.5), math.radians(0.25)),
        ]
        sub = pts if len(pts) <= 220 else pts[:: max(1, len(pts) // 220)]
        for hw, st, hy, sty in stages:
            xs = np.arange(-hw, hw + 1e-9, st)
            ys = np.arange(-hy, hy + 1e-9, sty)
            gx, gy, gt = np.meshgrid(xs, xs, ys, indexing="ij")
            cand = np.stack(
                [gx.ravel() + best[0], gy.ravel() + best[1], gt.ravel() + best[2]], axis=1
            )
            s = self._score_many(sub if hw > 0.02 else pts, cand)
            k = int(np.argmax(s))
            best, best_s = cand[k].copy(), float(s[k])
        best[2] = wrap(best[2])
        return best, best_s

    # -- map update ------------------------------------------------------------------
    def _integrate(self, pts_base: np.ndarray, pose: np.ndarray) -> None:
        c = self.cfg
        w = self._transform(pts_base, pose)
        hits = self.world_to_cell(w)
        lx, ly = self._transform(np.array([[c.laser_x_m, c.laser_y_m]]), pose)[0]
        o = self.world_to_cell(np.array([[lx, ly]]))[0]
        miss_img = np.zeros((self.n, self.n), np.uint8)
        for hx, hy in hits:
            cv2.line(miss_img, (int(o[0]), int(o[1])), (int(hx), int(hy)), 1, 1)
        self.logodds[miss_img > 0] += c.miss
        inb = (hits[:, 0] >= 0) & (hits[:, 0] < self.n) & (hits[:, 1] >= 0) & (hits[:, 1] < self.n)
        h = hits[inb]
        self.logodds[h[:, 1], h[:, 0]] += c.hit - c.miss  # undo the miss on the end cell
        np.clip(self.logodds, -c.clamp, c.clamp, out=self.logodds)
        self._rebuild_field()
        self.updates += 1

    # -- public ----------------------------------------------------------------------
    def process(self, scan: Scan, motion_delta: tuple[float, float, float]) -> np.ndarray:
        """``motion_delta`` = (dx, dy, dyaw) in the previous base frame since the last scan."""
        pts = self._laser_points(scan)
        with self.lock:
            dx, dy, dth = motion_delta
            cy, sy = math.cos(self.pose[2]), math.sin(self.pose[2])
            prior = np.array(
                [
                    self.pose[0] + cy * dx - sy * dy,
                    self.pose[1] + sy * dx + cy * dy,
                    wrap(self.pose[2] + dth),
                ]
            )
            self.scans += 1
            if len(pts) < self.cfg.min_points:
                self.pose = prior
                self.lost = True
                return self.pose.copy()
            if self.updates == 0:
                self.pose = prior
                self._integrate(pts, self.pose)
                self._last_update_pose = self.pose.copy()
                return self.pose.copy()
            est, s = self._search(pts, prior)
            prior_s = float(self._score_many(pts, prior[None, :])[0])
            self.last_score = s
            self.last_quality = s
            self.lost = s < 0.25
            # accept the match unless it is poor and barely better than the prior
            self.pose = est if (s >= 0.25 or s > prior_s + 0.05) else prior
            lu = self._last_update_pose
            moved = lu is None or (
                math.hypot(self.pose[0] - lu[0], self.pose[1] - lu[1]) > self.cfg.update_dist_m
                or abs(wrap(self.pose[2] - lu[2])) > math.radians(self.cfg.update_yaw_deg)
            )
            if moved and s >= 0.35:
                self._integrate(pts, self.pose)
                self._last_update_pose = self.pose.copy()
            if (
                not self.trail
                or math.hypot(self.pose[0] - self.trail[-1][0], self.pose[1] - self.trail[-1][1])
                > 0.05
            ):
                self.trail.append((float(self.pose[0]), float(self.pose[1])))
                del self.trail[:-4000]
            return self.pose.copy()

    def occupancy_png(self, crop: bool = True) -> tuple[bytes, dict]:
        """Map image (unknown transparent, free space slate, walls light blue), +x right, +y up.

        Returns PNG bytes and ``{"resolution", "x0", "y1", "w", "h", "area_m2"}``: the image's
        left edge is world ``x0``, its top edge world ``y1``, each pixel ``resolution`` metres.
        Cached until the map changes (the page polls the metadata several times a second).
        """
        key = (self.updates, crop)
        cached = getattr(self, "_png_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1], dict(cached[2])
        png, meta = self._render_png(crop)
        self._png_cache = (key, png, meta)
        return png, dict(meta)

    def _render_png(self, crop: bool) -> tuple[bytes, dict]:
        with self.lock:
            lo = self.logodds.copy()
        # BGRA
        img = np.zeros(lo.shape + (4,), np.uint8)
        free = lo < -0.5
        occ = lo > self.cfg.occ_threshold
        img[free] = (54, 42, 33, 255)  # #212a36
        img[occ] = (255, 214, 160, 255)  # #a0d6ff
        area_m2 = float(free.sum()) * self.cfg.resolution**2
        r0, r1, c0, c1 = 0, self.n, 0, self.n
        if crop:
            known = np.argwhere(np.abs(lo) > 0.5)
            if len(known):
                r0, c0 = np.maximum(known.min(axis=0) - 20, 0)
                r1, c1 = np.minimum(known.max(axis=0) + 21, self.n)
        sub = img[r0:r1, c0:c1]
        # rows are +y; flip so +y is up in the image, then the picture is x right, y up
        sub = np.flipud(sub)
        ok, png = cv2.imencode(".png", sub)
        meta = {
            "resolution": self.cfg.resolution,
            "x0": self.origin + c0 * self.cfg.resolution,  # world x of left edge
            "y1": self.origin + r1 * self.cfg.resolution,  # world y of top edge
            "w": int(c1 - c0),
            "h": int(r1 - r0),
            "area_m2": round(area_m2, 1),
        }
        return png.tobytes(), meta

    def save(self, path: str) -> None:
        import os

        with self.lock:
            lo, pose, trail = (
                self.logodds.copy(),
                self.pose.copy(),
                np.array(self.trail or [(0.0, 0.0)]),
            )
        tmp = path + ".tmp.npz"
        np.savez_compressed(
            tmp, logodds=lo, pose=pose, trail=trail, res=self.cfg.resolution, size=self.cfg.size_m
        )
        os.replace(tmp, path)

    def load(self, path: str) -> None:
        d = np.load(path)
        with self.lock:
            self.logodds = d["logodds"].astype(np.float32)
            self.pose = d["pose"].astype(float)
            if "trail" in d:
                self.trail = [tuple(map(float, p)) for p in d["trail"]]
            self._rebuild_field()
            self.updates = max(self.updates, 1)
            self._last_update_pose = self.pose.copy()
