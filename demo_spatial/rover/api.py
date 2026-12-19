"""HTTP routes for the rover demo page (``/rover``): live map, camera, teleop, map save."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from .source import RoverDetectionSource, room_to_map


class DriveRequest(BaseModel):
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0


class EstopRequest(BaseModel):
    on: bool = True


class AskRequest(BaseModel):
    text: str


def make_router(
    get_source: Callable[[], RoverDetectionSource | None],
    memory: Any,
    static_dir: str,
    ask: Callable[[str], dict] | None = None,
    *,
    run: Any = None,
    cloud_status: Callable[[], dict | None] | None = None,
    voice_status: Callable[[], dict | None] | None = None,
) -> APIRouter:
    r = APIRouter()
    token = os.environ.get("LOCI_ROVER_TOKEN", "").strip()

    def guard(request: Request) -> None:
        """Mutating routes need the page's ``X-Rover`` header (a cross-site form or ``fetch``
        cannot send it without a CORS preflight, which rover.env limits to the page's own
        origin) and, when ``LOCI_ROVER_TOKEN`` is set, the token the page got from
        ``/rover?token=...``.  Stop and e-stop-on never need either."""
        if request.headers.get("x-rover") != "1":
            raise HTTPException(status_code=403, detail="missing X-Rover header")
        if token and request.headers.get("x-rover-token", "") != token:
            raise HTTPException(status_code=403, detail="bad rover token")

    def src() -> RoverDetectionSource:
        s = get_source()
        if s is None or s.rover is None:
            raise HTTPException(status_code=503, detail="rover not running")
        return s

    @r.get("/rover")
    async def rover_page():
        p = os.path.join(static_dir, "rover.html")
        if not os.path.exists(p):
            raise HTTPException(status_code=404, detail="rover.html not found")
        return FileResponse(p, headers={"Cache-Control": "no-cache"})

    @r.get("/api/rover/status")
    async def status():
        s = get_source()
        if s is None:
            return {"running": False}
        st = s.status().to_dict()
        st.update(s.extra_status())
        st["running"] = s.rover is not None
        return st

    @r.get("/api/rover/frame.jpg")
    async def frame():
        s = get_source()
        if s is None or not s.latest_jpeg:
            raise HTTPException(status_code=404, detail="no frame yet")
        return Response(
            s.latest_jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"}
        )

    @r.get("/api/rover/map.png")
    async def map_png():
        png, _ = src().rover.slam.occupancy_png()
        return Response(png, media_type="image/png", headers={"Cache-Control": "no-store"})

    @r.get("/api/rover/scene")
    async def scene():
        try:
            return _scene()
        except HTTPException:
            raise
        except Exception as exc:  # surface the cause: the page polls this 5x a second
            import logging
            import traceback

            logging.getLogger(__name__).exception("scene failed")
            raise HTTPException(
                status_code=500,
                detail=f"{type(exc).__name__}: {exc} @ {traceback.format_exc(limit=-2)}",
            ) from exc

    def _cloud() -> dict | None:
        st = cloud_status() if cloud_status is not None else None
        if not st or not st.get("enabled"):
            return {"enabled": False}
        last = st.get("last_ok_ms") or 0
        local = len(getattr(memory, "_records", {}) or {})  # stored records, what the sync mirrors
        return {
            "enabled": True,
            "ok": bool(last) and time.time() * 1000 - last < 30_000 and not st.get("last_error"),
            "synced": int(st.get("pushed") or 0),
            "pending": max(0, local - int(st.get("pushed") or 0)),
            "space": st.get("space"),
            "url": st.get("url"),
            "error": st.get("last_error"),
        }

    def _scene():
        s = src()
        rv = s.rover
        _, meta = rv.slam.occupancy_png()
        x, y, th = rv.pose()
        scan = rv.lidar.latest
        pts: list[list[float]] = []
        if scan is not None:
            xy = scan.xy()[::3]
            c, sn = math.cos(th), math.sin(th)
            w = xy @ np.array([[c, -sn], [sn, c]]).T + (x, y)
            pts = np.round(w, 2).tolist()
        objs = []
        for o in memory.current_objects(None):
            d = o.to_dict()
            if d.get("frame") != "room" or d.get("x_m") is None:
                continue
            mx, my, mz = room_to_map((d["x_m"], d["y_m"], d["z_m"]))
            objs.append(
                {
                    "label": d["label"],
                    "x": round(mx, 2),
                    "y": round(my, 2),
                    "h": round(mz, 2),
                    "conf": d.get("confidence"),
                    "t": d.get("timestamp_ms"),
                    "seen": d.get("last_seen_time"),
                    "sightings": d.get("sightings") or d.get("count"),
                }
            )
        trail = list(rv.slam.trail)
        driven = float(
            sum(
                math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(trail, trail[1:], strict=False)
            )
        )
        return {
            "t": time.time(),
            "pose": {"x": x, "y": y, "yaw": th},
            "map": meta,
            "stats": {
                "frames": s.frames,
                "fps": round(s.fps, 1),
                "objects": len(objs),
                "sightings": int(getattr(memory, "observation_count", 0)),
                "area_m2": meta.get("area_m2", 0.0),
                "driven_m": round(driven, 1),
            },
            "cloud": _cloud(),
            "voice": voice_status() if voice_status is not None else None,
            "locus": s.locus.status() if getattr(s, "locus", None) is not None else None,
            "trail": [[round(a, 2), round(b, 2)] for a, b in trail[-800:]],
            "scan": pts,
            "boxes": s.latest_boxes,
            "objects": objs,
            "status": rv.status(),
            "detector_ms": round(s.det_ms, 1),
        }

    @r.post("/api/rover/ask", dependencies=[Depends(guard)])
    async def rover_ask(req: AskRequest):
        text = req.text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="empty question")
        if ask is None:
            raise HTTPException(status_code=503, detail="no answer engine")
        import asyncio

        out = await asyncio.to_thread(ask, text)
        out.setdefault(
            "labels", [x.get("label") for x in out.get("results", []) if isinstance(x, dict)]
        )
        return out

    @r.post("/api/rover/drive", dependencies=[Depends(guard)])
    async def drive(req: DriveRequest):
        s = src()
        s.rover.drive(req.vx, req.vy, req.wz, source="web")
        return {"ok": True, "estop": s.rover.chassis.estopped}

    @r.post("/api/rover/stop")
    async def stop():
        src().rover.stop()
        return {"ok": True}

    @r.post("/api/rover/estop")
    async def estop(req: EstopRequest, request: Request):
        if not req.on:
            guard(request)  # anyone may stop the car; only the page may release it
        s = src()
        s.rover.estop(req.on)
        return {"ok": True, "estop": s.rover.chassis.estopped}

    @r.post("/api/rover/beep", dependencies=[Depends(guard)])
    async def beep():
        src().rover.board.buzzer(1900, 0.08, 0.05, 2)
        return {"ok": True}

    @r.post("/api/rover/map/save", dependencies=[Depends(guard)])
    async def map_save():
        p = src().rover.save_map()
        if p is None:
            raise HTTPException(status_code=400, detail="LOCI_ROVER_MAP is not set")
        return {"ok": True, "path": p}

    @r.post("/api/rover/new-run", dependencies=[Depends(guard)])
    async def new_run():
        """Forget every sighting and start a fresh map at the robot's current spot."""
        s = src()
        s.rover.reset_map()
        import asyncio

        await asyncio.to_thread(memory.clear)
        if run is not None:
            run.reset()  # cloud answers only read sightings from here on
        s.rover.board.buzzer(2400, 0.06, 0.04, 3)
        return {"ok": True}

    return r
