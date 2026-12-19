# LOCI rover: HiWonder MentorPi M1 on our own Pi card

The car drives (gamepad or the web page), maps the room with its lidar, detects objects with
its depth camera, and writes every sighting (what, where on the map, when) into LOCI. That
includes **LOCI Cloud**: every sighting is mirrored to the Cloudflare deployment
(`loci-cloud.zd-66b.workers.dev`, space `handheld-demo`, room `home`). You ask "what did you
see?" or "where is the chair?", and the answer is built from the sightings read back from
LOCI Cloud for the current run. The browser speaks it.

No HiWonder image and no ROS: the board, lidar and camera are driven directly from Python
(`demo_spatial/rover/`), and the rover is `LOCI_DETECTION_SOURCE=rover` inside the same
`demo_spatial` app the handheld uses, so consensus, dedup, persistence and question answering
are LOCI's own.

```
 MS200 lidar ──► lidar.py ─┐                                  ┌─► /rover page (map, camera, ask)
 RRC Lite IMU ─► rrc.py ───┼─► robot.py: odometry + slam.py ──┤
 gamepad/web ──► Chassis ──┘      pose(t)                     │
 HP60C RGB-D ──► camera.py ─► detector.py (YOLOv8n) ─► source.py: T_room_cam(t) ─► LOCI memory
                                                                     ▲
        CloudSync ──► LOCI Cloud (Cloudflare Worker + Durable Object) ──► answer.py: Claude
                        (local memory / LOCI wording when offline)
```

## Hardware facts (verified 2026-12-01)

| Part | How it shows up | Notes |
|---|---|---|
| RRC Lite board | `1a86:55d4` CH9102, `/dev/ttyACM0`, 1 Mbaud | HiWonder 0xAA55 protocol, CRC-8/MAXIM. Sends IMU (~48 Hz) and battery (~1 Hz). No wheel encoder feedback. No command watchdog, so the driver resends at 20 Hz and stops after 0.6 s of silence. |
| MS200 lidar | `1a86:7523` CH340, `/dev/ttyUSB0`, 230400 baud | 10 Hz, ~447 points/turn, 0° = forward on our mount. |
| HP60C depth camera | `3482:6723` UVC, `/dev/video0`, MJPG 640x642 | Composite frame: header + colour JPEG + 640x480 depth (1/16 mm, `rot90(d, 1)` on this unit). |
| Gamepad dongle | `2563:0526` "SHANWAN Android Gamepad" | Left stick drives and strafes, right stick turns. Start/Select toggles the e-stop. |
| Power | Pi on the board's USB-C PD port: 5 A at 5.15 V | **Not** on the Mac's USB-C: that is 3 A and the camera browns out. Charge the 2S pack. Under ~7.0 V is low. |

Motor check (wheels in the air, 2026-12-01): forward rolls all four forward. A left turn spins the
left side back and the right side forward.

## Run it

```bash
deploy/rover/deploy_rover.sh --install       # first time (env, rooms.json, user unit)
deploy/rover/deploy_rover.sh                 # later: copy code + restart
deploy/rover/set_api_key.sh                  # once: Claude answers (hidden prompt, stays on the Pi)
```

Open `http://loci-pi.local:8080` (or the Pi's IP, port 8080) in Chrome on the presenter's
laptop. The page opens straight on the rover view.

Both user units start at boot by themselves (linger is on for `ziggy`; verified with a
power cycle on 2026-12-01: back in ~25 s with the map, memory and cloud sync restored):
`loci-rover` on :8080 and the untouched `loci-handheld` on :8001. Logs go to the user journal,
which isn't readable over ssh here. The page's status chips and `/api/rover/status` show the
live state instead.

## Demo script (5 minutes)

1. **Before guests arrive:** charge the battery. Put the car at its "start point" and click
   **New run**. It beeps three times, and the map and memory are now empty. Stage 4-6 objects
   the detector knows well, spread around the room: chair, potted plant, bottle, cup,
   backpack, teddy bear, laptop, tv.
2. **Drive a slow loop** (gamepad, ≤ 0.3 m/s, turn gently). Pause briefly facing each staged
   object. The amber boxes on the camera view become amber diamonds on the map once LOCI has
   seen an object twice. The map fills in as you drive.
3. **Ask:** "What did you see?" · "Where is the backpack?" · "When did you last see the
   bottle?" · "What's near the chair?". The 🎙 button uses the browser's speech recognition,
   and the answer is spoken aloud. The objects it talks about pulse on the map.
4. **The memory moment:** move one object (put the bottle somewhere else), drive past it
   again, then ask "What changed?" and "Where is the bottle?".
5. **Persistence:** everything is on the Pi's SD card (`~/loci-rover/data`). Restart the
   service and ask again.

Answers come from Claude (`claude-opus-5-5`, effort low) reading only the sightings LOCI Cloud
holds for this run. The tags under each answer say how many sightings it used, whether they
came from LOCI Cloud, and which engine answered. If the cloud is unreachable the local memory
is used. Without an API key, LOCI's built-in wording answers. **New run** clears the local
memory and starts a new run clock. The cloud keeps older runs (the sync's delete breaker holds
those deletes), but answers only read the current run. For lower latency, set `LOCI_ROVER_LLM_MODEL=claude-haiku-5-5`
in `~/loci-rover/env`.

## LOCUS on the ESP32-S3: answers in milliseconds

The ESP32-S3-Zero running LOCUS (`~/code/locus-fw`, S3 build) is the rover's on-device memory.
Plug it **straight into the Pi**. On the unpowered USB hub it brown-out-reset every ~3 s.

- **Write path.** Every trusted camera frame goes through LOCUS's `locus_bridge`: the detections,
  the SLAM pose and RGB crops. The chip's NOVELTY score decides what's new, so a chair seen 70
  times is one memory, refreshed now and then. LOCUS keeps memories in RAM and opening its port
  resets it, so on every (re)connect the rover refills it from LOCI's memory, the durable copy
  that is mirrored to LOCI Cloud.
- **Read path.** "Where is the X", "when did you last see the X" and "what did you see" are
  answered from LOCUS with a template, relative to where the robot is now. Measured on the car
  (2026-12-03): **0.7–8 ms on the chip, 24–58 ms for the whole HTTP round trip**. The Claude
  path over LOCI Cloud takes 2.5–3.7 s. The page tags these answers "⚡ N ms on the chip".
  Everything else ("what changed?", open questions) still goes to Claude.
- **Link.** The plain `PTClient` behind a lock. `PTMuxClient`'s batch writes time out on the S3.
- **Off switch.** `LOCI_ROVER_LOCUS=off`, or `LOCI_ROVER_FAST=0` to keep LOCUS storing but
  answer everything with Claude.
- **Deploy.** `deploy_rover.sh` copies `~/code/locus-fw/host` to `~/locus/host` on the Pi (set
  `LOCUS_FW` if the repo is elsewhere). No stop zones are armed, so LOCUS's pose watchdog never
  stops the car.

## Knobs (`~/loci-rover/env`, see `rover.env`)

- `LOCI_ROVER_CLASSES`: what gets remembered. The default is household objects, without people.
- `LOCI_ROVER_CAM_XYZ` / `LOCI_ROVER_CAM_PITCH_DEG`: camera mount on base_link. Measure it.
- `LOCI_ROVER_LIDAR_YAW_DEG`: set it if the map rotates against the camera view.
- `LOCI_ROVER_MAX_VX` / `LOCI_ROVER_MAX_WZ`: speed caps. SLAM is happiest at ≤ 0.3 m/s and ≤ 1 rad/s.
- `LOCI_ROVER_MAX_TURN`: frames taken while turning faster than this are shown but not stored.

## If something is off

| Symptom | Fix |
|---|---|
| "map lost" pill, map smears | Drive slower and turn less. Avoid lifting the car. If the map is ruined, click **New run**. |
| Objects jump after you carry the car | Expected: SLAM can't see being carried. Click **New run** at the new spot. |
| Camera black / disconnects | Power: the Pi must be on the board's PD port. Check `vcgencmd get_throttled` (want `0x0`). |
| Wheels don't move | Check the e-stop (button or gamepad Start). Check the battery switch. |
| Answers say "engine: loci" | No key or no internet. Run `set_api_key.sh`, or rely on the offline wording. |
| "LOCI Cloud · N queued" chip | The Pi can't reach Cloudflare. Answers fall back to the local memory, and sync catches up once the network is back. |

Tests: `pytest tests/test_rover_slam.py` (lidar frames, RRC frames, SLAM on a simulated room).
