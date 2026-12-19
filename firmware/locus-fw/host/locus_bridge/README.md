# LOCUS bridge

Turns what the robot sees, and where it is, into LOCUS memories.

```
OAK-D (detections, metres, camera frame) ─┐
                                          ├─> Bridge ──> REMEMBER / NOVELTY / TAG ──> LOCUS (ESP32-P4)
ROS 2 pose (map or odom) ── UDP ──────────┘      └────> POSE heartbeat, 25 Hz    ──> e-stop state back
```

| File | What it is | Tested |
|---|---|---|
| `core.py` | Camera-to-map geometry, what gets stored, hazards, heartbeat | simulator (`test_bridge.py`) |
| `link.py` | `PTMuxClient`: several threads share the link; replies matched by sequence number | simulator and device (`test_device_bridge.py`) |
| `embed.py` | 128-value appearance embedding from a crop, no model download | synthetic crops (`test_bridge_parts.py`) |
| `oak_adapter.py` | Converts the existing OAK-D source's detections | fake messages (`test_bridge_parts.py`) |
| `pose_udp.py` | Pose in, e-stop out, over UDP | loopback (`test_bridge_parts.py`) |
| `world.py` | Synthetic room, robot and camera for tests | |
| `ros_relay.py` | Runs inside the robot's ROS 2 container: sends the pose, zeroes velocity on e-stop | **not tested: no robot yet** |
| `run.py` | Entry point; `--sim` is a dry run with no hardware | dry run only; the robot path is **not tested** |

Try it with nothing connected:

```
cd sim && make && cd ../host && python3 -m locus_bridge.run --sim
```

## How it decides what to remember

1. Drop detections that are weak, have no depth, or are closer than 0.2 m or further than 6 m.
2. Place the detection in the map: camera frame -> robot base (the camera's mount) -> map (the pose).
3. Ask the device how surprising it is there (`NOVELTY`: against memories within 300 mm).
4. Store it if the surprise is 40 or more, or if that place has not been refreshed for 30 s.
5. A hazard label is stored with a negative valence, which pins it and writes it to flash, and gets
   a stop zone. It is stored once: later sightings within the zone's radius are ignored.

The heartbeat repeats the last pose 25 times a second. If no new pose arrives for 0.25 s it is
withheld on purpose, so the device's watchdog stops the robot.

Measured: 436 synthetic detections of 14 things became 14 memories, each within 37 mm of the
thing's true place (simulator). On the device, 40 whole-memory queries of 71 ms ran with a stop
zone armed while 122 heartbeats went through, with no false stop.

## Facts about the MentorPi A1 (from Hiwonder's MentorPi-ROS repository and docs, not from the car)

- ROS 2 Humble runs in a Docker container (Ubuntu 22.04, Python 3.10). The camera stack and this
  bridge run on the host, so they talk over UDP through `ros_relay.py`.
- `odom` is open loop: it integrates the commanded speed, not the wheels. Only the map pose
  (SLAM or AMCL running) reflects where the robot is. The bridge stores memories made on `odom`
  under a different frame id so the two never mix.
- The vendor driver has no e-stop or motor-enable input and no command timeout. `ros_relay.py`
  publishing zero velocity is a courtesy. The real stop is LOCUS's e-stop wire cutting motor power.
- A vendor udev rule links every `ttyACM*` device to `/dev/rrc`, the motor controller's name. The
  LOCUS board is also a `ttyACM` device. Open both by `/dev/serial/by-id/...`.

## Check these when the car arrives

1. `ros2 topic list -t` and `ros2 run tf2_tools view_frames`: do `map`, `odom`, `base_footprint`
   and `controller/cmd_vel` exist under those names? `ros_relay.py` takes them as parameters.
2. `docker inspect`: does the container share the host network? If not, set `bridge_host`.
3. `ls -l /dev/serial/by-id/` with both boards plugged in, and that `/dev/rrc` still points at the
   motor controller.
4. Camera y sign: hold something above the lens; its remembered height must go up. If it goes
   down, run with `--axes ruf`.
5. Measure the camera's position on the chassis and pass it as `--mount`.
6. Power: `vcgencmd get_throttled` with the LiDAR, both cameras and LOCUS attached.
7. With the wheels off the ground: does the motor controller stop when commands stop arriving?

## Known limits

- **Embeddings.** With the OAK-D source on loci-db's main branch there is no image on the host, so
  every thing of a class gets the same vector ("a cup", not "this cup"). The preview variant on
  `feat/oak-investor-demo` provides frames, and then `embed.py` separates colours and coarse shape
  (same red cup in dimmer light 0.99, blue cup 0.42, red chair 0.63, cosine). It does not tell two
  similar cups apart; a small network on the Pi is the upgrade.
- **Pose timing.** A detection is placed with the latest pose, not the pose at the frame's time. At
  10 frames a second and walking speed that is a few centimetres.
- **16 stop zones.** The device has 16 rule slots; a 17th hazard is stored and pinned without a zone.
- **depthai version.** The OAK-D pipeline was verified with depthai 3.11.0; the Pi's venv had 3.5.0.
