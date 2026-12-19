#!/usr/bin/env python3
"""The bridge against the simulator: a synthetic robot drives through a synthetic room.

Checks what the bridge is for: things end up remembered where they really are, a thing seen many
times is one memory, a thing that moved is found at its new place, a hazard becomes a pinned memory
with a stop zone that stops the robot and survives a restart, and the heartbeat is never held up by
a slow query or sent with a stale pose.
"""
import math
import os
import random
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from locus_bridge import Bridge, CameraMount, Policy, Pose, PTMuxClient  # noqa: E402
from locus_bridge.world import World, drive  # noqa: E402

SIM = os.path.join(HERE, "..", "sim", "build", "locus_sim")
LABEL = {"cup": 41, "chair": 56, "plant": 58, "laptop": 63, "stairs": 900}
ROOM = [(-3000, -3000), (3000, -3000), (3000, 3000), (-3000, 3000), (-3000, -3000)]     # a lap of a 6 m square


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


CLOCK = [1_700_000_000 * 10**9]                                # the robot's clock keeps running between laps


def lap(bridge, world, path=ROOM):
    frames = 0
    for pose in drive(path, t0_ns=CLOCK[0]):
        CLOCK[0] = pose.t_ns + 100_000_000
        bridge.update_pose(pose)
        bridge.observe(world.see(pose), pose)
        frames += 1
    return frames


def main():
    rnd = random.Random(2)
    journal = os.path.join(tempfile.mkdtemp(), "journal.bin")
    mount = CameraMount(x_mm=80, y_mm=-20, z_mm=250, yaw_rad=math.radians(-90), pitch_rad=math.radians(10))  # looks right, tipped down
    world = World(seed=3, mount=mount)
    for i in range(14):                                            # things along the walls, outside the lap
        side = i % 4
        along = rnd.uniform(-2500, 2500)
        x, y = [(along, -4200), (4200, along), (along, 4200), (-4200, along)][side]
        name = ["cup", "chair", "plant", "laptop"][i % 4]
        world.add(f"{name}{i}", LABEL[name], (x, y, rnd.uniform(200, 900)))
    policy = Policy(hazard_labels=frozenset({LABEL["stairs"]}), refresh_s=3600)

    dev = PTMuxClient.simulator(SIM, capacity=8192, journal=journal)
    events = []
    bridge = Bridge(dev, mount=mount, policy=policy, on_estop=events.append)

    # 1. Two laps: every thing is seen dozens of times, and remembered once, in the right place.
    frames = lap(bridge, world) + lap(bridge, world)
    st = bridge.stats
    assert st.errors == 0, st.last_error
    assert st.seen > 20 * len(world.things), st
    live = dev.memory_stats()["live"]
    assert len(world.things) <= live <= len(world.things) + 3, (live, st)
    worst = 0.0
    for t in world.things:
        box = (tuple(int(v) - 400 for v in t.pos_mm), tuple(int(v) + 400 for v in t.pos_mm))
        hits = dev.recall(t.emb, box=box, label=t.label, k=1)
        assert hits, f"{t.name} was not remembered near {t.pos_mm}"
        worst = max(worst, dist(hits[0].pos, t.pos_mm))
    assert worst < 120, worst
    print(f"ok  bridge: {frames} frames, {st.seen} detections of {len(world.things)} things -> {live} memories; "
          f"each is within {worst:.0f} mm of where the thing really is (camera turned 90 degrees, tipped 10)")

    # 2. A cup moves. After the next lap, "where is it" gives the new place first.
    cup = next(t for t in world.things if t.name.startswith("cup"))
    old = cup.pos_mm
    toward_middle = lambda v: v - 1500 if v > 0 else v + 1500      # noqa: E731  (stay where the camera passes)
    cup.pos_mm = (toward_middle(old[0]), old[1], old[2]) if abs(old[1]) > 4000 else (old[0], toward_middle(old[1]), old[2])
    lap(bridge, world)
    hit = bridge.where(cup.emb, label=cup.label)[0]            # best matches, newest first
    assert dist(hit.pos, cup.pos_mm) < 120, (hit.pos, cup.pos_mm)
    print(f"ok  bridge: a cup moved 1.5 m; 'where is it' now answers its new place ({dist(hit.pos, cup.pos_mm):.0f} mm off)")

    # 3. The heartbeat keeps its rhythm while other threads query, and replies never get mixed up.
    bridge.update_pose(Pose(0, 0, 0))
    bridge.start_heartbeat(rate_hz=200)
    wrong = []

    def asker(i):
        r = random.Random(i)
        for _ in range(300):
            t = r.choice(world.things[:14])
            box = (tuple(int(v) - 400 for v in t.pos_mm), tuple(int(v) + 400 for v in t.pos_mm))
            hits = dev.recall(t.emb, box=box, label=t.label, k=1)
            if not hits or dist(hits[0].pos, t.pos_mm) > 120:
                wrong.append(t.name)
            if dev.memory_stats()["capacity"] != 8192:
                wrong.append("stats")
    threads = [threading.Thread(target=asker, args=(i,)) for i in range(4)]
    p0 = bridge.stats.poses
    t0 = time.monotonic()
    for th in threads:
        th.start()
    for th in threads:
        bridge.update_pose(Pose(0, 0, 0))
        th.join()
    elapsed = time.monotonic() - t0
    sent = bridge.stats.poses - p0
    assert not wrong and bridge.stats.errors == 0, (wrong[:5], bridge.stats.last_error)
    assert sent >= 0.5 * 200 * elapsed, (sent, elapsed)
    print(f"ok  link: 4 threads made 2,400 calls while the heartbeat sent {sent} poses in {elapsed:.2f} s; every reply matched its request")

    # 4. A stale pose: the heartbeat is withheld, so the device's watchdog would stop the robot.
    time.sleep(bridge.policy.pose_stale_s + 0.15)
    p1, w1 = bridge.stats.poses, bridge.stats.heartbeats_withheld
    time.sleep(0.2)
    assert bridge.stats.poses == p1 and bridge.stats.heartbeats_withheld > w1
    bridge.stop_heartbeat()
    print("ok  heartbeat: withheld once the pose is older than 0.25 s (localisation lost -> the device stops the robot)")

    # 5. Stairs on the inside of the lap: a pinned memory with a stop zone, stored once.
    stairs = world.add("stairs", LABEL["stairs"], (3000, -1200, 0))
    lap(bridge, world, [(1500, -2500), (1500, 1000)])              # drive north past them; the camera looks right, at them
    ms = dev.memory_stats()
    assert bridge.stats.hazards == 1 and ms["pinned"] == 1 and ms["reflex_rules"] == 1, (bridge.stats, ms)
    assert not events and not bridge.estop
    for pose in drive([(1500, -1200), (3200, -1200)], step_mm=50):  # now drive at them
        if bridge.update_pose(pose):
            break
    assert bridge.estop and events == [True] and bridge.stats.estops == 1
    stop_at = dist((pose.x_mm, pose.y_mm, 0), stairs.pos_mm)
    assert 380 < stop_at < 620, stop_at
    print(f"ok  bridge: stairs seen from several frames -> one pinned memory and one stop zone; "
          f"driving at them, the device stopped the robot {stop_at:.0f} mm away")
    bridge.clear_estop()
    assert bridge.update_pose(Pose(0, 0, 0)) is False and events == [True, False]

    # 6. Restart on the same flash image: the hazard and its zone are still there.
    for _ in range(3):
        dev.memory_stats()                                         # let the simulator write what it owes
    assert dev.persist_status()["unsaved"] == 0
    dev.close()
    dev = PTMuxClient.simulator(SIM, capacity=8192, journal=journal)
    ps = dev.persist_status()
    assert (ps["restored_records"], ps["restored_rules"]) == (1, 1), ps
    bridge = Bridge(dev, mount=mount, policy=policy)
    assert bridge.update_pose(Pose(2900, -1200, 0)) is True
    bridge.clear_estop()
    bridge.update_pose(Pose(0, 0, 0))
    print("ok  bridge: after a restart the stairs and their stop zone are back, and still stop the robot")

    dev.persist_wipe()
    dev.close()
    print("bridge tests passed")


if __name__ == "__main__":
    main()
