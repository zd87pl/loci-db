# ROS 2 LOCI memory node

Subscribe to a robot pose and camera stream, store each observation as a 4D
`WorldState` in `LocalLociClient`, and query **recall** / **novelty**. The
pure-Python glue in [`glue.py`](glue.py) never imports `rclpy`, so unit tests
and the offline demo run without ROS 2.

This example is the implementation of
[issue #103](https://github.com/zd87pl/loci-db/issues/103).

## What it does

1. Reads pose from `nav_msgs/msg/Odometry` **or** tf2 (`map` / `odom` → `base_link`).
2. Reads `sensor_msgs/msg/Image` (`rgb8`, `bgr8`, `rgba8`, `bgra8`, `mono8`).
3. Embeds the frame with a deterministic offline descriptor by default
   (the 96-d NumPy descriptor from `examples/mujoco_benchmark/embeddings.py`).
   Optional `loci[vision]` encoders: `dinov2`, `siglip`, `onnx`.
4. Normalises `(x, y, z)` metres into `[0, 1]` against configurable map extents
   and keeps the raw metres in `metadata`.
5. Uses the message stamp as `timestamp_ms`.
6. Inserts with `LocalLociClient.insert`.
7. Scores novelty with `LocalLociClient.predict_and_retrieve(...)` →
   `PredictRetrieveResult.prediction_novelty` **before** the insert, then stores.
8. Answers recall with `query` / `query_scored`, including optional
   `spatial_bounds` and `time_window_ms`.

Out of scope: motor control, navigation, safety / e-stop.

## Offline demo (no ROS 2, no robot)

```bash
pip install -e .
python examples/ros2_node/demo.py
```

The demo walks a short synthetic trajectory, prints novelty (high on new views,
lower on the revisit), recalls the start view, and exercises the `rgb8` decoder.

## Live ROS 2 (Humble / Jazzy)

```bash
# terminal 1
python examples/ros2_node/node.py

# terminal 2 — synthetic topics, still no physical robot
python examples/ros2_node/demo.py --ros
```

Default topics:

| Direction | Topic | Type | Role |
| --- | --- | --- | --- |
| sub | `/odom` | `nav_msgs/Odometry` | pose in metres |
| sub | `/camera/image_raw` | `sensor_msgs/Image` | camera frame |
| pub | `/loci/novelty` | `std_msgs/Float32` | novelty of each stored observation |
| sub | `/loci/recall` | `std_msgs/String` | JSON recall request |
| pub | `/loci/recall_result` | `std_msgs/String` | JSON recall hits |
| sub | `/loci/novelty_query` | `std_msgs/String` | JSON on-demand novelty request |
| pub | `/loci/novelty_result` | `std_msgs/String` | JSON novelty result |

Recall request example:

```bash
ros2 topic pub --once /loci/recall std_msgs/msg/String \
  "{data: '{\"limit\": 3, \"scored\": true, \"time_window_ms\": [1700000000000, 1700000002000]}'}"
ros2 topic echo /loci/recall_result
```

Optional JSON fields: `vector`, `spatial_bounds`, `time_window_ms`, `limit`,
`scored`, `bounds_in_metres`. If `vector` is omitted, recall uses the latest
camera frame.

### Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `pose_source` | `odom` | `odom` or `tf` |
| `odom_topic` | `/odom` | odometry topic |
| `image_topic` | `/camera/image_raw` | camera topic |
| `map_frame` / `odom_frame` / `base_frame` | `map` / `odom` / `base_link` | tf2 frames |
| `encoder` | `offline` | `offline`, `dinov2`, `siglip`, `onnx` |
| `onnx_path` | `""` | required when `encoder:=onnx` |
| `map_x_min` … `map_z_max` | ±10 m, ±10 m, 0–3 m | normalisation extents |
| `scene_id` | `ros2` | `WorldState.scene_id` |
| `max_pose_age_ms` | `500` | drop images whose odometry stamp is stale |

tf2 pose:

```bash
python examples/ros2_node/node.py --ros-args -p pose_source:=tf
```

Vision encoder (downloads weights on first use):

```bash
pip install "loci-stdb[vision]"
python examples/ros2_node/node.py --ros-args -p encoder:=dinov2
```

## Optional ament_python overlay

The directory is also a minimal `ament_python` package named `loci_ros2_memory`.
From a colcon workspace that can see this folder:

```bash
colcon build --packages-select loci_ros2_memory
source install/setup.bash
ros2 run loci_ros2_memory loci_memory_node
```

`rclpy` stays a ROS dependency; the base `loci-stdb` install does not pull it in.

## Tests

```bash
pytest tests/test_ros2_node.py
ruff check examples/ros2_node tests/test_ros2_node.py
```
