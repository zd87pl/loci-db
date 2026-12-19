"""LOCUS bridge: turns what a robot sees, and where it is, into LOCUS memories.

    camera detections + robot pose  ->  REMEMBER / POSE / TAG on the LOCUS device

core.py has no ROS or camera dependency and is tested against the simulator. The adapters for the
OAK-D (oak_source.py) and ROS 2 (ros_node.py) are thin and import their libraries lazily.
"""
from .core import FRAME_MAP, FRAME_ODOM, Bridge, CameraMount, Detection, Outcome, Policy, Pose  # noqa: F401
from .link import PTMuxClient  # noqa: F401
