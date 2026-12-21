from setuptools import setup

package_name = "loci_ros2_memory"

setup(
    name=package_name,
    version="0.5.0",
    py_modules=["glue", "descriptor", "node", "demo"],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml", "README.md"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="LOCI contributors",
    maintainer_email="loci@example.com",
    description="ROS 2 node that stores odometry and camera observations in LOCI 4D memory.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "loci_memory_node = node:main",
            "loci_memory_demo = demo:main",
        ],
    },
)
