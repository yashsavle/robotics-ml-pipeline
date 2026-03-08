FROM ros:humble-ros-base

RUN apt-get update && apt-get install -y \
    python3-pip python3-venv git curl \
    ros-humble-rosbag2 ros-humble-rosbag2-storage-default-plugins \
    python3-colcon-common-extensions \
    ros-humble-rclpy \
    ros-humble-sensor-msgs \
    ros-humble-rosbag2-py \
    ros-humble-rosbag2-storage-default-plugins \
    ros-humble-cv-bridge \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir \
    numpy pandas pyarrow opencv-python \
    torch torchvision \
    mlflow matplotlib

WORKDIR /workspace
SHELL ["/bin/bash", "-c"]