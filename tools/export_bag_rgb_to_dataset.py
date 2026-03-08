import os  # File/folder operations
import argparse  # CLI parsing
from collections import Counter

import numpy as np  # Byte buffer -> array
import pandas as pd  # Dataframe -> parquet
import cv2  # Save PNG images

from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions  # rosbag2 python API
from rclpy.serialization import deserialize_message  # bytes -> ROS message
from rosidl_runtime_py.utilities import get_message  # get message class dynamically

from dataset_utils import create_dataset_info


def main():
    parser = argparse.ArgumentParser(description="Export /sim/rgb from a rosbag into PNG + Parquet dataset.")
    parser.add_argument("--bag", required=True, help="Path to rosbag folder (e.g., data/bags/run_rgb_01)")
    parser.add_argument("--out", default="data/dataset", help="Output dataset folder (default: data/dataset)")
    parser.add_argument("--topic", default="/sim/rgb", help="Topic to export (default: /sim/rgb)")
    parser.add_argument("--max_frames", type=int, default=0, help="Max frames to export (0 = no limit)")
    args = parser.parse_args()

    bag_path = args.bag  # Bag folder path
    out_dir = args.out  # Dataset output dir
    topic_name = args.topic  # Which topic to export
    max_frames = args.max_frames  # Optional cap

    # sanity-check input bag location before doing any work
    if not os.path.isdir(bag_path):
        raise FileNotFoundError(
            f"Rosbag path '{bag_path}' does not exist. "
            "Did you record it or specify the correct path?"
        )

    # Create output folders
    images_dir = os.path.join(out_dir, "images")  # Where PNGs go
    os.makedirs(images_dir, exist_ok=True)  # Create if missing

    # Open the rosbag2 reader
    reader = SequentialReader()  # Reads bag sequentially (fast + simple)
    storage_options = StorageOptions(uri=bag_path, storage_id="sqlite3")  # default rosbag2 storage
    converter_options = ConverterOptions(
        input_serialization_format="cdr",  # ROS 2 default serialization
        output_serialization_format="cdr"
    )
    reader.open(storage_options, converter_options)  # Open bag

    # Get topics + types so we can deserialize correctly
    topic_types = reader.get_all_topics_and_types()  # List of topics in bag
    type_map = {t.name: t.type for t in topic_types}  # Map: topic -> msg type string

    if topic_name not in type_map:
        raise ValueError(f"Topic {topic_name} not found in bag. Available: {list(type_map.keys())}")

    # Dynamically load the ROS message class for this topic
    msg_type_str = type_map[topic_name]  # Example: "sensor_msgs/msg/Image"
    msg_cls = get_message(msg_type_str)  # Actual Python message class

    rows = []  # Metadata rows to write into Parquet
    frame_idx = 0  # Output frame index

    # Read until no more messages
    while reader.has_next():
        topic, data, t_ns = reader.read_next()  # topic name, serialized bytes, timestamp (nanoseconds)

        # Skip other topics
        if topic != topic_name:
            continue

        # Convert serialized bytes into a ROS message object
        msg = deserialize_message(data, msg_cls)

        # We only support rgb8 here (because that's what rgb_pub publishes)
        if msg.encoding != "rgb8":
            raise ValueError(f"Unsupported encoding {msg.encoding}. Expected rgb8.")

        # Convert raw bytes -> numpy array (H, W, 3)
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)

        # Save PNG (OpenCV expects BGR)
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        filename = f"rgb_{frame_idx:06d}.png"
        file_path = os.path.join(images_dir, filename)
        cv2.imwrite(file_path, img_bgr)

        # Store metadata for this frame
        rows.append({
            "frame_idx": frame_idx,              # sequential index
            "t_ns": int(t_ns),                   # rosbag timestamp in nanoseconds
            "height": int(msg.height),           # image height
            "width": int(msg.width),             # image width
            "encoding": str(msg.encoding),       # image encoding
            "frame_id": str(msg.header.frame_id),# coordinate frame name
            "image_file": filename               # relative path to image
        })

        frame_idx += 1  # Increment index

        # Stop if max_frames requested
        if max_frames > 0 and frame_idx >= max_frames:
            break

    # Write metadata parquet
    meta_path = os.path.join(out_dir, "metadata.parquet")
    df = pd.DataFrame(rows)
    df.to_parquet(meta_path, index=False)

    # Generate dataset_info.json with export metadata
    label_dist = None
    if "label" in df.columns:
        label_dist = df["label"].value_counts().to_dict()
    
    dataset_info = create_dataset_info(
        output_dir=out_dir,
        bag_path=os.path.abspath(bag_path),
        num_frames=len(df),
        image_size=(int(df.iloc[0]["height"]), int(df.iloc[0]["width"])) if len(df) > 0 else None,
        label_distribution=label_dist,
        camera_info={"encoding": "rgb8", "topic": topic_name}
    )

    print(f"Export complete!")
    print(f"  Frames exported: {len(df)}")
    print(f"  Dataset info: {meta_path.replace('metadata.parquet', 'dataset_info.json')}")
    print(f"  Export time: {dataset_info['export_time']}")
    if label_dist:
        print(f"  Label distribution: {label_dist}")
    print(f"  Images folder : {images_dir}")
    print(f"  Metadata file : {meta_path}")


if __name__ == "__main__":
    main()