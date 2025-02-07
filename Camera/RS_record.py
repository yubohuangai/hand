import pyrealsense2 as rs
import cv2
import av
import os
import numpy as np
import threading


save_dir = "../../data/rs_calibration"
rgb_save_dir = os.path.join(save_dir, "rgb")
depth_save_dir = os.path.join(save_dir, "depth")
os.makedirs(rgb_save_dir, exist_ok=True)
os.makedirs(depth_save_dir, exist_ok=True)

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 1920, 1080, rs.format.rgb8, 30)
config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
align = rs.align(rs.stream.color)
pipeline.start(config)

i = 0
while True:
    i += 1
    frames = pipeline.wait_for_frames()
    aligned_frames = align.process(frames)
    color_frame = aligned_frames.get_color_frame()
    depth_frame = aligned_frames.get_depth_frame()
    color_image = np.asanyarray(color_frame.get_data())
    depth_image = np.asanyarray(depth_frame.get_data())
    color_timestamp = color_frame.get_timestamp()
    depth_timestamp = depth_frame.get_timestamp()

    if i == 1:
        initial_color_timestamp = color_timestamp
        initial_depth_timestamp = depth_timestamp
    
    color_timestamp = color_timestamp - initial_color_timestamp
    depth_timestamp = depth_timestamp - initial_depth_timestamp
    print(color_timestamp, depth_timestamp)
    cv2.imshow("color", color_image)
    cv2.imshow("depth", depth_image)
    cv2.imwrite(os.path.join(rgb_save_dir, f"{i:06d}.png"), color_image[:, :, ::-1])
    cv2.imwrite(os.path.join(depth_save_dir, f"{i:06d}.png"), depth_image)
    cv2.waitKey(1)

pipeline.stop()
