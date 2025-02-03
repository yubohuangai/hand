import os
from tqdm import tqdm
import cv2
import numpy as np
import av
import pyk4a
from pyk4a import Config, PyK4A
from pyk4a.transformation import depth_image_to_color_camera

k4a = PyK4A(
    Config(
        color_resolution=pyk4a.ColorResolution.RES_1080P,
        depth_mode=pyk4a.DepthMode.NFOV_UNBINNED,
        camera_fps=pyk4a.FPS.FPS_30
        device_id=device_id,
    )
)