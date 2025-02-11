import os
from tqdm import tqdm
import cv2
import numpy as np
import av
import time
import pyk4a
from pyk4a import Config, PyK4A
from pyk4a.transformation import depth_image_to_color_camera

from pyk4a import PyK4APlayback

from typing import Optional, Tuple

import cv2
import numpy as np

from pyk4a import ImageFormat


def convert_to_bgra_if_required(color_format: ImageFormat, color_image):
    # examples for all possible pyk4a.ColorFormats
    if color_format == ImageFormat.COLOR_MJPG:
        color_image = cv2.imdecode(color_image, cv2.IMREAD_COLOR)
    elif color_format == ImageFormat.COLOR_NV12:
        color_image = cv2.cvtColor(color_image, cv2.COLOR_YUV2BGRA_NV12)
        # this also works and it explains how the COLOR_NV12 color color_format is stored in memory
        # h, w = color_image.shape[0:2]
        # h = h // 3 * 2
        # luminance = color_image[:h]
        # chroma = color_image[h:, :w//2]
        # color_image = cv2.cvtColorTwoPlane(luminance, chroma, cv2.COLOR_YUV2BGRA_NV12)
    elif color_format == ImageFormat.COLOR_YUY2:
        color_image = cv2.cvtColor(color_image, cv2.COLOR_YUV2BGRA_YUY2)
    return color_image


def colorize(
    image: np.ndarray,
    clipping_range: Tuple[Optional[int], Optional[int]] = (None, None),
    colormap: int = cv2.COLORMAP_HSV,
) -> np.ndarray:
    if clipping_range[0] or clipping_range[1]:
        img = image.clip(clipping_range[0], clipping_range[1])  # type: ignore
    else:
        img = image.copy()
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    img = cv2.applyColorMap(img, colormap)
    return img


# k4a = PyK4APlayback(r"C:\JunZhou\project\data\device_k4a_0\xxx\000050215012\2025-02-10_18-11-32.mkv")
k4a = PyK4APlayback(r"C:\JunZhou\project\data\device_k4a_0\ccc\000619514412\2025-02-10_18-39-30.mkv")
k4a.open()

k4a.calibration

def align_depth_to_rgb(depth_img, calibration):
    aligned_depth = depth_image_to_color_camera(depth_img, calibration, True)
    return aligned_depth

i = 0
while 1:
    capture = k4a.get_next_capture()
    color = capture.color
    depth = capture.depth

    print(f'{i} : {color is None}')
    if color is not None:
        color = convert_to_bgra_if_required(k4a.configuration["color_format"], color)
        depth = align_depth_to_rgb(depth, k4a.calibration)
        cv2.imshow("color", color)
        cv2.imshow("depth", colorize(depth))
        cv2.waitKey(1)

