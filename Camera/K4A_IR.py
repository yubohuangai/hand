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
    )
)

k4a.start()

while 1:
    capture = k4a.get_capture()
    if capture is not None:
        ir = capture.ir
        ir = ir ** (1 / 4)
        ir = ir / ir.max() * 255
        ir = ir.astype(np.uint8)

        print(ir.shape, ir.dtype, ir.min(), ir.max())

        cv2.imshow('img', ir)
        cv2.waitKey(1)
