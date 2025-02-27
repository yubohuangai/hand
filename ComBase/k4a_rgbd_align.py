import os
import pyk4a
from pyk4a import Config, PyK4A
import cv2
from typing import Optional, Tuple
import numpy as np

from lib_device.camera_info import AZURE_KINECT
from lib_device.device_k4a import device_dict

device_id = 0   
serial = device_dict[device_id]
save_dir = r'./bundlesdf3'

rgb_save_dir = os.path.join(save_dir, f'{serial}', 'rgb')
depth_save_dir = os.path.join(save_dir, f'{serial}', 'depth')
intrinsic_save_dir = os.path.join(save_dir, f'{serial}', 'intrinsic.txt')

if not os.path.exists(rgb_save_dir):
    os.makedirs(rgb_save_dir)

if not os.path.exists(depth_save_dir):
    os.makedirs(depth_save_dir)




def colorize(
    image: np.ndarray,
    clipping_range: Tuple[Optional[int], Optional[int]] = (None, None),
    colormap: int = cv2.COLORMAP_HSV,
) -> np.ndarray:
    if clipping_range[0] or clipping_range[1]:
        img = image.clip(clipping_range[0], clipping_range[1])  # type: ignore
    else:
        img = image.copy()
    img[0,0] = clipping_range[0]
    img[0,1] = clipping_range[1]
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    img = cv2.applyColorMap(img, colormap)
    return img



k4a = PyK4A(
    Config(
        color_resolution=pyk4a.ColorResolution.RES_1080P,
        depth_mode=pyk4a.DepthMode.NFOV_UNBINNED,
        camera_fps=pyk4a.FPS.FPS_30,
    ),
    device_id=device_id,
)
k4a.start()

intrinsic = k4a.calibration.get_camera_matrix(pyk4a.calibration.CalibrationType.COLOR)
distortion = k4a.calibration.get_distortion_coefficients(pyk4a.calibration.CalibrationType.COLOR)

i = 0
while True:
        capture = k4a.get_capture()

        color = capture.color[..., :-1]
        aligned_depth = capture.transformed_depth

        color = cv2.undistort(color, intrinsic, distortion)
        aligned_depth = cv2.undistort(aligned_depth, intrinsic, distortion)

        cv2.imwrite(os.path.join(rgb_save_dir, f'{i:06d}.png'), color)
        cv2.imwrite(os.path.join(depth_save_dir, f'{i:06d}.png'), aligned_depth)

        cv2.imshow("rgb", color[::2, ::2])
        cv2.imshow("depth", colorize(aligned_depth[::2, ::2], (0, 5000)))

        i += 1
        print(i, end='\r')

        key = cv2.waitKey(10)

        if key == ord('q'): # press q to quit
            cv2.destroyAllWindows()
            break

k4a.stop()

with open(intrinsic_save_dir, 'w') as f:
    f.write(f'{intrinsic}')
