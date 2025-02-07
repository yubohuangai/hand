import pyk4a
import numpy as np
from pyk4a import PyK4A, connected_device_count


cnt = connected_device_count()
if not cnt:
    print("No devices available")
    exit()
print(f"Available devices: {cnt}")
for device_id in range(cnt):
    device = PyK4A(device_id=device_id)
    device.open()
    print(f"{device_id}: {device.serial}")
    device.close()

k4a = pyk4a.PyK4A(
    pyk4a.Config(
        color_resolution=pyk4a.ColorResolution.RES_720P,
        depth_mode=pyk4a.DepthMode.NFOV_UNBINNED,
        synchronized_images_only=False,
        camera_fps=pyk4a.FPS.FPS_30
    ),
)

k4a.start()

intrinsic = k4a.calibration.get_camera_matrix(pyk4a.calibration.CalibrationType.COLOR)
distortion = k4a.calibration.get_distortion_coefficients(pyk4a.calibration.CalibrationType.COLOR)



print(np.array2string(intrinsic, separator=', '))
print(np.array2string(distortion, separator=', '))

k4a.stop()

