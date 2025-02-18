import pyk4a
import numpy as np
from pyk4a import PyK4A, connected_device_count


cnt = connected_device_count()
if not cnt:
    print("No devices available")
    exit()
print(f"Available devices: {cnt}")

device_dt = {}
for device_id in range(cnt):
    device = PyK4A(device_id=device_id)
    device.open()
    device_dt[device_id] = device.serial
    device.close()


if __name__ == "__main__":
    device_id = 0

    k4a = pyk4a.PyK4A(
        pyk4a.Config(
            color_resolution=pyk4a.ColorResolution.RES_1080P,
            depth_mode=pyk4a.DepthMode.NFOV_UNBINNED,
            synchronized_images_only=False,
            camera_fps=pyk4a.FPS.FPS_30
        ),
        device_id = device_id
        
    )

    k4a.start()

    rgb_intrinsic = k4a.calibration.get_camera_matrix(pyk4a.calibration.CalibrationType.COLOR)
    rgb_distortion = k4a.calibration.get_distortion_coefficients(pyk4a.calibration.CalibrationType.COLOR)

    depth_intrinsic = k4a.calibration.get_camera_matrix(pyk4a.calibration.CalibrationType.DEPTH)
    depth_distortion = k4a.calibration.get_distortion_coefficients(pyk4a.calibration.CalibrationType.DEPTH)

    d2c_extrinsic_R, d2c_extrinsic_t = k4a.calibration.get_extrinsic_parameters(pyk4a.calibration.CalibrationType.DEPTH, pyk4a.calibration.CalibrationType.COLOR)
    d2c_extrinsic = np.eye(4)
    d2c_extrinsic[:3, :3] = d2c_extrinsic_R
    d2c_extrinsic[:3, 3] = d2c_extrinsic_t * 1000

    

    print("device serial: ")
    print(device_dt[device_id])

    print("RGB intrinsic: ")
    print(np.array2string(rgb_intrinsic, separator=', '))

    print("RGB distortion: ")
    print(np.array2string(rgb_distortion, separator=', '))

    print("Depth intrinsic: ")
    print(np.array2string(depth_intrinsic, separator=', '))

    print("Depth distortion: ")
    print(np.array2string(depth_distortion, separator=', '))

    print("d2c_extrinsic: ")
    print(np.array2string(d2c_extrinsic, separator=', '))


    k4a.stop()

