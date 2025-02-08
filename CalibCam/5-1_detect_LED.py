import cv2
import numpy as np
import os
import natsort
import pickle
from scipy.spatial.transform import Rotation as R
import tqdm

from lib.ArUco_utils import detect_markers, draw_markers, estimate_aruco_pose, PREDEFINED_DICT_4X4_50
from lib.camera_info import REALSENSE, AZURE_KINECT

def crop_ROI(rgb_dir, cam_K, cam_dist, physics_size, save_dir):

    rgb_files = natsort.natsorted(os.listdir(rgb_dir))

    rvec_ls, tvec_ls, obj_id_ls, corners_ls, obj_pt3d_ls = [], [], [], [], []
    for i, rgb_file in tqdm.tqdm(enumerate(rgb_files)):
        rgb_path = os.path.join(rgb_dir, rgb_file)
        img = cv2.imread(rgb_path)

        if i == 0:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            rvec, tvec, obj_id, corners, obj_pt3d = estimate_aruco_pose(gray, cam_K, cam_dist, physics_size, dict_type=PREDEFINED_DICT_4X4_50)
            if rvec is not None:
                if obj_id.shape[0] == 4:
                    rvec = rvec[:, 0]
                    tvec = tvec[:, 0]
                    obj_id = obj_id[:, 0]
                    corners = np.array(corners)[:, 0]
                    obj_pt3d = np.array(obj_pt3d)[:, 0]
                else:
                    raise ValueError("No enough markers detected")
                
            crop_size = (144, 80)
            dst_corners = np.array([
                [0, 0],
                [crop_size[0], 0],
                [crop_size[0], crop_size[1]],
                [0, crop_size[1]],
            ], dtype=np.float32)
            
            corners = corners[obj_id][[1, 2, 3, 0], [2, 3, 0, 1]]
            corners = corners.astype(np.float32)

            # viz corners
            # for i in range(corners.shape[0]):
            #     cv2.circle(img, (int(corners[i, 0]), int(corners[i, 1])), 5, (0, 0, 255), -1)
            # cv2.imshow("rgb", img)
            # cv2.waitKey(0)
            # exit()

        M = cv2.getPerspectiveTransform(corners, dst_corners)
        cropped_img = cv2.warpPerspective(img, M, crop_size)
        cv2.imshow("cropped", cropped_img)
        cv2.waitKey(1)
        cv2.imwrite(os.path.join(save_dir, rgb_file), cropped_img)


if __name__ == "__main__":
    rgb_dir = r"C:\JunZhou\project\data\device_k4a_0\calib_pressure_2\000050215012\2025-02-07_17-43-15.png"
    save_dir = r"C:\JunZhou\project\data\device_k4a_0\calib_pressure_2\000050215012\cropped_led"

    cam_K = AZURE_KINECT["000050215012"]["1080P"]["INTRINSIC"]
    cam_dist = AZURE_KINECT["000050215012"]["1080P"]["DISTORTION"]
    physics_size = 50

    os.makedirs(save_dir, exist_ok=True)
    crop_ROI(rgb_dir, cam_K, cam_dist, physics_size, save_dir)

