import cv2
import numpy as np
import os
import natsort
import pickle
from scipy.spatial.transform import Rotation as R
import tqdm

from lib.ArUco_utils import detect_markers, draw_markers, estimate_aruco_pose
from lib.camera_info import REALSENSE

def detect_aruco(rgb_dir, cam_K, cam_dist, physics_size):

    rgb_files = natsort.natsorted(os.listdir(rgb_dir))

    rvec_ls, tvec_ls, obj_id_ls, corners_ls, obj_pt3d_ls = [], [], [], [], []
    for rgb_file in tqdm.tqdm(rgb_files):
        rgb_path = os.path.join(rgb_dir, rgb_file)
        img = cv2.imread(rgb_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        rvec, tvec, obj_id, corners, obj_pt3d = estimate_aruco_pose(gray, cam_K, cam_dist, physics_size)
        if rvec is not None:
            if obj_id.shape[0] > 8:
                rvec = rvec[:, 0]
                tvec = tvec[:, 0]
                obj_id = obj_id[:, 0]
                corners = np.array(corners)[:, 0]
                obj_pt3d = np.array(obj_pt3d)[:, 0]
            else:
                rvec = None
                tvec = None
                obj_id = None
                corners = None
                obj_pt3d = None

        # for i in range(rvec.shape[0]):
        #     img = cv2.drawFrameAxes(img, cam_K, cam_dist, rvec[i], tvec[i], physics_size/2)
        # cv2.imshow("rgb", img)
        # cv2.waitKey(0)
        # exit()

        rvec_ls.append(rvec)
        tvec_ls.append(tvec)
        obj_id_ls.append(obj_id)
        corners_ls.append(corners)
        obj_pt3d_ls.append(obj_pt3d)

    return rvec_ls, tvec_ls, obj_id_ls, corners_ls, obj_pt3d_ls


if __name__ == "__main__":
    rgb_dir = "../../data/rs_calibration/rgb"
    save_dir = "../../data/rs_calibration/aruco_pose_data.pkl"

    cam_K = REALSENSE["817412070379"]["1080P"]["INTRINSIC"]
    cam_dist = REALSENSE["817412070379"]["1080P"]["DISTORTION"]
    physics_size = 59.8
    rvec_ls, tvec_ls, obj_id_ls, corners_ls, obj_pts_ls = detect_aruco(rgb_dir, cam_K, cam_dist, physics_size)

    with open(save_dir, "wb") as f:
        pickle.dump(
            {
                "rvec_ls": rvec_ls,
                "tvec_ls": tvec_ls,
                "obj_id_ls": obj_id_ls,
                "corners_ls": corners_ls,
                "obj_pts_ls": obj_pts_ls,
            }, 
            f,
        )
