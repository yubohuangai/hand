import pickle
import os
import numpy as np
import torch
import roma
import tqdm
import cv2
import natsort
from scipy.spatial.transform import Rotation as R


from lib.rel_rt_transf import RelTransfRt

def viz_aruco(
    rgb_dir,
    cam_K,
    rvec_ls,
    tvec_ls,
    obj_id_ls,
    corners_ls,
    suffix,
):
    rgb_files = natsort.natsorted(os.listdir(rgb_dir))

    for i, rgb_file in tqdm.tqdm(enumerate(rgb_files)):
        rgb_path = os.path.join(rgb_dir, rgb_file)
        img = cv2.imread(rgb_path)

        rvec = rvec_ls[i]
        tvec = tvec_ls[i]
        obj_id = obj_id_ls[i]
        corners = corners_ls[i]

        if rvec is not None:
            for j in range(rvec.shape[0]):
                img = cv2.drawFrameAxes(img, cam_K, cam_dist, rvec[j], tvec[j], 30, thickness=1)

                for k in range(corners[j].shape[0]):
                    img = cv2.circle(img, (int(corners[j][k][0]), int(corners[j][k][1])), 7, (0, 0, 255), 1)
            
        
        # cv2.imshow("img", img)
        # cv2.waitKey(0)
        # exit()

        sp = rgb_file.split(".")
        name = sp[0] + "_" + suffix + "." + sp[1]
        cv2.imwrite(os.path.join(save_dir, name), img)

if __name__ == "__main__":
    detection_dir = "../../data/rs_calibration/aruco_pose_data.pkl"
    optimization_dir = "../../data/rs_calibration/result/epoch_16_calib_data.pkl"
    rgb_dir = "../../data/rs_calibration/rgb"
    save_dir = "../../data/rs_calibration/compare"
    os.makedirs(save_dir, exist_ok=True)


    from lib.camera_info import REALSENSE
    cam_K = REALSENSE["817412070379"]["1080P"]["INTRINSIC"]
    cam_dist = REALSENSE["817412070379"]["1080P"]["DISTORTION"]
    physics_size = 59.8

    with open(detection_dir, "rb") as f:
        data = pickle.load(f)

    rvec_ls = data["rvec_ls"]
    tvec_ls = data["tvec_ls"]
    obj_id_ls = data["obj_id_ls"]
    corners_ls = data["corners_ls"]
    obj_pts_ls = data["obj_pts_ls"]

    with open(optimization_dir, "rb") as f:
        data = pickle.load(f)

    op_rvec_ls = data["rvec_ls"]
    op_tvec_ls = data["tvec_ls"]
    op_aruco_rel_quat = data["aruco_rel_quat"]
    op_aruco_rel_trans = data["aruco_rel_trans"]

    corners_ls_new = []
    for i in range(len(rvec_ls)):
        if op_rvec_ls[i] is not None:
            o_pt3d = obj_pts_ls[i]
            frame_corners = []
            for j in range(len(op_rvec_ls[i])):
                rmat = R.from_rotvec(op_rvec_ls[i][j]).as_matrix()
                oj_pt3d_cam = o_pt3d @ rmat.T + op_tvec_ls[i][j]
                oj_pt2d = oj_pt3d_cam @ cam_K.T
                oj_pt2d = oj_pt2d[:, :2] / oj_pt2d[:, 2:3]

                print(i, oj_pt2d - corners_ls[i][j])
                frame_corners.append(oj_pt2d)
            corners_ls_new.append(frame_corners)
        else:
            corners_ls_new.append(None)

    viz_aruco(rgb_dir, cam_K, rvec_ls, tvec_ls, obj_id_ls, corners_ls, suffix="original")
    viz_aruco(rgb_dir, cam_K, op_rvec_ls, op_tvec_ls, obj_id_ls, corners_ls_new, suffix="optimized")

