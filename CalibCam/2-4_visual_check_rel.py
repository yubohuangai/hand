import pickle
import os
import numpy as np
import torch
import roma
import tqdm
import cv2
import natsort
from scipy.spatial.transform import Rotation as R
import open3d as o3d


from lib.rel_rt_transf import RelTransfRt

def viz_aruco(
    rgb_dir,
    cam_K,
    rvec_ls,
    tvec_ls,
    obj_id_ls,
    corners_ls,
    ind,
    suffix,
):
    rgb_files = natsort.natsorted(os.listdir(rgb_dir))

    rgb_path = os.path.join(rgb_dir, rgb_files[ind])
    img = cv2.imread(rgb_path)

    rvec = rvec_ls[ind]
    tvec = tvec_ls[ind]
    obj_id = obj_id_ls[ind]
    corners = corners_ls[ind]

    if rvec is not None:
        o3d_pts = []
        for j in range(rvec.shape[0]):
            o3d_pt3d = o3d.geometry.TriangleMesh.create_coordinate_frame(size=30, origin=[0, 0, 0])
            o3d_pt3d.rotate(R.from_rotvec(rvec[j]).as_matrix(), center=[0, 0, 0])
            o3d_pt3d.translate(tvec[j])
            o3d_pts.append(o3d_pt3d)
        
        o3d.visualization.draw_geometries(o3d_pts)
    
    # cv2.imshow("img", img)
    # cv2.waitKey(0)
    # exit()

def viz_rel(
        op_aruco_rel_quat,
        op_aruco_rel_trans,
):
    relTransfRT = RelTransfRt(op_aruco_rel_quat, op_aruco_rel_trans)
    o3d_pts = []
    for i in range(op_aruco_rel_quat.shape[0]+1):
        T_0i = relTransfRT.get_n2m_Rt(0, i)
        rvec = R.from_matrix(T_0i[:3, :3]).as_rotvec()
        tvec = T_0i[:3, 3]
        o3d_pt3d = o3d.geometry.TriangleMesh.create_coordinate_frame(size=30, origin=[0, 0, 0])
        o3d_pt3d.rotate(R.from_rotvec(rvec).as_matrix(), center=[0, 0, 0])
        o3d_pt3d.translate(tvec)
        o3d_pts.append(o3d_pt3d)
    o3d.visualization.draw_geometries(o3d_pts)


if __name__ == "__main__":
    detection_dir = "../../data/rs_calibration/aruco_pose_data.pkl"
    optimization_dir = "../../data/rs_calibration/result/epoch_350_calib_data.pkl"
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

    # print(op_aruco_rel_trans)
    # exit()

    # corners_ls_new = []
    # for i in range(len(rvec_ls)):
    #     if op_rvec_ls[i] is not None:
    #         o_pt3d = obj_pts_ls[i]
    #         frame_corners = []
    #         for j in range(len(op_rvec_ls[i])):
    #             rmat = R.from_rotvec(op_rvec_ls[i][j]).as_matrix()
    #             oj_pt3d_cam = o_pt3d @ rmat.T + op_tvec_ls[i][j]
    #             oj_pt2d = oj_pt3d_cam @ cam_K.T
    #             oj_pt2d = oj_pt2d[:, :2] / oj_pt2d[:, 2:3]

    #             frame_corners.append(oj_pt2d)
    #         corners_ls_new.append(frame_corners)
    #     else:
    #         corners_ls_new.append(None)

    # viz_aruco(rgb_dir, cam_K, rvec_ls, tvec_ls, obj_id_ls, corners_ls, ind=100, suffix="original")
    # viz_aruco(rgb_dir, cam_K, op_rvec_ls, op_tvec_ls, obj_id_ls, corners_ls, ind=100, suffix="optimized")

    viz_rel(op_aruco_rel_quat, op_aruco_rel_trans)

