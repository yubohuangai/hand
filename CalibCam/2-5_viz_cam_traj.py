import os
import numpy as np
import pickle
import natsort
from scipy.spatial.transform import Rotation as R
import open3d as o3d


from lib.rel_rt_transf import RelTransfRt


def average_quaternion_numpy(Q, weights=None):
    if weights is None:
        weights = np.ones(len(Q)) / len(Q)
    A = np.zeros((4, 4))
    weight_sum = np.sum(weights)

    oriented_Q = ((Q[:, 0:1] > 0).astype(float) - 0.5) * 2 * Q
    A = np.einsum('bi,bk->bik', oriented_Q, oriented_Q)
    A = np.sum(np.einsum('bij,b->bij', A, weights), axis=0)
    A /= weight_sum

    eigenvalues, eigenvectors = np.linalg.eigh(A)
    q_avg = eigenvectors[:, -1]
    if q_avg[0] < 0:
        return -q_avg
    return q_avg


# def average_quaternion_torch(Q, weights=None):
#     if weights is None:
#         weights = torch.ones(len(Q), device=Q.device) / len(Q)
#     A = torch.zeros((4, 4), device=Q.device)
#     weight_sum = torch.sum(weights)

#     oriented_Q = ((Q[:, 0:1] > 0).float() - 0.5) * 2 * Q
#     A = torch.einsum("bi,bk->bik", (oriented_Q, oriented_Q))
#     A = torch.sum(torch.einsum("bij,b->bij", (A, weights)), 0)
#     A /= weight_sum

#     q_avg = torch.linalg.eigh(A)[1][:, -1]
#     if q_avg[0] < 0:
#         return -q_avg
#     return q_avg


def viz_cam_traj(
    rgb_dir,
    cam_K,
    rvec_ls,
    tvec_ls,
    obj_id_ls,
    relTransfRT,
):
    rel_rvec_cam_4_avg_ls = []
    rel_tvec_cam_4_avg_ls = []
    for rvecs, tvecs, obj_id_ls in zip(rvec_ls, tvec_ls, obj_id_ls):
        if rvecs is not None:

            rvec_ls_i4 = []

            tvec_ls_i4 = []
            for rvec, tvec, obj_id in zip(rvecs, tvecs, obj_id_ls):
                rel_RT_i_4 = relTransfRT.get_n2m_Rt(obj_id, 6)

                rmat = R.from_rotvec(rvec).as_matrix()
                rt_i = np.concatenate([rmat, tvec[:, None]], axis=1)
                rt_i = np.concatenate([rt_i, np.array([[0, 0, 0, 1]])], axis=0)
                rt_i_4 = rt_i @ rel_RT_i_4
                rvec_i_4 = R.from_matrix(rt_i_4[:3, :3]).as_rotvec()


                tvec_i_4 = rt_i_4[:3, 3]

                rvec_ls_i4.append(rvec_i_4)
                tvec_ls_i4.append(tvec_i_4)

            # # viz reletive
            # o3d_pts = []
            # for rvec, tvec in zip(rvec_ls_i4, tvec_ls_i4):
            #     o3d_pt3d = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10, origin=[0, 0, 0])
            #     o3d_pt3d.rotate(R.from_rotvec(rvec).as_matrix(), center=[0, 0, 0])
            #     o3d_pt3d.translate(tvec)
            #     o3d_pts.append(o3d_pt3d)
            # o3d.visualization.draw_geometries(o3d_pts)
            # exit()

            rquat_ls_i4 = [R.from_rotvec(rvec).as_quat() for rvec in rvec_ls_i4]
            rquat_ls_i4 = np.array(rquat_ls_i4)
            rquat_ls_i4 = average_quaternion_numpy(rquat_ls_i4)
            rmat_4_avg = R.from_quat(rquat_ls_i4).as_matrix()
            tvec_4_avg = np.stack(tvec_ls_i4, axis=0).mean(axis=0)
            rt_4_avg = np.concatenate([rmat_4_avg, tvec_4_avg[:, None]], axis=1)
            rt_4_avg = np.concatenate([rt_4_avg, np.array([[0, 0, 0, 1]])], axis=0)
            rel_cam_4_avg = np.linalg.inv(rt_4_avg)
            rel_rvec_cam_4_avg = R.from_matrix(rel_cam_4_avg[:3, :3]).as_rotvec()
            rel_tvec_cam_4_avg = rel_cam_4_avg[:3, 3]

            rel_rvec_cam_4_avg_ls.append(rel_rvec_cam_4_avg)
            rel_tvec_cam_4_avg_ls.append(rel_tvec_cam_4_avg)

    o3d_pts = []
    base_pt3d = o3d.geometry.TriangleMesh.create_coordinate_frame(size=60, origin=[0, 0, 0])
    o3d_pts.append(base_pt3d)
    for rvec, tvec in zip(rel_rvec_cam_4_avg_ls, rel_tvec_cam_4_avg_ls):
        o3d_pt3d = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10, origin=[0, 0, 0])
        o3d_pt3d.rotate(R.from_rotvec(rvec).as_matrix(), center=[0, 0, 0])
        o3d_pt3d.translate(tvec)
        o3d_pts.append(o3d_pt3d)

    # with open("traj_3d.pkl", 'wb') as f:
    #     pickle.dump([rel_rvec_cam_4_avg_ls, rel_tvec_cam_4_avg_ls], f)
    o3d.visualization.draw_geometries(o3d_pts)


if __name__ == "__main__":

    detection_dir = "../../data/rs_calibration/aruco_pose_data.pkl"
    optimization_dir = "../../data/rs_calibration/result/epoch_450_calib_data.pkl"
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
    init_aruco_rel_quat = data["init_aruco_rel_quat"]
    init_aruco_rel_trans = data["init_aruco_rel_trans"]

    relTransfRT = RelTransfRt(op_aruco_rel_quat, op_aruco_rel_trans)
    init_relTransfRT = RelTransfRt(init_aruco_rel_quat, init_aruco_rel_trans)

    # viz_cam_traj(rgb_dir, cam_K, rvec_ls, tvec_ls, obj_id_ls, init_relTransfRT)
    viz_cam_traj(rgb_dir, cam_K, rvec_ls, tvec_ls, obj_id_ls, relTransfRT)
    



