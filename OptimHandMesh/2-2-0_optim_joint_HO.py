import argparse
import torch
import numpy as np
import os
import pickle
import natsort
import roma
from manopth.manolayer import ManoLayer
import copy
import tqdm
import glob
import json
import cv2
import trimesh
from collections import defaultdict
from lib.mano_warper import MANO
from lib.viz_pcl import visualize_3d_data, visualize_mesh, visulize_o3d
from lib.avg_rot import average_quaternion_torch, average_quaternion_batch
from lib.camera_transf import CamTransfRt
from lib.camera_info import AZURE_KINECT, REALSENSE, SMART_PHONE
from lib.viz_img import draw_kpt2d
from lib.MV_trianglulation import triangulate_with_topK
from lib.render import RGBRenderer
# from lib_pressure.pressure import mano_to_pressure_anchor, MANO2PRESSURE_MAT
from lib_pressure.pressure2 import (
    vert_to_pressure_anchor, 
    batch_vert_to_pressure_anchor, 
    VERT2PRESSURE_INDEX, 
    VERT2PRESSURE_WEIGHT, 
    VERT2PRESSURE_WEIGHT_PTH
)

mano = MANO(
    data_dir="./mano_data/",
    model_path="./mano_data/",
    gender="neutral",
    num_hand_joints=15,
    mean_params="./mano_data/mano_mean_params.npz",
    create_body_pose=False,
)

mano_layer = ManoLayer(
    center_idx=0,
    ncomps=45,
    side='right',
    mano_root="./mano_data/",
    use_pca=False,
    root_rot_mode='axisang',
    joint_rot_mode='axisang',
)

mano_layer_pca = ManoLayer(
    center_idx=0,
    ncomps=25,
    side='right',
    mano_root="./mano_data/",
    use_pca=True,
    root_rot_mode='axisang',
    joint_rot_mode='axisang',
)
pca_mat = mano_layer_pca.th_selected_comps
face = mano_layer_pca.th_faces

f2v_dt = defaultdict(list)
for i, f in enumerate(face):
    for v in f:
        f2v_dt[v.item()].append(i)
max_v = 0
for k, v in f2v_dt.items():
    max_v = max(max_v, len(v))
f2v_idx = torch.ones((778, max_v), dtype=torch.int64) * -1
for k, v in f2v_dt.items():
    f2v_idx[k, :len(v)] = torch.tensor(v)


def align_pt3d_set(src_pt3d, tgt_pt3d):
    # Convert to torch tensors if not already
    src_pt3d = torch.as_tensor(src_pt3d, dtype=torch.float32)
    tgt_pt3d = torch.as_tensor(tgt_pt3d, dtype=torch.float32)

    # Center the point sets
    src_mean = src_pt3d.mean(dim=1, keepdim=True)  # (B, 1, 3)
    tgt_mean = tgt_pt3d.mean(dim=1, keepdim=True)  # (B, 1, 3)
    src_centered = src_pt3d - src_mean  # (B, n, 3)
    tgt_centered = tgt_pt3d - tgt_mean  # (B, n, 3)

    # Calculate scale
    src_scale = torch.norm(src_centered, dim=2).mean(dim=1)  # (B,)
    tgt_scale = torch.norm(tgt_centered, dim=2).mean(dim=1)  # (B,)
    scale = (tgt_scale / src_scale).unsqueeze(-1).unsqueeze(-1)  # (B, 1, 1)

    # Scale source points
    src_scaled = scale * src_centered

    # Compute rotation using SVD for each batch
    H = src_scaled.transpose(1, 2) @ tgt_centered  # (B, 3, 3)
    U, _, Vt = torch.linalg.svd(H)  # (B, 3, 3), (B, 3), (B, 3, 3)
    R = Vt.transpose(1, 2) @ U.transpose(1, 2)  # (B, 3, 3)

    # Handle reflection case
    det = torch.linalg.det(R)  # (B,)
    Vt_adj = Vt.clone()
    Vt_adj[det < 0, :, -1] *= -1
    R = Vt_adj.transpose(1, 2) @ U.transpose(1, 2)  # (B, 3, 3)

    # Calculate translation
    t = tgt_mean - (R @ (scale * src_mean.transpose(1, 2))).transpose(1, 2)  # (B, 1, 3)

    # Transform source points
    aligned_src = (scale * src_pt3d) @ R.transpose(1, 2) + t  # (B, n, 3)

    return aligned_src, R, t.squeeze(1), scale.squeeze(-1).squeeze(-1)


def load_camera_data(camera_dir):
    rgb_dir = os.path.join(camera_dir, 'rgb')
    timestamp_p = os.path.join(camera_dir, 'timestamp.txt')

    rgb_p_ls = natsort.natsorted(glob.glob(os.path.join(rgb_dir, '*.jpg')))
    timestamp_ls = np.loadtxt(timestamp_p)

    mmpose_score_ls = []
    wilor_kpt2d_ls = []
    cam_extr_ls = []
    obj_pose_ls = []
    mano_global_orient_ls = []
    mano_hand_pose_ls = []
    mano_betas_ls = []
    mano_transl_ls = []
    for i in range(len(rgb_p_ls)):
        mmpose_p = rgb_p_ls[i].replace('rgb', 'mmpose').replace('.jpg', '.json')
        wilor_p = rgb_p_ls[i].replace('rgb', 'wilor').replace('.jpg', '.json')
        cam_extr_p = rgb_p_ls[i].replace('rgb', 'cam_extrinsic').replace('.jpg', '.txt')


        if os.path.exists(mmpose_p) and os.path.exists(wilor_p) and os.path.exists(cam_extr_p):
            mmpose_data = json.load(open(mmpose_p))
            mmpose_score = np.array(mmpose_data['scores'])
            mmpose_score_ls.append(mmpose_score)

            wilor_data = json.load(open(wilor_p))
            wilor_kpt2d = np.array(wilor_data['kpts_2d'])
            wilor_kpt2d_ls.append(wilor_kpt2d)

            cam_extr = np.loadtxt(cam_extr_p)
            cam_extr_ls.append(cam_extr)

        else:
            mmpose_score_ls.append(np.zeros((21)))
            wilor_kpt2d_ls.append(np.zeros((21, 2)))
            cam_extr_ls.append(np.eye(4))
            if i > 0:
                print("*"*100)
                print(f"Camera {i} is missing data {rgb_p_ls[i]}")
        
        if "k4a_000050215012" in rgb_p_ls[i]:
            mano_p = rgb_p_ls[i].replace('rgb', 'pose_hand').replace('.jpg', '.json')
            obj_p = rgb_p_ls[i].replace('rgb', 'pose_obj').replace('.jpg', '.txt')

            if os.path.exists(mano_p) and os.path.exists(obj_p):
                mano_data = json.load(open(mano_p))
                mano_global_orient = np.array(mano_data['global_orient'])
                mano_hand_pose = np.array(mano_data['pose'])
                mano_betas = np.array(mano_data['betas'])
                mano_transl = np.array(mano_data['transl'])
                obj_pose = np.loadtxt(obj_p)
            elif i == 0:
                mano_global_orient = np.zeros((3,))
                mano_hand_pose = np.zeros((45))
                mano_betas = np.zeros((10,))
                mano_transl = np.zeros((3,))
                obj_pose = np.eye(4)
            else:
                raise ValueError(f"Mano or obj pose file does not exist: {mano_p} or {obj_p}")

        else:
            mano_global_orient = np.zeros((3,))
            mano_hand_pose = np.zeros((45))
            mano_betas = np.zeros((10,))
            mano_transl = np.zeros((3,))
            obj_pose = np.eye(4)

        mano_global_orient_ls.append(mano_global_orient)
        mano_hand_pose_ls.append(mano_hand_pose)
        mano_betas_ls.append(mano_betas)
        mano_transl_ls.append(mano_transl)
        obj_pose_ls.append(obj_pose)
                

    rgb_p_ls = np.array(rgb_p_ls)
    mmpose_score_ls = np.array(mmpose_score_ls)
    wilor_kpt2d_ls = np.array(wilor_kpt2d_ls)
    cam_extr_ls = np.array(cam_extr_ls)

    mano_global_orient_ls = np.array(mano_global_orient_ls)
    mano_hand_pose_ls = np.array(mano_hand_pose_ls)
    mano_betas_ls = np.array(mano_betas_ls)
    mano_transl_ls = np.array(mano_transl_ls)
    obj_pose_ls = np.array(obj_pose_ls)

    return (
        rgb_p_ls,
        mmpose_score_ls, 
        wilor_kpt2d_ls, 
        cam_extr_ls,
        timestamp_ls,
        mano_global_orient_ls,
        mano_hand_pose_ls,
        mano_betas_ls,
        mano_transl_ls,
        obj_pose_ls,
    )


def triangulate_k4a_timestamp(k4a_data_dt, other_data_dt):
    wilor_kpt2d_ls = []
    mmpose_score_ls = []
    cam_E_ls = []
    cam_K_ls = []
    for t in k4a_data_dt[0]["timestamp_ls"]:
        # find nearest timestamp in all camera data
        t_wilor_kpt2d_ls = []
        t_mmpose_score_ls = []
        t_cam_E_ls = []
        t_cam_K_ls = []
        for k, v in k4a_data_dt.items():
            idx = (torch.abs(v["timestamp_ls"] - t)).argmin()
            t_wilor_kpt2d_ls.append(v["wilor_kpt2d_ls"][idx])
            t_mmpose_score_ls.append(v["mmpose_score_ls"][idx])
            t_cam_E_ls.append(v["cam_E"][idx])
            t_cam_K_ls.append(v["cam_K"])

        for k, v in other_data_dt.items():
            idx = (torch.abs(v["timestamp_ls"] - t)).argmin()
            t_wilor_kpt2d_ls.append(v["wilor_kpt2d_ls"][idx])
            t_mmpose_score_ls.append(v["mmpose_score_ls"][idx])
            t_cam_E_ls.append(v["cam_E"][idx])
            t_cam_K_ls.append(v["cam_K"])

        t_wilor_kpt2d_ls = torch.stack(t_wilor_kpt2d_ls)
        t_mmpose_score_ls = torch.stack(t_mmpose_score_ls)
        t_cam_E_ls = torch.stack(t_cam_E_ls)
        t_cam_K_ls = torch.stack(t_cam_K_ls)
        wilor_kpt2d_ls.append(t_wilor_kpt2d_ls)
        mmpose_score_ls.append(t_mmpose_score_ls)
        cam_E_ls.append(t_cam_E_ls)
        cam_K_ls.append(t_cam_K_ls)

    wilor_kpt2d_ls = torch.stack(wilor_kpt2d_ls)
    mmpose_score_ls = torch.stack(mmpose_score_ls)
    cam_E_ls = torch.stack(cam_E_ls)
    cam_K_ls = torch.stack(cam_K_ls)

    # triangulate_with_topK
    pt3d_ls = []
    for i in tqdm.tqdm(range(wilor_kpt2d_ls.shape[0]), desc="Triangulating"):
        if i == 0:
            i_pt3d_ls = np.zeros((21, 3))
        else:
            i_wilor_kpt2d_ls = wilor_kpt2d_ls[i]
            i_mmpose_score_ls = mmpose_score_ls[i]
            i_cam_E_ls = cam_E_ls[i]
            i_cam_K_ls = cam_K_ls[i]

            i_wilor_kpt2d_ls = i_wilor_kpt2d_ls.cpu().numpy()
            i_mmpose_score_ls = i_mmpose_score_ls.cpu().numpy()
            i_cam_E_ls = i_cam_E_ls.cpu().numpy()
            i_cam_K_ls = i_cam_K_ls.cpu().numpy()

            i_pt3d_ls = []
            for j in range(21):
                good_score_thresh = 0.2
                good_mask = i_mmpose_score_ls[:, j] > good_score_thresh
                good_mask = np.arange(len(good_mask))[good_mask]

                # if less than 5 points, use the best 5 points
                if good_mask.sum() < 5:
                    good_mask = np.argsort(i_mmpose_score_ls[:, j])[-5:]

                j_wilor_kpt2d_ls = i_wilor_kpt2d_ls[good_mask, j][:, None]
                j_mmpose_score_ls = i_mmpose_score_ls[good_mask, j][:, None]
                j_cam_E_ls = i_cam_E_ls[good_mask]
                j_cam_K_ls = i_cam_K_ls[good_mask]

                topk = min(5, good_mask.sum())
                j_pt3d = triangulate_with_topK(j_cam_K_ls, j_cam_E_ls, j_wilor_kpt2d_ls, np.ones_like(j_mmpose_score_ls), topK=topk)
                i_pt3d_ls.append(j_pt3d)

            i_pt3d_ls = np.concatenate(i_pt3d_ls, axis=0)
        pt3d_ls.append(i_pt3d_ls)

    pt3d_ls = np.stack(pt3d_ls, axis=0)

    return pt3d_ls


def get_initial_mano(pt3d_ls, k4a_data_dt, other_data_dt, pre_mano_betas):
    mano_pose_coeffs_ls = []
    mano_betas_ls = []
    mano_transl_ls = []
    for i, t in enumerate(k4a_data_dt[0]["timestamp_ls"]):
        t_mano_global_orient_ls = []
        t_mano_pose_ls = []
        t_mano_betas_ls = []
        for k, v in k4a_data_dt.items():
            idx = (torch.abs(v["timestamp_ls"] - t)).argmin()
            t_mano_global_orient_ls.append(v["wilor_mano_global_orient_ls"][idx])
            t_mano_pose_ls.append(v["wilor_mano_hand_pose_ls"][idx])
            t_mano_betas_ls.append(v["wilor_mano_betas_ls"][idx])
            
        for k, v in other_data_dt.items():
            idx = (torch.abs(v["timestamp_ls"] - t)).argmin()
            t_mano_global_orient_ls.append(v["wilor_mano_global_orient_ls"][idx])
            t_mano_pose_ls.append(v["wilor_mano_hand_pose_ls"][idx])
            t_mano_betas_ls.append(v["wilor_mano_betas_ls"][idx])

        t_mano_global_orient_ls = torch.stack(t_mano_global_orient_ls, axis=0)
        t_mano_pose_ls = torch.stack(t_mano_pose_ls, axis=0)
        t_mano_betas_ls = torch.stack(t_mano_betas_ls, axis=0)
        t_mano_global_orient_ls = t_mano_global_orient_ls[:, None]
        

        t_pre_mano_betas = pre_mano_betas[None].repeat(t_mano_betas_ls.shape[0], 1)
        mano_out = mano(
            global_orient=t_mano_global_orient_ls,
            hand_pose=t_mano_pose_ls,
            # betas=t_mano_betas_ls,
            betas=t_pre_mano_betas,
        )
        t_joint_3d = mano_out.joints * 1000
        t_joint_3d, R, t, s = align_pt3d_set(t_joint_3d, pt3d_ls[i][None])

        t_best_idx = torch.norm(t_joint_3d - pt3d_ls[i][None], dim=-1).sum(dim=-1).argmin()

        t_mano_global_orient = t_mano_global_orient_ls[t_best_idx]
        t_mano_hand_pose = t_mano_pose_ls[t_best_idx]
        # t_mano_betas = t_mano_betas_ls[t_best_idx]
        t_mano_betas = t_pre_mano_betas[t_best_idx]
        R = R[t_best_idx]

        t_mano_global_orient = torch.einsum('ij,njk -> nik', R, t_mano_global_orient)

        t_mano_global_orient_vec = roma.rotmat_to_rotvec(t_mano_global_orient)
        t_mano_hand_pose_vec = roma.rotmat_to_rotvec(t_mano_hand_pose)

        th_pose_coeffs = torch.cat([t_mano_global_orient_vec, t_mano_hand_pose_vec], dim=-2).reshape(-1)
        th_betas = t_mano_betas

        mano_out = mano(
            global_orient=t_mano_global_orient[None],
            hand_pose=t_mano_hand_pose[None],
            betas=t_mano_betas[None],
        )
        t_joint_3d_mano = mano_out.joints * 1000
        transl = pt3d_ls[i] - t_joint_3d_mano[0]
        transl = transl[0] / 1000

        mano_pose_coeffs_ls.append(th_pose_coeffs)
        mano_betas_ls.append(t_mano_betas)
        mano_transl_ls.append(transl)


        # if i == 1:
        #     v, j = mano_layer(
        #         th_pose_coeffs=th_pose_coeffs[None],
        #         th_betas=th_betas[None],
        #         th_trans=transl[None],
        #     )

        #     print(t_joint_3d)

        #     print(pt3d_ls[i])
        #     print(t_joint_3d_mano)
        #     print(t_joint_3d.shape, pt3d_ls[i].shape)
        #     print(v.shape, j.shape)
        #     print(j[0])
        #     exit()
    
    mano_pose_coeffs_ls = torch.stack(mano_pose_coeffs_ls, axis=0)
    mano_betas_ls = torch.stack(mano_betas_ls, axis=0)
    mano_transl_ls = torch.stack(mano_transl_ls, axis=0)

    return mano_pose_coeffs_ls, mano_betas_ls, mano_transl_ls


def cal_hand_normal(v, face):
    """
    v: (B, V, 3)
    face: (F, 3)
    """
    v1 = v[:, face[:, 0]] # (B, F, 3)
    v2 = v[:, face[:, 1]] # (B, F, 3)
    v3 = v[:, face[:, 2]] # (B, F, 3)

    face_normal = torch.cross(v2 - v1, v3 - v1, dim=-1)
    face_normal = torch.nn.functional.normalize(face_normal, dim=-1) # (B, F, 3)
    face_normal = torch.cat([face_normal, torch.zeros_like(face_normal[:, :1])], dim=1)

    v_normal = face_normal[:, f2v_idx]
    v_normal = v_normal.sum(dim=-2)
    v_normal = torch.nn.functional.normalize(v_normal, dim=-1)
    return v_normal


def cal_h2o(v, hand_normal, o_pcd):
    """
    v: (B, V, 3)
    hand_normal: (B, V, 3)
    o_pcd: (B, V, 3)
    """
    
    def cal_h2o_single(v, hand_normal, o_pcd):
        """
        v: (V, 3)
        hand_normal: (V, 3)
        o_pcd: (N, 3)
        """
        o2h_vecs = o_pcd[:, None] - v[None] # (N, V, 3)
        o2h_dist = torch.norm(o2h_vecs, dim=-1) # (N, V)
        o2h_nn_idx = o2h_dist.argmin(dim=-1) # (N,)
        h2o_nn_idx = o2h_dist.argmin(dim=0) # (V,)


        o2h_vec = o2h_vecs[torch.arange(o2h_nn_idx.shape[0]), o2h_nn_idx] # (N, 3)
        h2o_vec = o2h_vecs.permute(1, 0, 2)[torch.arange(h2o_nn_idx.shape[0]), h2o_nn_idx] # (V, 3)
        
        o2h_normal = hand_normal[o2h_nn_idx]

        penetration = torch.sum(o2h_vec * o2h_normal, dim=-1)

        return penetration, o2h_vec, h2o_vec

    all_penetration = []
    all_o2h_vec = []
    all_h2o_vec = []
    for i in range(v.shape[0]):
        penetration, o2h_vec, h2o_vec = cal_h2o_single(v[i], hand_normal[i], o_pcd[i])
        all_penetration.append(penetration)
        all_o2h_vec.append(o2h_vec)
        all_h2o_vec.append(h2o_vec)
    all_penetration = torch.stack(all_penetration, dim=0)
    all_o2h_vec = torch.stack(all_o2h_vec, dim=0)
    all_h2o_vec = torch.stack(all_h2o_vec, dim=0)
    return all_penetration, all_o2h_vec, all_h2o_vec


def load_pressure_data(pressure_dir):
    pressure_data = np.loadtxt(os.path.join(pressure_dir, "pressure.txt"))
    pressure_timestamp = np.loadtxt(os.path.join(pressure_dir, "timestamp.txt"))
    pressure_timestamp = pressure_timestamp.astype(np.float32)
    pressure_data = pressure_data.astype(np.int32)
    return pressure_timestamp, pressure_data


def run_optim_mano(
    k4a_data_dt,
    other_data_dt,
    pressure_data_dt,
    obj_pcd,
    device,
    obj_v,
    obj_f,
    op_step=500,
):
    pca_mat_device = pca_mat.clone().to(device)

    h2p_diff = k4a_data_dt[0]["timestamp_ls"][:, None] - pressure_data_dt["timestamp_ls"][None, :]
    h2p_nn_idx = torch.abs(h2p_diff).argmin(dim=-1)
    k4a_pressure = pressure_data_dt["pressure_ls"][h2p_nn_idx]
    k4a_pressure_timestamp = pressure_data_dt["timestamp_ls"][h2p_nn_idx]

    init_mano_global_orient = k4a_data_dt[0]["mano_global_orient"]
    init_mano_pose = k4a_data_dt[0]["mano_hand_pose"]
    init_mano_betas = k4a_data_dt[0]["mano_betas"]
    init_mano_transl = k4a_data_dt[0]["mano_transl"]
    obj_pose = k4a_data_dt[0]["obj_pose"]

    init_mano_pose_pca = torch.einsum('bi,ij->bj', init_mano_pose, pca_mat_device.T)
    init_mano_pose_pca = torch.einsum('bj,jk->bk', init_mano_pose_pca, torch.linalg.inv(pca_mat_device@pca_mat_device.T))

    op_global_orient = init_mano_global_orient.requires_grad_(True)
    op_pose_pca = init_mano_pose_pca.requires_grad_(True)
    op_transl = init_mano_transl.requires_grad_(True)

    weight = [torch.zeros_like(other_data_dt[n]["j_weight"]).requires_grad_(True) for n in other_data_dt]
    
    # optimizer = torch.optim.Adam(
    #     [
    #         # {"params": op_global_orient, "lr": 0.003},
    #         {"params": op_pose_pca, "lr": 0.003},
    #         # {"params": op_transl, "lr": 0.0003},
    #         {"params": weight, "lr": 0.0001},
    #     ],
    #     lr=0.001,
    # )
    optimizer = torch.optim.Adam(
        [
            # {"params": op_global_orient, "lr": 0.01},
            {"params": op_pose_pca, "lr": 0.01},
            # {"params": op_transl, "lr": 0.001},
            {"params": weight, "lr": 0.0003},
        ],
        lr=0.001,
    )


    log_step_num = 299
    log_iter_num = 100
    rgb_p_ls = k4a_data_dt[0]["rgb_p_ls"]
    log_src_img_ls = [[] for _ in range(len(k4a_data_dt)+len(other_data_dt))]
    for n in k4a_data_dt:
        for m in range(0, len(rgb_p_ls), log_step_num):
            rgb = (cv2.imread(k4a_data_dt[n]["rgb_p_ls"][m]) * 0.5).astype(np.uint8)
            log_src_img_ls[n].append(rgb)
    
    base_timestamp = k4a_data_dt[0]["timestamp_ls"]
    for n in other_data_dt:
        for m in range(0, len(rgb_p_ls), log_step_num):
            m_base_time = base_timestamp[m]
            nearest_idx = (torch.abs(other_data_dt[n]["timestamp_ls"] - m_base_time)).argmin()
            rgb = (cv2.imread(other_data_dt[n]["rgb_p_ls"][nearest_idx]) * 0.5).astype(np.uint8)
            log_src_img_ls[n+len(k4a_data_dt)].append(rgb)
    log_src_img_ls = np.array(log_src_img_ls)

    for i in range(op_step):
        if i % log_iter_num == 0:
            log_img_ls = log_src_img_ls.copy()

        pose = torch.cat([op_global_orient, op_pose_pca], dim=-1)
        v, j = mano_layer_pca(
            th_pose_coeffs=pose,
            th_betas=init_mano_betas,
            th_trans=op_transl,
        )
        o_pcd = torch.einsum('fij,nj->fni', obj_pose[:, :3, :3], obj_pcd) + obj_pose[:, :3, 3][:, None]
        o_v = torch.einsum('fij,nj->fni', obj_pose[:, :3, :3], obj_v) + obj_pose[:, :3, 3][:, None]


        loss_dt = {}
        # region [physics]
        ## penetration
        hand_normal = cal_hand_normal(v, face)
        penetration, o2h_vec, h2o_vec = cal_h2o(v, hand_normal, o_pcd)
        penetration = torch.relu(-penetration)
        pene_mask = penetration > 0
        penetration = penetration * pene_mask
        penetration = penetration ** 2
        penetration_valid = penetration[pene_mask]
        loss_penetration = torch.mean(penetration)
        loss_dt["loss_penetration"] = loss_penetration

        ## non-contact
        p_act_mask = k4a_pressure > 30
        anchor, direction = batch_vert_to_pressure_anchor(v)
        a2o_vec = h2o_vec[:, VERT2PRESSURE_INDEX] * VERT2PRESSURE_WEIGHT_PTH[None, :, :, None].to(h2o_vec.device)
        a2o_vec = a2o_vec.sum(dim=-2)
        a2o_dist = torch.abs(torch.sum(a2o_vec * direction, dim=-1))

        dist_mask1 = a2o_dist < 10
        dist_mask2 = a2o_dist > 0
        mask = p_act_mask & dist_mask1 & dist_mask2
        a2o_dist = a2o_dist * mask
        a2o_dist_valid = a2o_dist[mask]
        loss_a2o_dist = torch.mean(a2o_dist)
        loss_dt["loss_anchor2o"] = loss_a2o_dist
        # endregion

        # save_dt = {
        #     'hand': anchor[0].clone().detach().cpu().numpy(),
        #     'hand_normal': direction[0].clone().detach().cpu().numpy(),
        #     'obj': o_pcd[0].clone().detach().cpu().numpy(),
        #     'a2o_dist': a2o_dist[0].clone().detach().cpu().numpy(),
        # }
        # with open("tmp.pkl", "wb") as f:
        #     pickle.dump(save_dt, f)
        # exit()


        loss_kpt2d_ls = []
        loss_time_ls = []
        j_proj_k4a_ls = []
        for n in k4a_data_dt:
            n_j_cam_k4a = torch.einsum('fij,fnj->fni', k4a_data_dt[n]["cam_E"][:, :3, :3], j) + k4a_data_dt[n]["cam_E"][:, :3, 3][:, None]
            n_j_proj_k4a = torch.einsum('ij,fnj->fni', k4a_data_dt[n]["cam_K"], n_j_cam_k4a)
            n_j_proj_k4a = n_j_proj_k4a / n_j_proj_k4a[:, :, 2:]
            n_j_proj_k4a = n_j_proj_k4a[:, :, :2]
            j_proj_k4a_ls.append(n_j_proj_k4a)
            k4a_data_dt[n]["proj_kpt2d_ls"] = n_j_proj_k4a

            n_v_cam_k4a = torch.einsum('fij,fnj->fni', k4a_data_dt[n]["cam_E"][:, :3, :3], v) + k4a_data_dt[n]["cam_E"][:, :3, 3][:, None]
            k4a_data_dt[n]["cam_v_ls"] = n_v_cam_k4a
            # n_o_cam_k4a = torch.einsum('fij,fnj->fnj', k4a_data_dt[n]["cam_E"][:, :3, :3], o_v) + k4a_data_dt[n]["cam_E"][:, :3, 3][:, None]
            # k4a_data_dt[n]["cam_o_ls"] = n_o_cam_k4a

            # n_anchor = torch.einsum('av, bvi->bai', MANO2PRESSURE_MAT, n_v_cam_k4a)
            n_anchor, n_anchor_direction = batch_vert_to_pressure_anchor(n_v_cam_k4a)
            n_anchor_2d = torch.einsum('ij,baj->bai', k4a_data_dt[n]["cam_K"], n_anchor)
            n_anchor_2d = n_anchor_2d / n_anchor_2d[:, :, 2:]
            n_anchor_2d = n_anchor_2d[:, :, :2]
            k4a_data_dt[n]["anchor_2d_ls"] = n_anchor_2d

            n_error_k4a = torch.norm(j_proj_k4a_ls[n] - k4a_data_dt[n]["wilor_kpt2d_ls"], dim=-1)
            n_error_k4a_weighted = n_error_k4a * k4a_data_dt[n]["mmpose_score_ls"] ** 2
            loss_kpt2d_ls.append(n_error_k4a_weighted.mean())
            k4a_data_dt[n]["error_kpt2d"] = n_error_k4a

            n_error_time = n_j_proj_k4a[1:-1] - (n_j_proj_k4a[0:-2] + n_j_proj_k4a[2:]) / 2
            n_error_time = torch.norm(n_error_time, dim=-1)
            loss_time_ls.append(n_error_time.mean())

        j_proj_other_ls = []
        for n in other_data_dt:
            n_weight = other_data_dt[n]["j_weight"] + weight[n]
            # n_weight = torch.clamp(n_weight, 0, 1)

            # (b, 25)
            n_mano_pose_inter = pose[other_data_dt[n]["nearset_idx"][:, 0]] * n_weight[:, None] + pose[other_data_dt[n]["nearset_idx"][:, 1]] * (1 - n_weight[:, None])
            n_op_transl_inter = op_transl[other_data_dt[n]["nearset_idx"][:, 0]] * n_weight[:, None] + op_transl[other_data_dt[n]["nearset_idx"][:, 1]] * (1 - n_weight[:, None])
            init_mano_betas_inter = init_mano_betas[other_data_dt[n]["nearset_idx"][:, 0]] * n_weight[:, None] + init_mano_betas[other_data_dt[n]["nearset_idx"][:, 1]] * (1 - n_weight[:, None])

            n_v_inter, n_j_inter = mano_layer_pca(
                th_pose_coeffs=n_mano_pose_inter,
                th_betas=init_mano_betas_inter,
                th_trans=n_op_transl_inter,
            )
            n_j_cam_other = torch.einsum('fij,fnj->fni', other_data_dt[n]["cam_E"][:, :3, :3], n_j_inter) + other_data_dt[n]["cam_E"][:, :3, 3][:, None]
            n_v_cam_other = torch.einsum('fij,fnj->fni', other_data_dt[n]["cam_E"][:, :3, :3], n_v_inter) + other_data_dt[n]["cam_E"][:, :3, 3][:, None]
            other_data_dt[n]["cam_j_ls"] = n_j_cam_other
            other_data_dt[n]["cam_v_ls"] = n_v_cam_other

            n_obj_pose = obj_pose[other_data_dt[n]["nearset_idx"][:, 0]] * n_weight[:, None, None] + obj_pose[other_data_dt[n]["nearset_idx"][:, 1]] * (1 - n_weight[:, None, None])
            n_o_cam_other = torch.einsum('fij,fnj->fnj', n_obj_pose[:, :3, :3], n_v_inter) + n_obj_pose[:, :3, 3][:, None]
            other_data_dt[n]["cam_o_ls"] = n_o_cam_other

            # n_anchor = torch.einsum('av, bvi->bai', MANO2PRESSURE_MAT, n_v_cam_other)
            n_anchor, n_anchor_direction = batch_vert_to_pressure_anchor(n_v_cam_other)
            n_anchor_2d = torch.einsum('ij,baj->bai', other_data_dt[n]["cam_K"], n_anchor)
            n_anchor_2d = n_anchor_2d / n_anchor_2d[:, :, 2:]
            n_anchor_2d = n_anchor_2d[:, :, :2]
            other_data_dt[n]["anchor_2d_ls"] = n_anchor_2d
            
            n_j_proj_other = torch.einsum('ij,fnj->fni', other_data_dt[n]["cam_K"], n_j_cam_other)
            n_j_proj_other = n_j_proj_other / n_j_proj_other[:, :, 2:]
            n_j_proj_other = n_j_proj_other[:, :, :2]
            j_proj_other_ls.append(n_j_proj_other)
            other_data_dt[n]["proj_kpt2d_ls"] = n_j_proj_other

            n_error_other = torch.norm(j_proj_other_ls[n] - other_data_dt[n]["wilor_kpt2d_ls"], dim=-1)
            n_error_other_weighted = n_error_other * other_data_dt[n]["mmpose_score_ls"] ** 2
            loss_kpt2d_ls.append(n_error_other_weighted.mean())
            other_data_dt[n]["error_kpt2d"] = n_error_other

            n_error_time = n_j_proj_other[1:-1] - ((n_j_proj_other[0:-2] + n_j_proj_other[2:]) / 2).clone().detach()
            n_error_time = torch.norm(n_error_time, dim=-1)
            loss_time_ls.append(n_error_time.mean())

        loss_kpt2d_ls = torch.stack(loss_kpt2d_ls, dim=-1)
        loss_time_ls = torch.stack(loss_time_ls, dim=-1)
        loss_kpt2d = loss_kpt2d_ls.mean()
        loss_time = loss_time_ls.mean()
        loss_dt["loss_kpt2d"] = loss_kpt2d
        loss_dt["loss_time"] = loss_time

        loss_weight = torch.stack([torch.mean(torch.abs(t)) for t in weight], dim=-1).mean()
        loss_dt["loss_weight"] = loss_weight

        loss_dt["loss"] =   loss_dt["loss_kpt2d"] + \
                            loss_dt["loss_time"] * 0.1 + \
                            loss_dt["loss_weight"] * 3 + \
                            loss_dt["loss_penetration"] * 0.3 + \
                            loss_dt["loss_anchor2o"] * 0.3
                            
        loss = loss_dt["loss"]

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if i % log_iter_num == 0:
            info = f"iter: {i} "
            for k, v in loss_dt.items():
                info += f" {k}: {v.item():4f}, "
            info += f" penetration: ({penetration_valid.mean().item():4f}, {penetration_valid.max().item():4f})"
            info += f" anchor2o: ({a2o_dist_valid.mean().item():4f}, {a2o_dist_valid.max().item():4f})"
            print(info)

            for n in k4a_data_dt:
                for mi, m in enumerate(range(0, len(rgb_p_ls), log_step_num)):
                    render = RGBRenderer(
                        resolution=(log_img_ls[n][mi].shape[1], log_img_ls[n][mi].shape[0]),
                        intrinsic_matrix=k4a_data_dt[n]["cam_K"].clone().detach().cpu().numpy(),
                    )

                    mn_v_cam_k4a = k4a_data_dt[n]["cam_v_ls"][m].clone().detach().cpu().numpy()
                    mn_f = face.clone().detach().cpu().numpy()
                    # mn_o_cam_k4a = k4a_data_dt[n]["cam_o_ls"][m].clone().detach().cpu().numpy()
                    rendered_img, depth = render.get_rgb_img_for_meshes(
                        vertices_ls=[mn_v_cam_k4a],
                        faces_ls=[mn_f],
                        color_ls=[np.array([0.2, 0.1, 0.9]), np.array([0.1, 0.9, 0.2])],
                    )
                    render.release()
                    mask = depth > 0
                    log_img_ls[n][mi][mask] = (rendered_img[mask] * 0.5 + log_img_ls[n][mi][mask]).astype(np.uint8)

                    nm_proj_k4a = k4a_data_dt[n]["proj_kpt2d_ls"][m].clone().detach().cpu().numpy()
                    nm_wilor_kpt2d = k4a_data_dt[n]["wilor_kpt2d_ls"][m].clone().detach().cpu().numpy()
                    nm_pressure_anchor = k4a_data_dt[n]["anchor_2d_ls"][m].clone().detach().cpu().numpy()
                    m_pressure = k4a_pressure[m]
                    m_pressure_color = (m_pressure / (k4a_pressure.max(0).values+1e-6)).clone().detach().cpu().numpy()
                    m_pressure_color = np.sqrt(m_pressure_color)
                    m_pressure_color = 0.1 + 0.9 * m_pressure_color
                    m_pressure_color = (m_pressure_color * 255).astype(np.uint8)
                    # log_img_ls[n][mi] = draw_kpt2d(log_img_ls[n][mi], nm_pressure_anchor, color=(m_pressure_color, m_pressure_color, m_pressure_color), size=20)
                    
                    dummy_img = np.zeros_like(log_img_ls[n][mi])
                    for l in range(len(m_pressure_color)):
                        l_color = (int(m_pressure_color[l]), int(m_pressure_color[l]), int(m_pressure_color[l]))
                        dummy_img = cv2.circle(dummy_img, (int(nm_pressure_anchor[l, 0]), int(nm_pressure_anchor[l, 1])), radius=10, color=l_color, thickness=-1)
                    # log_img_ls[n][mi] = (dummy_img * 0.5 + log_img_ls[n][mi] * 0.5).astype(np.uint8)
                    log_img_ls[n][mi][dummy_img>0] = dummy_img[dummy_img>0]

                    # log_img_ls[n][mi] = draw_kpt2d(log_img_ls[n][mi], nm_wilor_kpt2d, color=(0, 255, 0), size=7)
                    # log_img_ls[n][mi] = draw_kpt2d(log_img_ls[n][mi], nm_proj_k4a, color=(0, 0, 255), size=5)
                    

            for n in other_data_dt:
                for mi, m in enumerate(range(0, len(rgb_p_ls), log_step_num)):
                    base_time = base_timestamp[m]
                    nearest_idx = (torch.abs(other_data_dt[n]["timestamp_ls"] - base_time)).argmin()
                    
                    render = RGBRenderer(
                        resolution=(log_img_ls[n+len(k4a_data_dt)][mi].shape[1], log_img_ls[n+len(k4a_data_dt)][mi].shape[0]),
                        intrinsic_matrix=other_data_dt[n]["cam_K"].clone().detach().cpu().numpy(),
                    )
                    nm_v_other = other_data_dt[n]["cam_v_ls"][nearest_idx].clone().detach().cpu().numpy()
                    mn_f = face.clone().detach().cpu().numpy()
                    rendered_img, depth = render.get_rgb_img_for_meshes(
                        vertices_ls=[nm_v_other],
                        faces_ls=[mn_f],
                        color_ls=[np.array([0.2, 0.1, 0.9]), np.array([0.1, 0.9, 0.2])],
                    )
                    render.release()
                    mask = depth > 0
                    log_img_ls[n+len(k4a_data_dt)][mi][mask] = (rendered_img[mask] * 0.5 + log_img_ls[n+len(k4a_data_dt)][mi][mask]).astype(np.uint8)
                    
                    
                    # nm_proj_other = other_data_dt[n]["proj_kpt2d_ls"][nearest_idx].clone().detach().cpu().numpy()
                    # nm_wilor_kpt2d = other_data_dt[n]["wilor_kpt2d_ls"][nearest_idx].clone().detach().cpu().numpy()
                    # log_img_ls[n+len(k4a_data_dt)][mi] = draw_kpt2d(log_img_ls[n+len(k4a_data_dt)][mi], nm_wilor_kpt2d, color=(0, 255, 0), size=7)
                    # log_img_ls[n+len(k4a_data_dt)][mi] = draw_kpt2d(log_img_ls[n+len(k4a_data_dt)][mi], nm_proj_other, color=(0, 0, 255), size=5)
                    


            for mi, m in enumerate(range(0, len(rgb_p_ls), log_step_num)):
                save_path = rgb_p_ls[m].split("k4a")[0].replace("1-0_split", "1-1_split_viz")
                base_name = os.path.basename(rgb_p_ls[m])
                save_path = os.path.join(save_path, "pose_joint", base_name)

                save_img = log_img_ls[:, mi]
                save_img1 = np.concatenate(save_img[:3], axis=1)
                save_img2 = np.concatenate(save_img[3:6], axis=1)
                save_img3 = np.concatenate(save_img[6:], axis=1)
                save_img = np.concatenate([save_img1, save_img2, save_img3], axis=0)

                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                cv2.imwrite(save_path, save_img)

    op_pose = torch.einsum('bi,ij->bj', op_pose_pca.clone().detach(), pca_mat_device)

    return op_global_orient, op_pose, op_transl


def run(img_dir, obj_path, device):
    camera_name_ls = natsort.natsorted(os.listdir(img_dir))
    camera_name_ls = [camera_name for camera_name in camera_name_ls if 'fisheye' not in camera_name and 'pressure' not in camera_name]

    cam_K_ls = []
    for camera_name in camera_name_ls:
        head = camera_name.split('_')[0]
        camera_id = camera_name.split('_')[-1]
        if head == 'k4a':
            if camera_id in AZURE_KINECT:
                cam_K_ls.append(AZURE_KINECT[camera_id]["1080P"]["INTRINSIC"])
        elif head == 'realsense':
            if camera_id in REALSENSE:
                cam_K_ls.append(REALSENSE[camera_id]["1080P"]["INTRINSIC"])

        elif head == 'smartphone':
            if camera_id in SMART_PHONE:
                cam_K_ls.append(SMART_PHONE[camera_id]["1080P"]["INTRINSIC"])
        else:
            raise ValueError(f"Camera {camera_name} not found in AZURE_KINECT, REALSENSE, or SMART_PHONE")
    cam_K_ls = np.array(cam_K_ls)

    data_ls = []
    for camera_name in camera_name_ls:
        data_ls.append(load_camera_data(os.path.join(img_dir, camera_name)))

    k4a_data_dt = {}
    other_data_dt = {}
    k4a_i = 0
    other_i = 0
    for i, camera_name in enumerate(camera_name_ls):
        if 'k4a' in camera_name:
            k4a_data_dt[k4a_i] = {
                'rgb_p_ls': data_ls[i][0],
                'mmpose_score_ls': data_ls[i][1],
                'wilor_kpt2d_ls': data_ls[i][2],
                'cam_E': data_ls[i][3],
                'timestamp_ls': data_ls[i][4],
                'cam_K': cam_K_ls[i],
                'mano_global_orient': data_ls[i][5],
                'mano_hand_pose': data_ls[i][6],
                'mano_betas': data_ls[i][7],
                'mano_transl': data_ls[i][8],
                'obj_pose': data_ls[i][9],
            }
            k4a_i += 1
        elif 'pressure' not in camera_name:
            other_data_dt[other_i] = {
                'rgb_p_ls': data_ls[i][0],
                'mmpose_score_ls': data_ls[i][1],
                'wilor_kpt2d_ls': data_ls[i][2],
                'cam_E': data_ls[i][3],
                'timestamp_ls': data_ls[i][4],
                'cam_K': cam_K_ls[i],
                'mano_global_orient': data_ls[i][5],
                'mano_hand_pose': data_ls[i][6],
                'mano_betas': data_ls[i][7],
                'mano_transl': data_ls[i][8],
                'obj_pose': data_ls[i][9],
            }
            other_i += 1

    for k, v in k4a_data_dt.items():
        for vk, vv in v.items():
            if isinstance(vv, np.ndarray) and not isinstance(vv[0], str):
                k4a_data_dt[k][vk] = torch.from_numpy(vv).float().to(device)
            else:
                k4a_data_dt[k][vk] = vv

    for k, v in other_data_dt.items():
        for vk, vv in v.items():
            if isinstance(vv, np.ndarray) and not isinstance(vv[0], str):
                other_data_dt[k][vk] = torch.from_numpy(vv).float().to(device)
            else:
                other_data_dt[k][vk] = vv

    obj_pcd = np.load(obj_path) * 1000
    obj_pcd = torch.from_numpy(obj_pcd).float().to(device)
    obj_mesh_p = obj_path.split("_fps")[0]
    obj_mesh = trimesh.load(obj_mesh_p)
    obj_v = torch.from_numpy(obj_mesh.vertices).float().to(device)
    obj_f = torch.from_numpy(obj_mesh.faces).long().to(device)

    base_timestamp = k4a_data_dt[0]["timestamp_ls"]
    for j, other_data in other_data_dt.items():
        j_timestamp = other_data["timestamp_ls"]
        j_diff_timestamp = j_timestamp[:, None] - base_timestamp[None]
        pos_mask = j_diff_timestamp >= 0
        j_diff_timestamp_pose = j_diff_timestamp.clone()
        j_diff_timestamp_pose[~pos_mask] = torch.inf
        j_prev_idx = torch.argmin(j_diff_timestamp_pose, dim=-1)

        j_diff_timestamp_neg = j_diff_timestamp.clone()
        j_diff_timestamp_neg[pos_mask] = -torch.inf
        j_next_idx = torch.argmax(j_diff_timestamp_neg, dim=-1)

        j_nearset_idx = torch.stack([j_prev_idx, j_next_idx], dim=-1)
        other_data["nearset_idx"] = j_nearset_idx

        j_weight = (j_timestamp - base_timestamp[j_nearset_idx[:, 0]])
        j_weight = j_weight / (base_timestamp[j_nearset_idx[:, 1]] - base_timestamp[j_nearset_idx[:, 0]]+1e-8)
        j_weight = 1 - j_weight
        j_weight = torch.nan_to_num(j_weight, 1, 1, 1)
        j_weight = torch.clamp(j_weight, 0, 1)
        other_data["j_weight"] = j_weight


    for k, v in k4a_data_dt.items():
        time_mask = v["timestamp_ls"] >= base_timestamp[1]
        time_mask = time_mask.detach().cpu().numpy()
        for vk, vv in v.items():
            if vk != "cam_K":
                v[vk] = v[vk][time_mask]

    
    for k, v in other_data_dt.items():
        time_mask = v["timestamp_ls"] >= base_timestamp[1]
        time_mask = time_mask.detach().cpu().numpy()
        for vk, vv in v.items():
            if vk != "cam_K":
                v[vk] = v[vk][time_mask]
            if vk == "nearset_idx":
                v[vk] = v[vk] - 1 # since the first k4a frame is not used

    # print(base_timestamp.shape)
    # print('*'*10)
    # for k, v in k4a_data_dt.items():
    #     for vk, vv in v.items():
    #         print(f"{vk}: {vv.shape}")
    # for k, v in other_data_dt.items():
    #     for vk, vv in v.items():
    #         print(f"{vk}: {vv.shape}")
    # exit()

    pressure_timestamp, pressure_data = load_pressure_data(os.path.join(img_dir, "pressure"))
    pressure_data_dt = {
        "timestamp_ls": torch.from_numpy(pressure_timestamp).float().to(device),
        "pressure_ls": torch.from_numpy(pressure_data).float().to(device),
    }
    

    op_global_orient, op_pose, op_transl = run_optim_mano(
        k4a_data_dt,
        other_data_dt,
        pressure_data_dt,
        obj_pcd,
        device,
        obj_v,
        obj_f,
    )

    for i in range(len(k4a_data_dt[0]["rgb_p_ls"])):
        i_rgb_p = k4a_data_dt[0]["rgb_p_ls"][i]
        i_mano_pose = op_pose[i].clone().detach().cpu().numpy()
        i_mano_global_orient = op_global_orient[i].clone().detach().cpu().numpy()
        i_mano_betas = k4a_data_dt[0]["mano_betas"][i].clone().detach().cpu().numpy()
        i_mano_transl = op_transl[i].clone().detach().cpu().numpy()

        save_dt = {
            "pose": i_mano_pose.tolist(),
            "global_orient": i_mano_global_orient.tolist(),
            "betas": i_mano_betas.tolist(),
            "transl": i_mano_transl.tolist(),
        }
        save_p = i_rgb_p.replace("rgb", "pose_hand_joint").replace(".jpg", ".json")
        os.makedirs(os.path.dirname(save_p), exist_ok=True)
        with open(save_p, "w") as f:
            json.dump(save_dt, f, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--img_dir', type=str, default='')
    parser.add_argument('--obj_path', type=str, default='')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    mano.to(args.device)
    mano_layer.to(args.device)
    mano_layer_pca.to(args.device)
    f2v_idx = f2v_idx.to(args.device)
    face = mano_layer_pca.th_faces
    # MANO2PRESSURE_MAT = torch.from_numpy(MANO2PRESSURE_MAT).float().to(args.device)
    run(args.img_dir, args.obj_path, args.device)