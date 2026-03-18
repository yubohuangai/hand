import numpy as np
import argparse
import torch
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

from lib.mano_warper import MANO
from lib.viz_pcl import visualize_3d_data, visualize_mesh, visulize_o3d
from lib.avg_rot import average_quaternion_torch, average_quaternion_batch
from lib.camera_transf import CamTransfRt
from lib.camera_info import AZURE_KINECT, REALSENSE, SMART_PHONE
from lib.viz_img import draw_kpt2d
from lib.MV_trianglulation import triangulate_with_topK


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

    mmpose_kpt2d_ls = []
    mmpose_score_ls = []
    wilor_mano_global_orient_ls = []
    wilor_mano_hand_pose_ls = []
    wilor_mano_betas_ls = []
    wilor_kpt2d_ls = []
    cam_extr_ls = []
    time_offset_ls = []
    for i in range(len(rgb_p_ls)):
        mmpose_p = rgb_p_ls[i].replace('rgb', 'mmpose').replace('.jpg', '.json')
        wilor_p = rgb_p_ls[i].replace('rgb', 'wilor2').replace('.jpg', '.json')
        cam_extr_p = rgb_p_ls[i].replace('rgb', 'cam_extrinsic').replace('.jpg', '.txt')

        if 'k4a' not in camera_dir: # after object pose optimization
            time_offset_p = rgb_p_ls[i].replace('rgb', 'time_offset_2').replace('.jpg', '.txt')
            if os.path.exists(time_offset_p):
                cam_extr_p = rgb_p_ls[i].replace('rgb', 'cam_extrinsic_2').replace('.jpg', '.txt')
                time_offset = np.loadtxt(time_offset_p)
                time_offset_ls.append(time_offset)
            else:
                time_offset_ls.append(0)

        if os.path.exists(mmpose_p) and os.path.exists(wilor_p) and os.path.exists(cam_extr_p):
            mmpose_data = json.load(open(mmpose_p))
            mmpose_kpt2d = np.array(mmpose_data['kpts_2d'])
            mmpose_score = np.array(mmpose_data['scores'])

            mmpose_kpt2d_ls.append(mmpose_kpt2d)
            mmpose_score_ls.append(mmpose_score)

            wilor_data = json.load(open(wilor_p))
            wilor_mano_global_orient = np.array(wilor_data['mano_global_orient'])
            wilor_mano_hand_pose = np.array(wilor_data['mano_hand_pose'])
            wilor_mano_betas = np.array(wilor_data['mano_betas'])
            wilor_kpt2d = np.array(wilor_data['kpts_2d'])
            wilor_mano_global_orient_ls.append(wilor_mano_global_orient)
            wilor_mano_hand_pose_ls.append(wilor_mano_hand_pose)
            wilor_mano_betas_ls.append(wilor_mano_betas)
            wilor_kpt2d_ls.append(wilor_kpt2d)

            cam_extr = np.loadtxt(cam_extr_p)
            if np.isnan(cam_extr).sum() > 0:
                cam_extr = np.eye(4)
            cam_extr_ls.append(cam_extr)

        else:
            mmpose_kpt2d_ls.append(np.zeros((21, 2)))
            mmpose_score_ls.append(np.zeros((21)))
            wilor_mano_global_orient_ls.append(np.zeros((3, 3)))
            wilor_mano_hand_pose_ls.append(np.zeros((15, 3, 3)))
            wilor_mano_betas_ls.append(np.zeros((10)))
            wilor_kpt2d_ls.append(np.zeros((21, 2)))
            cam_extr_ls.append(np.eye(4))
            if i > 0:
                print("*"*100)
                info = "missing data: "
                if not os.path.exists(mmpose_p):
                    info += "mmpose "
                if not os.path.exists(wilor_p):
                    info += "wilor "
                if not os.path.exists(cam_extr_p):
                    info += "cam_extr "
                print(info, f"for {rgb_p_ls[i]}")

    rgb_p_ls = np.array(rgb_p_ls)
    mmpose_kpt2d_ls = np.array(mmpose_kpt2d_ls)
    mmpose_score_ls = np.array(mmpose_score_ls)
    wilor_mano_global_orient_ls = np.array(wilor_mano_global_orient_ls)
    wilor_mano_hand_pose_ls = np.array(wilor_mano_hand_pose_ls)
    wilor_mano_betas_ls = np.array(wilor_mano_betas_ls)
    wilor_kpt2d_ls = np.array(wilor_kpt2d_ls)
    cam_extr_ls = np.array(cam_extr_ls)

    if time_offset_ls:
        time_offset_ls = np.array(time_offset_ls)
        timestamp_ls = timestamp_ls + time_offset_ls

    return (
        rgb_p_ls,
        mmpose_kpt2d_ls, 
        mmpose_score_ls, 
        wilor_mano_global_orient_ls, 
        wilor_mano_hand_pose_ls, 
        wilor_mano_betas_ls, 
        wilor_kpt2d_ls, 
        cam_extr_ls,
        timestamp_ls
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


def run_optim_mano(
    k4a_data_dt,
    other_data_dt,
    init_mano_pose_coeffs_ls,
    init_mano_betas_ls,
    init_mano_transl_ls,
    device,
    op_step=1000,
):
    pca_mat_device = pca_mat.clone().to(device)
    init_mano_pose = init_mano_pose_coeffs_ls[:, 3:]
    init_mano_pose_pca = torch.einsum('bi,ij->bj', init_mano_pose, pca_mat_device.T)
    init_mano_pose_pca = torch.einsum('bj,jk->bk', init_mano_pose_pca, torch.linalg.inv(pca_mat_device@pca_mat_device.T))

    op_global_orient = init_mano_pose_coeffs_ls[:, :3].requires_grad_(True)
    op_pose_pca = init_mano_pose_pca.requires_grad_(True)
    op_transl = init_mano_transl_ls.requires_grad_(True)
    init_mano_betas_ls = init_mano_betas_ls[[0]].requires_grad_(True)
    # init_mano_betas_ls = init_mano_betas_ls.requires_grad_(True)
    weight = [torch.zeros_like(other_data_dt[n]["j_weight"]).requires_grad_(True) for n in other_data_dt]
    
    optimizer = torch.optim.Adam(
        [
            {"params": op_global_orient, "lr": 0.01},
            {"params": op_pose_pca, "lr": 0.03},
            {"params": op_transl, "lr": 0.001},
            {"params": init_mano_betas_ls, "lr": 0.01},
            {"params": weight, "lr": 0.0003},
        ],
        lr=0.001,
    )


    log_step_num = 30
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
        # if i == op_step // 4:
        #     optimizer.param_groups[0]["lr"] = 0.003
        #     optimizer.param_groups[1]["lr"] = 0.01
        #     optimizer.param_groups[2]["lr"] = 0.0003
        # elif i == op_step // 2:
        #     optimizer.param_groups[0]["lr"] = 0.0001
        #     optimizer.param_groups[1]["lr"] = 0.003
        #     optimizer.param_groups[2]["lr"] = 0.0001


        pose = torch.cat([op_global_orient, op_pose_pca], dim=-1)
        batch_mano_betas_ls = init_mano_betas_ls.repeat(pose.shape[0], 1)
        v, j = mano_layer_pca(
            th_pose_coeffs=pose,
            th_betas=batch_mano_betas_ls,
            # th_betas=init_mano_betas_ls,
            th_trans=op_transl,
        )

        if i % log_iter_num == 0:
            log_img_ls = log_src_img_ls.copy()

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

            n_error_k4a = torch.norm(j_proj_k4a_ls[n] - k4a_data_dt[n]["wilor_kpt2d_ls"], dim=-1)
            n_error_k4a_weighted = n_error_k4a * k4a_data_dt[n]["mmpose_score_ls"] ** 2
            loss_kpt2d_ls.append(n_error_k4a_weighted.mean())
            k4a_data_dt[n]["error_kpt2d"] = n_error_k4a

            n_error_time = n_j_proj_k4a[1:-1] - (n_j_proj_k4a[0:-2] + n_j_proj_k4a[2:]) / 2
            n_error_time = torch.norm(n_error_time, dim=-1)
            loss_time_ls.append(n_error_time.mean())

        weight_ = [t + other_data_dt[n]["j_weight"] for n, t in enumerate(weight)]
        j_proj_other_ls = []
        for n in other_data_dt:
            # n_j_inter = j[other_data_dt[n]["nearset_idx"][:, 0]] * other_data_dt[n]["j_weight"][:, None, None] + j[other_data_dt[n]["nearset_idx"][:, 1]] * (1 - other_data_dt[n]["j_weight"][:, None, None])
            if n == 0:
                j_ = j.clone().detach()
            else:
                j_ = j
            n_j_inter = j_[other_data_dt[n]["nearset_idx"][:, 0]] * weight_[n][:, None, None] + j_[other_data_dt[n]["nearset_idx"][:, 1]] * (1 - weight_[n][:, None, None])
            n_j_cam_other = torch.einsum('fij,fnj->fni', other_data_dt[n]["cam_E"][:, :3, :3], n_j_inter) + other_data_dt[n]["cam_E"][:, :3, 3][:, None]
            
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

        # # region [tmp]
        # loss_kpt2d_ls[0] *= 0
        # loss_time_ls[0] *= 0
        # # region [tmp]

        loss_kpt2d_ls = torch.stack(loss_kpt2d_ls, dim=-1)
        loss_time_ls = torch.stack(loss_time_ls, dim=-1)
        loss_kpt2d = loss_kpt2d_ls.mean()
        loss_time = loss_time_ls.mean()

        loss_weight = torch.stack([torch.mean(torch.abs(t)) for t in weight], dim=-1).mean()
        loss = loss_kpt2d + loss_time * 0.3 + loss_weight * 3

        optimizer.zero_grad()
        loss.backward()
        # clip grad and nan grad to 0
        for group in optimizer.param_groups:
            for param in group['params']:
                if param.grad is not None:
                    param.grad = torch.nan_to_num(param.grad, nan=0.0, posinf=0.0, neginf=0.0)

        # Gradient clipping (global norm)
        torch.nn.utils.clip_grad_norm_(
            [param for group in optimizer.param_groups for param in group['params'] if param.grad is not None],
            max_norm=1
        )
        optimizer.step()

        if i % log_iter_num == 0:
            print(f"loss: {loss.item():.4f}, loss_kpt2d: {loss_kpt2d.item():.4f}, loss_time: {loss_time.item():.4f}, loss_weight: {loss_weight.item():.4f}")

            for n in k4a_data_dt:
                for mi, m in enumerate(range(0, len(rgb_p_ls), log_step_num)):
                    nm_proj_k4a = k4a_data_dt[n]["proj_kpt2d_ls"][m].clone().detach().cpu().numpy()
                    nm_wilor_kpt2d = k4a_data_dt[n]["wilor_kpt2d_ls"][m].clone().detach().cpu().numpy()
                    log_img_ls[n][mi] = draw_kpt2d(log_img_ls[n][mi], nm_wilor_kpt2d, color=(0, 255, 0), size=7)
                    log_img_ls[n][mi] = draw_kpt2d(log_img_ls[n][mi], nm_proj_k4a, color=(0, 0, 255), size=5)

            for n in other_data_dt:
                for mi, m in enumerate(range(0, len(rgb_p_ls), log_step_num)):
                    base_time = base_timestamp[m]
                    nearest_idx = (torch.abs(other_data_dt[n]["timestamp_ls"] - base_time)).argmin()
                    nm_proj_other = other_data_dt[n]["proj_kpt2d_ls"][nearest_idx].clone().detach().cpu().numpy()
                    nm_wilor_kpt2d = other_data_dt[n]["wilor_kpt2d_ls"][nearest_idx].clone().detach().cpu().numpy()
                    log_img_ls[n+len(k4a_data_dt)][mi] = draw_kpt2d(log_img_ls[n+len(k4a_data_dt)][mi], nm_wilor_kpt2d, color=(0, 255, 0), size=7)
                    log_img_ls[n+len(k4a_data_dt)][mi] = draw_kpt2d(log_img_ls[n+len(k4a_data_dt)][mi], nm_proj_other, color=(0, 0, 255), size=5)
                    
            for mi, m in enumerate(range(0, len(rgb_p_ls), log_step_num)):
                save_path = rgb_p_ls[m].split("k4a")[0].replace("1-0_split", "1-1_split_viz")
                base_name = os.path.basename(rgb_p_ls[m])
                save_path = os.path.join(save_path, "pose_hand", base_name)

                save_img = log_img_ls[:, mi]
                save_img1 = np.concatenate(save_img[:3], axis=1)
                save_img2 = np.concatenate(save_img[3:6], axis=1)
                save_img3 = np.concatenate(save_img[6:], axis=1)
                save_img = np.concatenate([save_img1, save_img2, save_img3], axis=0)

                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                cv2.imwrite(save_path, save_img)

    op_pose = torch.einsum('bi,ij->bj', op_pose_pca.clone().detach(), pca_mat_device)

    return op_global_orient, op_pose, op_transl, batch_mano_betas_ls


def run(img_dir, mano_betas_path, device):
    camera_name_ls = natsort.natsorted(os.listdir(img_dir))
    camera_name_ls = [camera_name for camera_name in camera_name_ls if 'fisheye' not in camera_name and "pressure" not in camera_name]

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
                'mmpose_kpt2d_ls': data_ls[i][1],
                'mmpose_score_ls': data_ls[i][2],
                'wilor_mano_global_orient_ls': data_ls[i][3],
                'wilor_mano_hand_pose_ls': data_ls[i][4],
                'wilor_mano_betas_ls': data_ls[i][5],
                'wilor_kpt2d_ls': data_ls[i][6],
                'cam_E': data_ls[i][7],
                'timestamp_ls': data_ls[i][8],
                'cam_K': cam_K_ls[i]
            }
            k4a_i += 1
        else:
            other_data_dt[other_i] = {
                'rgb_p_ls': data_ls[i][0],
                'mmpose_kpt2d_ls': data_ls[i][1],
                'mmpose_score_ls': data_ls[i][2],
                'wilor_mano_global_orient_ls': data_ls[i][3],
                'wilor_mano_hand_pose_ls': data_ls[i][4],
                'wilor_mano_betas_ls': data_ls[i][5],
                'wilor_kpt2d_ls': data_ls[i][6],
                'cam_E': data_ls[i][7],
                'timestamp_ls': data_ls[i][8],
                'cam_K': cam_K_ls[i]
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

    # for k, v in k4a_data_dt.items():
    #     for vk, vv in v.items():
    #         print(f"{vk}: {vv.shape}")
    # for k, v in other_data_dt.items():
    #     for vk, vv in v.items():
    #         print(f"{vk}: {vv.shape}")


    # triangulation for k4a timestamp
    pt3d_ls = triangulate_k4a_timestamp(k4a_data_dt, other_data_dt)
    pt3d_ls = torch.from_numpy(pt3d_ls).float().to(device)
    
    # get initial mano
    pre_mano_betas = np.loadtxt(mano_betas_path)
    pre_mano_betas = torch.from_numpy(pre_mano_betas).float().to(device)
    mano_pose_coeffs_ls, mano_betas_ls, mano_transl_ls = get_initial_mano(pt3d_ls, k4a_data_dt, other_data_dt, pre_mano_betas)


    base_timestamp = k4a_data_dt[0]["timestamp_ls"]
    for j, other_data in other_data_dt.items():
        j_timestamp = other_data["timestamp_ls"]
        j_diff_timestamp = j_timestamp[:, None] - base_timestamp[None]
        pos_mask = j_diff_timestamp > 0
        j_diff_timestamp_pose = j_diff_timestamp.clone()
        j_diff_timestamp_pose[~pos_mask] = torch.inf
        j_prev_idx = torch.argmin(j_diff_timestamp_pose, dim=-1)

        j_diff_timestamp_neg = j_diff_timestamp.clone()
        j_diff_timestamp_neg[pos_mask] = -torch.inf
        j_next_idx = torch.argmax(j_diff_timestamp_neg, dim=-1)

        j_nearset_idx = torch.stack([j_prev_idx, j_next_idx], dim=-1)
        other_data["nearset_idx"] = j_nearset_idx

        j_weight = (j_timestamp - base_timestamp[j_nearset_idx[:, 0]])
        j_weight = j_weight / (base_timestamp[j_nearset_idx[:, 1]] - base_timestamp[j_nearset_idx[:, 0]])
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

    base_mask = base_timestamp >= base_timestamp[1]
    mano_pose_coeffs_ls = mano_pose_coeffs_ls[base_mask]
    mano_betas_ls = mano_betas_ls[base_mask]
    mano_transl_ls = mano_transl_ls[base_mask]

    op_global_orient, op_pose, op_transl, op_mano_betas_ls = run_optim_mano(
        k4a_data_dt,
        other_data_dt,
        mano_pose_coeffs_ls,
        mano_betas_ls,
        mano_transl_ls,
        device,
    )

    for i in range(len(k4a_data_dt[0]["rgb_p_ls"])):
        i_rgb_p = k4a_data_dt[0]["rgb_p_ls"][i]
        i_mano_pose = op_pose[i].clone().detach().cpu().numpy()
        i_mano_global_orient = op_global_orient[i].clone().detach().cpu().numpy()
        # i_mano_betas = mano_betas_ls[i].clone().detach().cpu().numpy()
        i_mano_betas = op_mano_betas_ls[i].clone().detach().cpu().numpy()
        i_mano_transl = op_transl[i].clone().detach().cpu().numpy()

        save_dt = {
            "pose": i_mano_pose.tolist(),
            "global_orient": i_mano_global_orient.tolist(),
            "betas": i_mano_betas.tolist(),
            "transl": i_mano_transl.tolist(),
        }
        save_p = i_rgb_p.replace("rgb", "pose_hand").replace(".jpg", ".json")
        os.makedirs(os.path.dirname(save_p), exist_ok=True)
        with open(save_p, "w") as f:
            json.dump(save_dt, f, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--split_dir', type=str, default='')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    mano.to(args.device)
    mano_layer.to(args.device)
    mano_layer_pca.to(args.device)

    main_dir = os.path.dirname(os.path.dirname(args.split_dir))
    mano_betas_path = os.path.join(main_dir, "2-1_global_data", "mano_betas.txt")
    run(args.split_dir, mano_betas_path, args.device)