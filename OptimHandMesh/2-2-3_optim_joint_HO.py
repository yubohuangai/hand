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
import time
import trimesh
import fpsample
import multiprocessing as mp
from collections import defaultdict
import pandas as pd
import torch.nn.functional as F
from pytorch3d.ops import knn_points
from lib.mano_warper import MANO
from lib.viz_pcl import visualize_3d_data, visualize_mesh, visulize_o3d
from lib.avg_rot import average_quaternion_torch, average_quaternion_batch
from lib.camera_transf import CamTransfRt
from lib.camera_info import AZURE_KINECT, REALSENSE, SMART_PHONE
from lib.viz_img import draw_kpt2d
from lib.MV_trianglulation import triangulate_with_topK
from lib.render import RGBRenderer
# from lib_pressure.pressure import mano_to_pressure_anchor, MANO2PRESSURE_MAT
from lib_pressure.pressure2 import (vert_to_pressure_anchor, batch_vert_to_pressure_anchor, VERT2PRESSURE_INDEX,
                                    VERT2PRESSURE_WEIGHT, VERT2PRESSURE_WEIGHT_PTH)
from lib.pcl import nearest_neighbor_pth
from lib.utils.L0_spatial.average_rot_pth import average_quaternion_torch_batch, average_rotvec_torch_batch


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


def get_weight_from_dist(x, dist_thresh=(5, 10)):
    # x: (C, M)
    w = torch.ones_like(x)
    w[x < dist_thresh[0]] = 1
    w[x > dist_thresh[1]] = 0
    inter_mask = (x >= dist_thresh[0]) & (x <= dist_thresh[1])
    w[inter_mask] = 1 - (x[inter_mask] - dist_thresh[0]) / (dist_thresh[1] - dist_thresh[0])
    w = w.detach()
    return w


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


def fps_mask(mask, num_points=2048):
    UU, VV = np.meshgrid(np.arange(mask.shape[1]), np.arange(mask.shape[0]), indexing='xy')
    uv = np.stack([UU[mask > 0], VV[mask > 0]], axis=1)
    if len(uv) > num_points * 2:
        kdline_fps_samples_idx = fpsample.bucket_fps_kdline_sampling(uv, num_points, h=3)
        mask_fps = uv[kdline_fps_samples_idx]
        confidence = 1
    else:
        mask_fps = np.zeros((num_points, 2), dtype=np.int32)
        confidence = 0

    return mask_fps, confidence



def avg_data_n_times(x, n=2, is_rot=False):
    for _ in range(n):
        x = avg_data_1_time(x, window_size=3, is_rot=is_rot)
    return x

def avg_data_1_time(x, window_size=3, is_rot=False):
    idx_tensor = torch.arange(window_size//2, x.shape[0] - window_size//2, device=x.device)
    idx_tensor2 = torch.arange(-window_size//2, window_size//2+1, device=x.device)
    n = window_size//2
    if is_rot:
        before_x = x[:n]
        after_x = x[-n:]
        # r = roma.rotvec_to_unitquat(x)
        r = x
        idx_tensor = idx_tensor[:, None] + idx_tensor2[None, :]
        mid_r = r[idx_tensor]
        mid_r = average_quaternion_batch(mid_r)
        # mid_r = roma.unitquat_to_rotvec(mid_r)
        new_r = torch.cat([before_x, mid_r, after_x], dim=0)
        return new_r
    else:
        before_x = x[:n]
        after_x = x[-n:]
        idx_tensor = idx_tensor[:, None] + idx_tensor2[None, :]
        mid_x = x[idx_tensor]
        mid_x = torch.mean(mid_x, dim=1)
        new_x = torch.cat([before_x, mid_x, after_x], dim=0)
        return new_x


def fill_extrinsic(rt_ls):
    rm = rt_ls[:, :3, :3]
    rv = roma.rotmat_to_rotvec(rm)
    t = rt_ls[:, :3, 3]

    rv_np = rv.cpu().numpy()
    t_np = t.cpu().numpy()

    invalid_mask = t_np == np.array([0, 0, 0])
    print(invalid_mask.shape, invalid_mask.sum())
    invalid_mask = np.all(invalid_mask, axis=-1)

    rv_np[invalid_mask] = np.nan
    t_np[invalid_mask] = np.nan

    for i in range(rv_np.shape[1]):
        s = pd.Series(rv_np[:, i])
        s = s.interpolate(method='linear').fillna(method='ffill').fillna(method='bfill')
        rv_np[:, i] = s

    for i in range(t_np.shape[1]):
        s = pd.Series(t_np[:, i])
        s = s.interpolate(method='linear').fillna(method='ffill').fillna(method='bfill')
        t_np[:, i] = s

    rv = torch.from_numpy(rv_np).to(rt_ls.device)
    t = torch.from_numpy(t_np).to(rt_ls.device)
    rm = roma.rotvec_to_rotmat(rv)
    rt = torch.cat([rm, t[:, :, None]], dim=-1)
    padding_tensor = torch.tensor([0, 0, 0, 1], device=rt.device)[None, None, :].repeat(rt.shape[0], 1, 1)
    rt = torch.cat([rt, padding_tensor], dim=-2)
    return rt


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
    mask_uv_ls = []
    confidence_ls = []
    for i in tqdm.trange(len(rgb_p_ls)):
        # if i == 0:
        #     mask_uv_ls.append(np.zeros((2048, 2), dtype=np.int32))
        #     confidence_ls.append(0)
        #     mmpose_score_ls.append(np.zeros((21)))
        #     wilor_kpt2d_ls.append(np.zeros((21, 2)))
        #     cam_extr_ls.append(np.eye(4))
        #     mano_global_orient_ls.append(np.zeros((3, )))
        #     mano_hand_pose_ls.append(np.zeros((45, )))
        #     mano_betas_ls.append(np.zeros((10, )))
        #     mano_transl_ls.append(np.zeros((3, )))
        #     obj_pose_ls.append(np.eye(4))
        #     continue
        mask_p = rgb_p_ls[i].replace('rgb', 'mask_obj2').replace('jpg', 'png')
        mmpose_p = rgb_p_ls[i].replace('rgb', 'mmpose').replace('.jpg', '.json')
        wilor_p = rgb_p_ls[i].replace('rgb', 'wilor2').replace('.jpg', '.json')
        cam_extr_p = rgb_p_ls[i].replace('rgb', 'cam_extrinsic').replace('.jpg', '.txt')

        if 'k4a' not in camera_dir:
            cam_extr_p = rgb_p_ls[i].replace('rgb', 'cam_extrinsic_2').replace('.jpg', '.txt')
            time_offset_p = rgb_p_ls[i].replace('rgb', 'time_offset_2').replace('.jpg', '.txt')
            time_offset = np.loadtxt(time_offset_p)
            timestamp_ls[i] = timestamp_ls[i] + time_offset

        if os.path.exists(mmpose_p) and os.path.exists(wilor_p) and os.path.exists(cam_extr_p):
            mmpose_data = json.load(open(mmpose_p))
            mmpose_score = np.array(mmpose_data['scores'])
            mmpose_score_ls.append(mmpose_score)

            wilor_data = json.load(open(wilor_p))
            wilor_kpt2d = np.array(wilor_data['kpts_2d'])
            wilor_kpt2d_ls.append(wilor_kpt2d)

            cam_extr = np.loadtxt(cam_extr_p)
            if np.isnan(cam_extr).sum() > 0:
                cam_extr = np.eye(4)
            cam_extr_ls.append(cam_extr)

        else:
            mmpose_score_ls.append(np.zeros((21)))
            wilor_kpt2d_ls.append(np.zeros((21, 2)))
            cam_extr_ls.append(np.eye(4))
            print(rgb_p_ls[i])

        if os.path.exists(mask_p):
            mask = cv2.imread(mask_p, -1) > 0
            mask_uv, confidence = fps_mask(mask)
            mask_uv_ls.append(mask_uv)
            confidence_ls.append(confidence)
        else:
            mask_uv_ls.append(np.zeros((2048, 2), dtype=np.int32))
            confidence_ls.append(0)

        if "k4a_000050215012" in rgb_p_ls[i]:
            mano_p = rgb_p_ls[i].replace('rgb', 'pose_hand').replace('.jpg', '.json')
            obj_p = rgb_p_ls[i].replace('rgb', 'obj_pose_2').replace('.jpg', '.txt')
            # "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-0_subject_1/Akash/1-0_split/split_0_cylinder_1/k4a_000050215012/obj_pose_2"
            # "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-0_subject_1/Akash/1-0_split/split_0_cylinder_1/k4a_000050215012/pose_obj_2/005329.txt"

            if os.path.exists(mano_p) and os.path.exists(obj_p):
                mano_data = json.load(open(mano_p))
                mano_global_orient = np.array(mano_data['global_orient'])
                mano_hand_pose = np.array(mano_data['pose'])
                mano_betas = np.array(mano_data['betas'])
                mano_transl = np.array(mano_data['transl'])
                obj_pose = np.loadtxt(obj_p)
            elif i == 0:
                mano_global_orient = np.zeros((3, ))
                mano_hand_pose = np.zeros((45))
                mano_betas = np.zeros((10, ))
                mano_transl = np.zeros((3, ))
                obj_pose = np.eye(4)
            else:
                raise ValueError(f"Mano or obj pose file does not exist: {mano_p} or {obj_p}")

        else:
            mano_global_orient = np.zeros((3, ))
            mano_hand_pose = np.zeros((45))
            mano_betas = np.zeros((10, ))
            mano_transl = np.zeros((3, ))
            obj_pose = np.eye(4)

        mano_global_orient_ls.append(mano_global_orient)
        mano_hand_pose_ls.append(mano_hand_pose)
        mano_betas_ls.append(mano_betas)
        mano_transl_ls.append(mano_transl)
        obj_pose_ls.append(obj_pose)

        break_num = 40000
        if i > break_num:
            break

    rgb_p_ls = np.array(rgb_p_ls)[:len(mask_uv_ls)]
    timestamp_ls = timestamp_ls[:len(mask_uv_ls)]
    mmpose_score_ls = np.array(mmpose_score_ls)
    wilor_kpt2d_ls = np.array(wilor_kpt2d_ls)
    cam_extr_ls = np.array(cam_extr_ls)

    mano_global_orient_ls = np.array(mano_global_orient_ls)
    mano_hand_pose_ls = np.array(mano_hand_pose_ls)
    mano_betas_ls = np.array(mano_betas_ls)
    mano_transl_ls = np.array(mano_transl_ls)
    obj_pose_ls = np.array(obj_pose_ls)

    mask_uv_ls = np.array(mask_uv_ls)
    confidence_ls = np.array(confidence_ls)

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
        mask_uv_ls,
        confidence_ls,
    )


def get_unordered_topk(values, topk=5):
    """
    values: (B, N)
    """
    values, indices = torch.topk(values, topk, largest=False, dim=-1)
    idx_tensor = torch.arange(indices.shape[0])[:, None].repeat(1, indices.shape[1])
    unordered_indices = indices[idx_tensor, torch.sort(indices, dim=-1).indices]
    return unordered_indices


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
                j_pt3d = triangulate_with_topK(j_cam_K_ls,
                                               j_cam_E_ls,
                                               j_wilor_kpt2d_ls,
                                               np.ones_like(j_mmpose_score_ls),
                                               topK=topk)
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
    v1 = v[:, face[:, 0]]  # (B, F, 3)
    v2 = v[:, face[:, 1]]  # (B, F, 3)
    v3 = v[:, face[:, 2]]  # (B, F, 3)

    face_normal = torch.cross(v2 - v1, v3 - v1, dim=-1)
    face_normal = torch.nn.functional.normalize(face_normal, dim=-1)  # (B, F, 3)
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
        o2h_vecs = o_pcd[:, None] - v[None]  # (N, V, 3)
        o2h_dist = torch.norm(o2h_vecs, dim=-1)  # (N, V)
        o2h_nn_idx = o2h_dist.argmin(dim=-1)  # (N,)
        h2o_nn_idx = o2h_dist.argmin(dim=0)  # (V,)

        o2h_vec = o2h_vecs[torch.arange(o2h_nn_idx.shape[0]), o2h_nn_idx]  # (N, 3)
        h2o_vec = o2h_vecs.permute(1, 0, 2)[torch.arange(h2o_nn_idx.shape[0]), h2o_nn_idx]  # (V, 3)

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


def cal_h2o_with_knn(v, hand_normal, o_pcd):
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
        # o2h_vecs = o_pcd[:, None] - v[None]  # (N, V, 3)
        # o2h_dist = torch.norm(o2h_vecs, dim=-1)  # (N, V)
        # o2h_nn_idx = o2h_dist.argmin(dim=-1)  # (N,)
        # h2o_nn_idx = o2h_dist.argmin(dim=0)  # (V,)

        h2o_knn = knn_points(v[None], o_pcd[None], K=1)
        o2h_knn = knn_points(o_pcd[None], v[None], K=1)
        h2o_nn_idx = h2o_knn.idx[0, :, 0]
        o2h_nn_idx = o2h_knn.idx[0, :, 0]

        h2o_vec = o_pcd[h2o_nn_idx]  - v
        o2h_vec = o_pcd- v[o2h_nn_idx]  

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


def moving_average_1d(x, window_size=3):
    x_ = x[None, :]
    y = F.avg_pool1d(x_, kernel_size=window_size, stride=1, padding=window_size//2)
    return y[0]

def moving_average_multidim(x, window_size=3):
    n = x.shape[1]
    y = []
    for i in range(n):
        y.append(moving_average_1d(x[:, i], window_size))
    y = torch.stack(y, dim=1)
    return y

# def moving_average_multidim(x, window_size=3):
#     return x


def avg_data_n_times(x, n=2, is_rot=False):
    for _ in range(n):
        # x = avg_valid_data(x, mask=None, window_size=3, is_rot=is_rot)
        try:
            x = avg_data_1_time(x, window_size=3, is_rot=is_rot)
        except:
            x = x
            print("average failed")
    return x

def avg_data_1_time(x, window_size=3, is_rot=False):
    idx_tensor = torch.arange(window_size//2, x.shape[0] - window_size//2, device=x.device)
    idx_tensor2 = torch.arange(-window_size//2, window_size//2+1, device=x.device)
    n = window_size//2
    if is_rot:
        before_x = x[:n]
        after_x = x[-n:]
        r = roma.rotvec_to_unitquat(x)
        idx_tensor = idx_tensor[:, None] + idx_tensor2[None, :]
        mid_r = r[idx_tensor]
        mid_r = average_quaternion_batch(mid_r)
        mid_r = roma.unitquat_to_rotvec(mid_r)
        new_r = torch.cat([before_x, mid_r, after_x], dim=0)
        return new_r
    else:
        before_x = x[:n]
        after_x = x[-n:]
        idx_tensor = idx_tensor[:, None] + idx_tensor2[None, :]
        mid_x = x[idx_tensor]
        mid_x = torch.mean(mid_x, dim=1)
        new_x = torch.cat([before_x, mid_x, after_x], dim=0)
        return new_x

def avg_valid_data(x, mask=None, window_size=3, is_rot=False):
    if mask is None:
        mask = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
    if is_rot:
        r = roma.rotvec_to_unitquat(x)
        new_r = []
        for i in range(x.shape[0]):
            if i < window_size//2 or i > x.shape[0] - window_size//2:
                new_r.append(r[i])
            else:
                i_r_ls = r[i-window_size//2:i+window_size//2+1]
                i_m_ls = mask[i-window_size//2:i+window_size//2+1]
                i_r_ls = i_r_ls[i_m_ls]
                i_r_avg = average_quaternion_torch(i_r_ls)
                new_r.append(i_r_avg)
        new_r = torch.stack(new_r, dim=0)
        new_r = roma.unitquat_to_rotvec(new_r)
        return new_r
    else:
        new_x = []
        for i in range(x.shape[0]):
            if i < window_size//2 or i > x.shape[0] - window_size//2:
                new_x.append(x[i])
            else:
                i_x_ls = x[i-window_size//2:i+window_size//2+1]
                i_m_ls = mask[i-window_size//2:i+window_size//2+1]
                i_x_ls = i_x_ls[i_m_ls]
                i_x_avg = torch.mean(i_x_ls, dim=0)
                new_x.append(i_x_avg)
        new_x = torch.stack(new_x, dim=0)
        return new_x


def load_gravity(img_dir):
    gravity_ls = glob.glob(os.path.join(img_dir, "k4a_000050215012", "desk2cam_rt", "*.txt"))
    gravity = np.loadtxt(gravity_ls[0])
    gravity = -gravity[:3, 2]
    return gravity
        

def run_optim_mano(
    k4a_data_dt,
    other_data_dt,
    pressure_data_dt,
    obj_pcd,
    device,
    op_step=300,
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
    init_mano_pose_pca = torch.einsum('bj,jk->bk', init_mano_pose_pca,
                                      torch.linalg.inv(pca_mat_device @ pca_mat_device.T))

    op_global_orient = init_mano_global_orient.requires_grad_(True)
    op_pose_pca = init_mano_pose_pca.requires_grad_(True)
    op_transl = init_mano_transl.requires_grad_(True)

    w1 = torch.zeros([len(other_data_dt[0]["rgb_p_ls"])]).to(device).float().requires_grad_(True)
    w2 = torch.zeros([len(other_data_dt[1]["rgb_p_ls"])]).to(device).float().requires_grad_(True)
    w3 = torch.zeros([len(other_data_dt[2]["rgb_p_ls"])]).to(device).float().requires_grad_(True)
    w_ls = [w1, w2, w3]

    # obj_pose = obj_pose.requires_grad_(True)
    op_pose_obj_rq_ls = roma.rotmat_to_unitquat(obj_pose[:, :3, :3]).requires_grad_(True)
    op_pose_obj_t_ls = obj_pose[:, :3, 3].clone().detach().requires_grad_(True)

    optimizer = torch.optim.Adam(
        [
            # {"params": op_global_orient, "lr": 0.01},
            {
                "params": op_pose_pca,
                "lr": 0.01
            },
            # {"params": op_transl, "lr": 0.001},
            {
                "params": w1,
                "lr": 3e-2
            },
            {
                "params": w2,
                "lr": 3e-2
            },
            {
                "params": w3,
                "lr": 3e-2
            },
            {
                "params": op_pose_obj_rq_ls,
                "lr": 3e-5
            },
            {
                "params": op_pose_obj_t_ls,
                "lr": 0.03
            },
        ],
        lr=0.001,
    )

    log_step_num = 299
    log_iter_num = 100
    rgb_p_ls = k4a_data_dt[0]["rgb_p_ls"]
    log_src_img_ls = [[] for _ in range(len(k4a_data_dt) + len(other_data_dt))]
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
            log_src_img_ls[n + len(k4a_data_dt)].append(rgb)
    log_src_img_ls = np.array(log_src_img_ls)

    for i in range(op_step):
        # if i == int(op_step * 0.3):
        #     for p in optimizer.param_groups:
        #         p["lr"] = p["lr"] * 0.3
        # elif i == int(op_step * 0.6):
        #     for p in optimizer.param_groups:
        #         p["lr"] = p["lr"] * 0.1

        if i % log_iter_num == 0:
            log_img_ls = log_src_img_ls.copy()

        pose_hand = torch.cat([op_global_orient, op_pose_pca], dim=-1)
        sm_pose_hand = pose_hand.clone()
        sm_pose_hand_1 = avg_data_n_times(sm_pose_hand[:, :3], n=2, is_rot=True)
        sm_pose_hand_2 = avg_data_n_times(sm_pose_hand[:, 3:], n=2, is_rot=False)
        sm_pose_hand = torch.cat([sm_pose_hand_1, sm_pose_hand_2], dim=-1)

        # sm_pose_hand[1:-1] = (sm_pose_hand[0:-2] + sm_pose_hand[2:]) / 2
        sm_transl = op_transl.clone()
        sm_transl = avg_data_n_times(sm_transl, n=2, is_rot=False)
        # sm_transl = moving_average_multidim(sm_transl, window_size=5)
        # sm_transl[1:-1] = (sm_transl[0:-2] + sm_transl[2:]) / 2

        vert, joint = mano_layer_pca(
            th_pose_coeffs=sm_pose_hand,
            th_betas=init_mano_betas,
            th_trans=sm_transl,
        )

        pose_obj_rq_ls = op_pose_obj_rq_ls / (torch.norm(op_pose_obj_rq_ls, dim=-1, keepdim=True) + 1e-8)
        pose_obj_rm_ls = roma.unitquat_to_rotmat(pose_obj_rq_ls)
        pose_obj_rv_ls = roma.rotmat_to_rotvec(pose_obj_rm_ls)
        sm_pose_obj_rv_ls = pose_obj_rv_ls.clone()
        sm_pose_obj_rv_ls = avg_data_n_times(sm_pose_obj_rv_ls, n=2, is_rot=True)
        # sm_pose_obj_rv_ls[1:-1] = (sm_pose_obj_rv_ls[0:-2] + sm_pose_obj_rv_ls[2:]) / 2
        sm_pose_obj_t_ls = op_pose_obj_t_ls.clone()
        sm_pose_obj_t_ls = avg_data_n_times(sm_pose_obj_t_ls, n=2, is_rot=False)
        # sm_pose_obj_t_ls[1:-1] = (sm_pose_obj_t_ls[0:-2] + sm_pose_obj_t_ls[2:]) / 2
        sm_pose_obj_rm_ls = roma.rotvec_to_rotmat(sm_pose_obj_rv_ls)
        padding_tensor = torch.tensor([0, 0, 0, 1],
                                      device=pose_obj_rq_ls.device)[None,
                                                                    None, :].repeat(op_pose_obj_rq_ls.shape[0], 1, 1)
        sm_pose_obj_rt_ls = torch.cat([sm_pose_obj_rm_ls, sm_pose_obj_t_ls[:, :, None]], dim=-1)
        sm_pose_obj_rt_ls = torch.cat([sm_pose_obj_rt_ls, padding_tensor], dim=-2)
        o_pcd = torch.einsum('fij,nj->fni', sm_pose_obj_rt_ls[:, :3, :3], obj_pcd) + sm_pose_obj_rt_ls[:, :3, 3][:, None]

        loss_phy = {}
        # region [physics]
        ## penetration
        hand_normal = cal_hand_normal(vert, face)
        penetration, o2h_vec, h2o_vec = cal_h2o(vert, hand_normal, o_pcd.clone().detach())

        penetration = torch.relu(-penetration)
        pene_mask = penetration > 0
        penetration = penetration * pene_mask
        penetration_ = penetration**2
        penetration_valid = penetration[pene_mask]
        loss_penetration = torch.mean(penetration_)
        loss_phy["penetration"] = loss_penetration

        ## non-contact
        p_act_mask = k4a_pressure > 30
        anchor, direction = batch_vert_to_pressure_anchor(vert)
        a2o_vec = h2o_vec[:, VERT2PRESSURE_INDEX] * VERT2PRESSURE_WEIGHT_PTH[None, :, :, None].to(h2o_vec.device)
        a2o_vec = a2o_vec.sum(dim=-2)
        a2o_dist = torch.abs(torch.sum(a2o_vec * direction, dim=-1))

        dist_mask1 = a2o_dist < 10
        dist_mask2 = a2o_dist > 0
        mask = p_act_mask & dist_mask1 & dist_mask2
        a2o_dist = a2o_dist * mask
        a2o_dist_valid = a2o_dist[mask]
        loss_a2o_dist = torch.mean(a2o_dist)
        loss_phy["anchor2o"] = loss_a2o_dist
        # endregion

        loss_hand_2d = {}
        loss_obj_2d = {}
        loss_time_hand = {}
        loss_time_obj = {}

        for n in k4a_data_dt:
            # region [hand]
            # calc joint 2d
            n_joint_cam_k4a = torch.einsum('fij,fnj->fni', k4a_data_dt[n]["cam_E"][:, :3, :3],
                                           joint) + k4a_data_dt[n]["cam_E"][:, :3, 3][:, None]
            n_joint_proj_k4a = torch.einsum('ij,fnj->fni', k4a_data_dt[n]["cam_K"], n_joint_cam_k4a)
            n_joint_proj_k4a = n_joint_proj_k4a[:, :, :2] / n_joint_proj_k4a[:, :, 2:]
            k4a_data_dt[n]["proj_kpt2d_ls"] = n_joint_proj_k4a

            # calc joint 2d loss
            n_error_k4a = torch.norm(n_joint_proj_k4a - k4a_data_dt[n]["wilor_kpt2d_ls"], dim=-1)
            n_error_k4a_weighted = n_error_k4a * k4a_data_dt[n]["mmpose_score_ls"]**2
            loss_hand_2d[f"k4a_{n}"] = n_error_k4a_weighted.mean()
            k4a_data_dt[n]["error_kpt2d"] = n_error_k4a

            # calc joint 2d time loss
            n_error_time_hand = n_joint_proj_k4a[1:-1] - (n_joint_proj_k4a[0:-2] + n_joint_proj_k4a[2:]) / 2
            n_error_time_hand = torch.norm(n_error_time_hand, dim=-1)
            loss_time_hand[f"k4a_{n}"] = n_error_time_hand.mean()
            # loss_time_hand_ls.append(loss_time_hand)

            # for viz
            n_v_cam_k4a = torch.einsum('fij,fnj->fni', k4a_data_dt[n]["cam_E"][:, :3, :3],
                                       vert) + k4a_data_dt[n]["cam_E"][:, :3, 3][:, None]
            k4a_data_dt[n]["cam_hand_vert_ls"] = n_v_cam_k4a

            n_anchor, n_anchor_direction = batch_vert_to_pressure_anchor(n_v_cam_k4a)
            n_anchor_2d = torch.einsum('ij,baj->bai', k4a_data_dt[n]["cam_K"], n_anchor)
            n_anchor_2d = n_anchor_2d[:, :, :2] / n_anchor_2d[:, :, 2:]
            k4a_data_dt[n]["anchor_2d_ls"] = n_anchor_2d
            # endregion

            # region [obj]
            # calc obj 2d
            n_obj_cam_k4a = torch.einsum('fij,fnj->fni', k4a_data_dt[n]["cam_E"][:, :3, :3],
                                         o_pcd) + k4a_data_dt[n]["cam_E"][:, :3, 3][:, None]
            n_obj_proj_k4a = torch.einsum('ij,fnj->fni', k4a_data_dt[n]["cam_K"], n_obj_cam_k4a)
            n_obj_proj_k4a = n_obj_proj_k4a[:, :, :2] / n_obj_proj_k4a[:, :, 2:]
            k4a_data_dt[n]["proj_obj_2d_ls"] = n_obj_proj_k4a

            # calc obj 2d loss
            n_obj_mask2proj_idx = nearest_neighbor_pth(k4a_data_dt[n]["mask_uv_ls"], n_obj_proj_k4a)
            idx_tensor = torch.arange(n_obj_mask2proj_idx.shape[0])[:, None].repeat(1, n_obj_mask2proj_idx.shape[1])
            n_mask2proj_diff = n_obj_proj_k4a[idx_tensor, n_obj_mask2proj_idx] - k4a_data_dt[n]["mask_uv_ls"]
            n_mask2proj_error = torch.norm(n_mask2proj_diff, dim=-1)
            n_weight = get_weight_from_dist(n_mask2proj_error)  
            n_mask2proj_error = n_mask2proj_error * k4a_data_dt[n]["confidence_ls"][:, None]**2
            n_mask2proj_error = n_mask2proj_error * n_weight
            loss_obj_2d[f"k4a_{n}"] = n_mask2proj_error.mean()

            # calc obj 2d time loss
            # n_error_time_obj = n_obj_proj_k4a[1:-1] - (n_obj_proj_k4a[0:-2] + n_obj_proj_k4a[2:]) / 2
            # n_error_time_obj = torch.norm(n_error_time_obj, dim=-1)
            # loss_time_obj = n_error_time_obj.mean()
            # loss_time_obj_ls.append(loss_time_obj)

            # for viz
            k4a_data_dt[n]["cam_obj_vert_ls"] = n_obj_cam_k4a

        # calc hand time loss
        # n_error_time_pose = op_pose_pca[1:-1] - (op_pose_pca[0:-2] + op_pose_pca[2:]) / 2
        # n_error_time_pose = torch.norm(n_error_time_pose, dim=-1)
        # loss_time_pose = n_error_time_pose.mean()
        # loss_time_hand[f"k4a_pose"] = loss_time_pose

        n_error_time_obj_rv = pose_obj_rv_ls[1:-1] - (pose_obj_rv_ls[0:-2] + pose_obj_rv_ls[2:]) / 2
        n_error_time_obj_rv = torch.norm(n_error_time_obj_rv, dim=-1)
        loss_time_obj_rv = n_error_time_obj_rv.mean()
        loss_time_obj[f"k4a_R"] = loss_time_obj_rv

        n_error_time_obj_t = op_pose_obj_t_ls[1:-1] - (op_pose_obj_t_ls[0:-2] + op_pose_obj_t_ls[2:]) / 2
        n_error_time_obj_t = torch.norm(n_error_time_obj_t, dim=-1)
        loss_time_obj_t = n_error_time_obj_t.mean()
        loss_time_obj[f"k4a_t"] = loss_time_obj_t
        # endregion

        other_HO_pose_dt = {}
        for n in other_data_dt:
            # region [interpolation]
            # calc weight
            n_w_s = torch.sigmoid(w_ls[n])
            n_w_s = torch.nan_to_num(n_w_s, 0.5)
            normal_dist = torch.distributions.Normal(n_w_s[:, None], 0.093)
            if other_data_dt[n]["nearset_idx"].shape[1] == 3:
                x = torch.tensor([0, 0.5, 1], device=n_w_s.device)
            else:
                x = torch.tensor([0, 0.25, 0.5, 0.75, 1], device=n_w_s.device)
            x = x[None, :].repeat(n_w_s.shape[0], 1)
            n_weight = normal_dist.log_prob(x).exp()
            n_weight = n_weight / (n_weight.sum(dim=-1, keepdim=True) + 1e-8)

            # interp hand pose
            nearset_pose_hand = sm_pose_hand[other_data_dt[n]["nearset_idx"]]  # (f, topk, n_pca+3)
            nearset_transl_hand = sm_transl[other_data_dt[n]["nearset_idx"]]  # (f, topk, 3)
            nearset_global_orient_hand = nearset_pose_hand[:, :, :3]
            nearset_joint_hand = nearset_pose_hand[:, :, 3:]
            if n == 0:
                nearset_pose_hand = nearset_pose_hand.clone().detach()
                nearset_transl_hand = nearset_transl_hand.clone().detach()
            n_mano_global_orient_interp = average_rotvec_torch_batch(nearset_global_orient_hand, n_weight)
            n_mano_joint_interp = torch.einsum('fki,fk->fi', nearset_joint_hand, n_weight)
            n_mano_pose_interp = torch.cat([n_mano_global_orient_interp, n_mano_joint_interp], dim=-1)
            n_op_transl_interp = torch.einsum('fki,fk->fi', nearset_transl_hand, n_weight)
            n_mano_betas_interp = init_mano_betas[[0]].repeat(n_mano_pose_interp.shape[0], 1)

            n_hand_vert_interp, n_hand_joint_interp = mano_layer_pca(
                th_pose_coeffs=n_mano_pose_interp,
                th_betas=n_mano_betas_interp,
                th_trans=n_op_transl_interp,
            )

            # interp obj pose
            nearset_pose_obj_rv = sm_pose_obj_rv_ls[other_data_dt[n]["nearset_idx"]]  # (f, topk, 3)
            nearset_pose_obj_t = sm_pose_obj_t_ls[other_data_dt[n]["nearset_idx"]]  # (f, topk, 3)
            if n == 0:
                nearset_pose_obj_rv = nearset_pose_obj_rv.clone().detach()
                nearset_pose_obj_t = nearset_pose_obj_t.clone().detach()
            n_pose_obj_rv_interp = average_rotvec_torch_batch(nearset_pose_obj_rv, n_weight)
            n_pose_obj_rm_interp = roma.rotvec_to_rotmat(n_pose_obj_rv_interp)
            # zj
            n_pose_obj_t_interp = torch.einsum('fki,fk->fi', nearset_pose_obj_t, n_weight)
            n_pose_obj_rt_interp = torch.cat([n_pose_obj_rm_interp, n_pose_obj_t_interp[:, :, None]], dim=-1)
            padding_tensor = torch.tensor([0, 0, 0, 1], device=n_pose_obj_rt_interp.device)[None, None, :].repeat(
                n_pose_obj_rt_interp.shape[0], 1, 1)
            n_pose_obj_rt_interp = torch.cat([n_pose_obj_rt_interp, padding_tensor], dim=-2)
            n_obj_pcd = torch.einsum('fij,nj->fni', n_pose_obj_rt_interp[:, :3, :3],
                                     obj_pcd) + n_pose_obj_rt_interp[:, :3, 3][:, None]

            n_mano_pose45_interp = torch.einsum('bi,ij->bj', n_mano_pose_interp[:, 3:].clone().detach(), pca_mat_device)
            n_mano_global_orient_interp = n_mano_pose_interp[:, :3]
            other_HO_pose_dt[f"{n}_pose"] = n_mano_pose45_interp
            other_HO_pose_dt[f"{n}_global_orient"] = n_mano_global_orient_interp
            other_HO_pose_dt[f"{n}_transl"] = n_op_transl_interp
            other_HO_pose_dt[f"{n}_betas"] = n_mano_betas_interp
            other_HO_pose_dt[f"{n}_obj"] = n_pose_obj_rt_interp
            # endregion

            # region [hand]
            # calc joint 2d
            n_joint_cam_other = torch.einsum('fij,fnj->fni', other_data_dt[n]["cam_E"][:, :3, :3],
                                             n_hand_joint_interp) + other_data_dt[n]["cam_E"][:, :3, 3][:, None]
            n_joint_proj_other = torch.einsum('ij,fnj->fni', other_data_dt[n]["cam_K"], n_joint_cam_other)
            n_joint_proj_other = n_joint_proj_other[:, :, :2] / n_joint_proj_other[:, :, 2:]
            other_data_dt[n]["proj_kpt2d_ls"] = n_joint_proj_other

            # calc joint 2d loss
            n_error_other = torch.norm(n_joint_proj_other - other_data_dt[n]["wilor_kpt2d_ls"], dim=-1)
            n_error_other_weighted = n_error_other * other_data_dt[n]["mmpose_score_ls"]**2
            loss_joint = n_error_other_weighted.mean()
            loss_hand_2d[f"other_{n}"] = loss_joint
            other_data_dt[n]["error_kpt2d"] = n_error_other

            # calc joint 2d time loss
            n_error_time_hand = n_joint_proj_other[1:-1] - (
                (n_joint_proj_other[0:-2] + n_joint_proj_other[2:]) / 2).clone().detach()
            n_error_time_hand = torch.norm(n_error_time_hand, dim=-1)
            loss_time_hand[f"other_{n}_pose"] = n_error_time_hand.mean()
            # n_error_time_pose = n_mano_pose_interp[1:-1] - ((n_mano_pose_interp[0:-2] + n_mano_pose_interp[2:]) / 2).clone().detach()
            # n_error_time_pose = torch.norm(n_error_time_pose, dim=-1)
            # loss_time_pose = n_error_time_pose.mean()
            # loss_time_hand[f"other_{n}_pose"] = loss_time_pose

            # for viz
            n_v_cam_other = torch.einsum('fij,fnj->fni', other_data_dt[n]["cam_E"][:, :3, :3],
                                         n_hand_vert_interp) + other_data_dt[n]["cam_E"][:, :3, 3][:, None]
            other_data_dt[n]["cam_hand_vert_ls"] = n_v_cam_other

            n_anchor, n_anchor_direction = batch_vert_to_pressure_anchor(n_v_cam_other)
            n_anchor_2d = torch.einsum('ij,baj->bai', other_data_dt[n]["cam_K"], n_anchor)
            n_anchor_2d = n_anchor_2d[:, :, :2] / n_anchor_2d[:, :, 2:]
            other_data_dt[n]["anchor_2d_ls"] = n_anchor_2d
            # endregion

            # region [obj]
            # calc obj 2d
            n_obj_cam_other = torch.einsum('fij,fnj->fni', other_data_dt[n]["cam_E"][:, :3, :3],
                                           n_obj_pcd) + other_data_dt[n]["cam_E"][:, :3, 3][:, None]
            n_obj_proj_other = torch.einsum('ij,fnj->fni', other_data_dt[n]["cam_K"], n_obj_cam_other)
            n_obj_proj_other = n_obj_proj_other[:, :, :2] / n_obj_proj_other[:, :, 2:]
            other_data_dt[n]["proj_obj_2d_ls"] = n_obj_proj_other

            # calc obj 2d loss
            n_obj_mask2proj_idx = nearest_neighbor_pth(other_data_dt[n]["mask_uv_ls"], n_obj_proj_other)
            idx_tensor = torch.arange(n_obj_mask2proj_idx.shape[0])[:, None].repeat(1, n_obj_mask2proj_idx.shape[1])
            n_mask2proj_diff = n_obj_proj_other[idx_tensor, n_obj_mask2proj_idx] - other_data_dt[n]["mask_uv_ls"]
            n_mask2proj_error = torch.norm(n_mask2proj_diff, dim=-1)
            n_weight = get_weight_from_dist(n_mask2proj_error)
            n_mask2proj_error = n_mask2proj_error * other_data_dt[n]["confidence_ls"][:, None]**2
            n_mask2proj_error = n_mask2proj_error * n_weight
            loss_obj = n_mask2proj_error.mean()
            loss_obj_2d[f"other_{n}"] = loss_obj

            # calc obj 2d time loss
            # n_error_time_obj_rv = n_obj_proj_other[1:-1] - ((n_obj_proj_other[0:-2] + n_obj_proj_other[2:]) / 2).clone().detach()
            # n_error_time_obj_rv = torch.norm(n_error_time_obj_rv, dim=-1)
            # loss_time_obj = n_error_time_obj_rv.mean()
            # loss_time_obj_ls.append(loss_time_obj)
            n_error_time_obj_rv = n_pose_obj_rv_interp[1:-1] - (
                (n_pose_obj_rv_interp[0:-2] + n_pose_obj_rv_interp[2:]) / 2).clone().detach()
            n_error_time_obj_rv = torch.norm(n_error_time_obj_rv, dim=-1)
            loss_time_obj_rv = n_error_time_obj_rv.mean()
            loss_time_obj[f"other_{n}_R"] = loss_time_obj_rv

            n_error_time_obj_t = n_pose_obj_t_interp[1:-1] - (
                (n_pose_obj_t_interp[0:-2] + n_pose_obj_t_interp[2:]) / 2).clone().detach()
            n_error_time_obj_t = torch.norm(n_error_time_obj_t, dim=-1)
            loss_time_obj_t = n_error_time_obj_t.mean()
            loss_time_obj[f"other_{n}_t"] = loss_time_obj_t

            # for viz
            other_data_dt[n]["cam_obj_vert_ls"] = n_obj_cam_other
            # endregion

        loss_k4a_hand = loss_hand_2d["k4a_0"] + \
                        loss_hand_2d["k4a_1"] + \
                        loss_hand_2d["k4a_2"] + \
                        loss_hand_2d["k4a_3"] + \
                        loss_hand_2d["k4a_4"] + \
                        loss_hand_2d["k4a_5"]

        loss_other_hand =   loss_hand_2d["other_0"] + \
                            loss_hand_2d["other_1"] + \
                            loss_hand_2d["other_2"]

        loss_k4a_obj =  loss_obj_2d["k4a_0"] + \
                        loss_obj_2d["k4a_1"] + \
                        loss_obj_2d["k4a_2"] + \
                        loss_obj_2d["k4a_3"] + \
                        loss_obj_2d["k4a_4"] + \
                        loss_obj_2d["k4a_5"]

        loss_other_obj =    loss_obj_2d["other_0"] + \
                            loss_obj_2d["other_1"] + \
                            loss_obj_2d["other_2"]

        # loss_k4a_time_hand = loss_time_hand["k4a_0"] + \
        #                      loss_time_hand["k4a_1"] + \
        #                      loss_time_hand["k4a_2"] + \
        #                      loss_time_hand["k4a_3"] + \
        #                      loss_time_hand["k4a_4"] + \
        #                      loss_time_hand["k4a_5"]

        # loss_other_time_hand = loss_time_hand["other_0_pose"] + \
        #                        loss_time_hand["other_1_pose"] + \
        #                        loss_time_hand["other_2_pose"]

        # loss_k4a_time_obj_rv = loss_time_obj["k4a_R"]
        # loss_k4a_time_obj_t = loss_time_obj["k4a_t"]

        # loss_other_time_obj_rv = loss_time_obj["other_0_R"] + \
        #                         loss_time_obj["other_1_R"] + \
        #                         loss_time_obj["other_2_R"]

        # loss_other_time_obj_t = loss_time_obj["other_0_t"] + \
        #                         loss_time_obj["other_1_t"] + \
        #                         loss_time_obj["other_2_t"]


        loss = loss_k4a_hand + \
               loss_other_hand * 0.3 + \
               loss_k4a_obj + \
               loss_other_obj + \
               loss_phy["penetration"] * 0.3 + \
               loss_phy["anchor2o"] * 0.3
            #    loss_k4a_time_hand * 0.1 + \
            #    loss_other_time_hand * 0.1 + \
            #    loss_k4a_time_obj_rv * 0.6 + \
            #    loss_k4a_time_obj_t * 0.6 + \
            #    loss_other_time_obj_rv * 0.03 + \
            #    loss_other_time_obj_t * 0.03 + \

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
            max_norm=10
        )
        optimizer.step()

        # break

        if i % log_iter_num == 0 or i == op_step - 1:
            info = f"iter: {i} loss: {loss.item():.2f}"
            info += f"\n\thand2d: "
            for i, (k, v) in enumerate(loss_hand_2d.items()):
                if i == 6:
                    info += " |"
                info += f" {v.item():.2f} "
            info += f"\n\tobj2d:  "
            for i, (k, v) in enumerate(loss_obj_2d.items()):
                if i == 6:
                    info += " |"
                info += f" {v.item():.2f} "
            info += f"\n\ttime_hand: "
            for i, (k, v) in enumerate(loss_time_hand.items()):
                if i == 6:
                    info += " |"
                info += f" {v.item():.2f} "
            info += f"\n\ttime_obj:  "
            for i, (k, v) in enumerate(loss_time_obj.items()):
                if i == 2:
                    info += " |"
                info += f" {v.item():.2f} "
            info += f"\n\tpenetration: {loss_phy['penetration'].item():.2f}\tanchor2o: {loss_phy['anchor2o'].item():.2f}"
            info += f"\n\tpenetration: ({penetration_valid.mean().item():.2f}, {penetration_valid.max().item():.2f})\tanchor2o: ({a2o_dist_valid.mean().item():.2f}, {a2o_dist_valid.max().item():.2f})"
            print(info)

            for n in k4a_data_dt:
                for mi, m in enumerate(range(0, len(rgb_p_ls), log_step_num)):
                    render = RGBRenderer(
                        resolution=(log_img_ls[n][mi].shape[1], log_img_ls[n][mi].shape[0]),
                        intrinsic_matrix=k4a_data_dt[n]["cam_K"].clone().detach().cpu().numpy(),
                    )

                    mn_v_cam_k4a = k4a_data_dt[n]["cam_hand_vert_ls"][m].clone().detach().cpu().numpy()
                    mn_f = face.clone().detach().cpu().numpy()
                    # mn_o_cam_k4a = k4a_data_dt[n]["cam_o_ls"][m].clone().detach().cpu().numpy()
                    rendered_img, depth = render.get_rgb_img_for_meshes(
                        vertices_ls=[mn_v_cam_k4a],
                        faces_ls=[mn_f],
                        color_ls=[np.array([0.2, 0.1, 0.9])],
                    )
                    render.release()
                    mask = depth > 0
                    # log_img_ls[n][mi][mask] = (rendered_img[mask] * 0.5 + log_img_ls[n][mi][mask]).astype(np.uint8)
                    log_img_ls[n][mi][mask] = rendered_img[mask].astype(np.uint8)

                    nm_proj_k4a = k4a_data_dt[n]["proj_kpt2d_ls"][m].clone().detach().cpu().numpy()
                    nm_wilor_kpt2d = k4a_data_dt[n]["wilor_kpt2d_ls"][m].clone().detach().cpu().numpy()
                    # nm_pressure_anchor = k4a_data_dt[n]["anchor_2d_ls"][m].clone().detach().cpu().numpy()
                    # m_pressure = k4a_pressure[m]
                    # m_pressure_color = (m_pressure / (k4a_pressure.max(0).values + 1e-6)).clone().detach().cpu().numpy()
                    # m_pressure_color = np.sqrt(m_pressure_color)
                    # m_pressure_color = 0.1 + 0.9 * m_pressure_color
                    # m_pressure_color = (m_pressure_color * 255).astype(np.uint8)
                    # # log_img_ls[n][mi] = draw_kpt2d(log_img_ls[n][mi], nm_pressure_anchor, color=(m_pressure_color, m_pressure_color, m_pressure_color), size=20)

                    # dummy_img = np.zeros_like(log_img_ls[n][mi])
                    # for l in range(len(m_pressure_color)):
                    #     l_color = (int(m_pressure_color[l]), int(m_pressure_color[l]), int(m_pressure_color[l]))
                    #     dummy_img = cv2.circle(dummy_img,
                    #                            (int(nm_pressure_anchor[l, 0]), int(nm_pressure_anchor[l, 1])),
                    #                            radius=10,
                    #                            color=l_color,
                    #                            thickness=-1)
                    # # log_img_ls[n][mi] = (dummy_img * 0.5 + log_img_ls[n][mi] * 0.5).astype(np.uint8)
                    # log_img_ls[n][mi][dummy_img > 0] = dummy_img[dummy_img > 0]

                    nm_obj_proj = k4a_data_dt[n]["proj_obj_2d_ls"][m].clone().detach().cpu().numpy()
                    log_img_ls[n][mi] = draw_kpt2d(log_img_ls[n][mi], nm_obj_proj, color=(0, 255, 0), size=1)
                    log_img_ls[n][mi] = draw_kpt2d(log_img_ls[n][mi], nm_wilor_kpt2d, color=(0, 255, 255), size=7)
                    # log_img_ls[n][mi] = draw_kpt2d(log_img_ls[n][mi], nm_proj_k4a, color=(0, 0, 255), size=5)

            for n in other_data_dt:
                for mi, m in enumerate(range(0, len(rgb_p_ls), log_step_num)):
                    base_time = base_timestamp[m]
                    nearest_idx = (torch.abs(other_data_dt[n]["timestamp_ls"] - base_time)).argmin()

                    render = RGBRenderer(
                        resolution=(log_img_ls[n + len(k4a_data_dt)][mi].shape[1],
                                    log_img_ls[n + len(k4a_data_dt)][mi].shape[0]),
                        intrinsic_matrix=other_data_dt[n]["cam_K"].clone().detach().cpu().numpy(),
                    )
                    nm_v_other = other_data_dt[n]["cam_hand_vert_ls"][nearest_idx].clone().detach().cpu().numpy()
                    mn_f = face.clone().detach().cpu().numpy()
                    rendered_img, depth = render.get_rgb_img_for_meshes(
                        vertices_ls=[nm_v_other],
                        faces_ls=[mn_f],
                        color_ls=[np.array([0.2, 0.1, 0.9])],
                    )
                    render.release()
                    mask = depth > 0
                    # log_img_ls[n + len(k4a_data_dt)][mi][mask] = (rendered_img[mask] * 0.5 +
                    #                                               log_img_ls[n + len(k4a_data_dt)][mi][mask]).astype(
                    #                                                   np.uint8)
                    log_img_ls[n + len(k4a_data_dt)][mi][mask] = rendered_img[mask].astype(np.uint8)

                    nm_obj_proj = other_data_dt[n]["proj_obj_2d_ls"][nearest_idx].clone().detach().cpu().numpy()
                    log_img_ls[n + len(k4a_data_dt)][mi] = draw_kpt2d(log_img_ls[n + len(k4a_data_dt)][mi],
                                                                      nm_obj_proj,
                                                                      color=(0, 255, 0),
                                                                      size=1)

                    # nm_proj_other = other_data_dt[n]["proj_kpt2d_ls"][nearest_idx].clone().detach().cpu().numpy()
                    nm_wilor_kpt2d = other_data_dt[n]["wilor_kpt2d_ls"][nearest_idx].clone().detach().cpu().numpy()
                    log_img_ls[n+len(k4a_data_dt)][mi] = draw_kpt2d(log_img_ls[n+len(k4a_data_dt)][mi], nm_wilor_kpt2d, color=(0, 255, 255), size=7)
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
    sm_pose = torch.einsum('bi,ij->bj', sm_pose_hand[:, 3:].clone().detach(), pca_mat_device)

    k4a_HO_pose_dt = {}
    k4a_HO_pose_dt["global_orient"] = sm_pose_hand[:, :3]
    k4a_HO_pose_dt["pose"] = sm_pose
    k4a_HO_pose_dt["transl"] = sm_transl
    k4a_HO_pose_dt["betas"] = init_mano_betas
    k4a_HO_pose_dt["obj"] = sm_pose_obj_rt_ls

    return k4a_HO_pose_dt, other_HO_pose_dt


def run(img_dir, obj_pcd, device):
    camera_name_ls = natsort.natsorted(os.listdir(img_dir))
    camera_name_ls = [
        camera_name for camera_name in camera_name_ls if 'fisheye' not in camera_name and 'pressure' not in camera_name
    ]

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

    # data_ls = []
    # for camera_name in camera_name_ls:
    #     data_ls.append(load_camera_data(os.path.join(img_dir, camera_name)))

    with mp.Pool(mp.cpu_count()) as pool:
        data_ls = pool.map(load_camera_data, [os.path.join(img_dir, camera_name) for camera_name in camera_name_ls])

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
                'mask_uv_ls': data_ls[i][10],
                'confidence_ls': data_ls[i][11],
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
                'mask_uv_ls': data_ls[i][10],
                'confidence_ls': data_ls[i][11],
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

    obj_pcd = torch.from_numpy(obj_pcd).float().to(device)

    base_timestamp = k4a_data_dt[0]["timestamp_ls"]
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

    base_timestamp = k4a_data_dt[0]["timestamp_ls"]
    for j, other_data in other_data_dt.items():
        j_timestamp = other_data["timestamp_ls"]
        j_diff_timestamp = j_timestamp[:, None] - base_timestamp[None]
        j_diff_timestamp = torch.abs(j_diff_timestamp)
        j_topk_idx = get_unordered_topk(j_diff_timestamp, topk=5).cpu().numpy()
        other_data["nearset_idx"] = j_topk_idx
        # other_data["cam_E"] = other_data["cam_E"][j_topk_idx]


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

    gravity = load_gravity(img_dir)
    gravity = torch.from_numpy(gravity).float().to(device)

    k4a_HO_pose_dt, other_HO_pose_dt = run_optim_mano(
        k4a_data_dt,
        other_data_dt,
        pressure_data_dt,
        obj_pcd,
        device,
    )

    for i, k4a_data in k4a_data_dt.items():
        for i in range(len(k4a_data["rgb_p_ls"])):
            i_rgb_p = k4a_data["rgb_p_ls"][i]

            rt = k4a_data["cam_E"][i]
            mano_pose = k4a_HO_pose_dt["pose"][i]
            mano_global_orient = k4a_HO_pose_dt["global_orient"][i]
            mano_betas = k4a_HO_pose_dt["betas"][i]
            mano_transl = k4a_HO_pose_dt["transl"][i]
            obj = k4a_HO_pose_dt["obj"][i]

            new_mano_pose, new_mano_global_orient, new_mano_transl, new_mano_betas = apply_rt_to_mano(
                mano_pose[None], mano_global_orient[None], mano_transl[None], mano_betas[None], rt[None])

            new_obj = torch.einsum("ij,jk->ik", rt, obj)
            i_mano_pose = new_mano_pose[0].clone().detach().cpu().numpy()
            i_mano_global_orient = new_mano_global_orient[0].clone().detach().cpu().numpy()
            i_mano_transl = new_mano_transl[0].clone().detach().cpu().numpy()
            i_mano_betas = new_mano_betas[0].clone().detach().cpu().numpy()
            i_obj = new_obj.clone().detach().cpu().numpy()

            i_gravity = torch.einsum("ij,j->i", rt[:3, :3], gravity)
            i_gravity = i_gravity.clone().detach().cpu().numpy()

            save_dt = {
                "mano_pose": i_mano_pose.tolist(),
                "mano_global_orient": i_mano_global_orient.tolist(),
                "mano_betas": i_mano_betas.tolist(),
                "mano_transl": i_mano_transl.tolist(),
                "obj_pose": i_obj.tolist(),
                "gravity": i_gravity.tolist(),
            }
            save_p = i_rgb_p.replace("rgb", "pose_HO").replace(".jpg", ".json")

            # for k, v in save_dt.items():
            #     print(f"{k}: {np.array(v).shape}")
            # print(save_p)
            # break
            os.makedirs(os.path.dirname(save_p), exist_ok=True)
            with open(save_p, "w") as f:
                json.dump(save_dt, f, indent=4)

    for j, other_data in other_data_dt.items():
        for i in range(len(other_data["rgb_p_ls"])):
            i_rgb_p = other_data["rgb_p_ls"][i]

            rt = other_data["cam_E"][i]
            mano_pose = other_HO_pose_dt[f"{j}_pose"][i]
            mano_global_orient = other_HO_pose_dt[f"{j}_global_orient"][i]
            mano_betas = other_HO_pose_dt[f"{j}_betas"][i]
            mano_transl = other_HO_pose_dt[f"{j}_transl"][i]
            obj = other_HO_pose_dt[f"{j}_obj"][i]

            new_mano_pose, new_mano_global_orient, new_mano_transl, new_mano_betas = apply_rt_to_mano(
                mano_pose[None], mano_global_orient[None], mano_transl[None], mano_betas[None], rt[None])

            new_obj = torch.einsum("ij,jk->ik", rt, obj)
            i_mano_pose = new_mano_pose[0].clone().detach().cpu().numpy()
            i_mano_global_orient = new_mano_global_orient[0].clone().detach().cpu().numpy()
            i_mano_transl = new_mano_transl[0].clone().detach().cpu().numpy()
            i_mano_betas = new_mano_betas[0].clone().detach().cpu().numpy()
            i_obj = new_obj.clone().detach().cpu().numpy()

            i_gravity = torch.einsum("ij,j->i", rt[:3, :3], gravity)
            i_gravity = i_gravity.clone().detach().cpu().numpy()

            save_dt = {
                "mano_pose": i_mano_pose.tolist(),
                "mano_global_orient": i_mano_global_orient.tolist(),
                "mano_betas": i_mano_betas.tolist(),
                "mano_transl": i_mano_transl.tolist(),
                "obj_pose": i_obj.tolist(),
                "gravity": i_gravity.tolist(),
            }
            # print("exit here: rename the json file")
            # exit()
            save_p = i_rgb_p.replace("rgb", "pose_HO").replace(".jpg", ".json")

            # for k, v in save_dt.items():
            #     print(f"{k}: {np.array(v).shape}")
            # print(save_p)
            # break
            os.makedirs(os.path.dirname(save_p), exist_ok=True)
            with open(save_p, "w") as f:
                json.dump(save_dt, f, indent=4)


def check_out_of_image(pts2d, H, W, margin=0):
    """
    pts2d: (B, N, 2)
    H: 1080
    W: 1980
    """
    mask = (pts2d[:, :, 0] < margin) | (pts2d[:, :, 0] > W - margin) | (pts2d[:, :, 1] < margin) | (pts2d[:, :, 1]
                                                                                                    > H - margin)
    return mask


def apply_rt_to_mano(
    mano_pose,
    mano_global_orient,
    mano_transl,
    mano_betas,
    rt,
):
    mano_pose_coeffs = torch.cat([mano_global_orient, mano_pose], dim=1)
    base_v, base_j = mano_layer(
        th_pose_coeffs=mano_pose_coeffs,
        th_betas=mano_betas,
        th_trans=mano_transl,
    )

    j_transf = torch.einsum("fij,fkj->fki", rt[:, :3, :3], base_j) + rt[:, :3, 3][:, None, :]
    root_transl = j_transf[:, 0] / 1000

    base_mano_global_orient_mat = roma.rotvec_to_rotmat(mano_global_orient)
    new_global_orient = torch.einsum("fij,fjk->fik", rt[:, :3, :3], base_mano_global_orient_mat)
    new_global_orient = roma.rotmat_to_rotvec(new_global_orient)

    new_pose_coeffs = torch.cat([new_global_orient, mano_pose], dim=1)
    _new_v, _new_j = mano_layer(
        th_pose_coeffs=new_pose_coeffs,
        th_betas=mano_betas,
        th_trans=root_transl,
    )

    transl_offset = (j_transf[:, 0] - _new_j[:, 0]) / 1000

    new_transl = root_transl + transl_offset

    new_v, new_j = mano_layer(
        th_pose_coeffs=new_pose_coeffs,
        th_betas=mano_betas,
        th_trans=new_transl,
    )

    return (
        mano_pose,
        new_global_orient,
        new_transl,
        mano_betas,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--img_dir', type=str, default='')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    mano.to(args.device)
    mano_layer.to(args.device)
    mano_layer_pca.to(args.device)
    f2v_idx = f2v_idx.to(args.device)
    face = mano_layer_pca.th_faces

    split_name = os.path.basename(args.img_dir)
    split = split_name.split('_')
    if len(split) == 3:
        obj_name = split[-1]
    else:
        obj_name = split[-2] + '_' + split[-1]
    obj_name = obj_name + '_align.obj_fps_2048.npy'
    obj_pcd_path = os.path.join(
        "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/XElement_3D_Scanner", obj_name)
    obj_pcd = np.load(obj_pcd_path) * 1000

    # MANO2PRESSURE_MAT = torch.from_numpy(MANO2PRESSURE_MAT).float().to(args.device)
    run(args.img_dir, obj_pcd, args.device)


# CUDA_VISIBLE_DEVICES=2 python 2-2-2_optim_joint_HO.py --img_dir /mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Alex/Alex_grasp/1-0_split/split_0_cylinder_