import cv2
import numpy as np
import os
import sys
import time
from scipy.spatial.transform import Rotation as R
import natsort
import glob
import fpsample
import torch
import roma
import tqdm
import math
import multiprocessing as mp
import pandas as pd
from lib.camera_transf import CamTransfRt
from lib.camera_info import AZURE_KINECT, REALSENSE, SMART_PHONE, FISHEYE
from lib.viz_img import draw_kpt2d
from lib.pcl import nearest_neighbor_pth
from lib.camera_transf import CamTransfRt
from lib.avg_rot import average_quaternion_torch, average_quaternion_batch
from lib.fisheye_utils import canonical_to_fisheye_space_batch
from lib.utils.L0_spatial.average_rot_pth import average_quaternion_torch_batch, average_rotvec_torch_batch

fisheye_dist_coeffs = torch.from_numpy(FISHEYE['INSTA360']['DISTORTION'][:, 0]).float()

def fps_mask(mask, num_points=2048):
    UU, VV = np.meshgrid(np.arange(mask.shape[1]), np.arange(mask.shape[0]), indexing='xy')
    uv = np.stack([UU[mask > 0], VV[mask > 0]], axis=1)
    if len(uv) > num_points * 2:
        kdline_fps_samples_idx = fpsample.bucket_fps_kdline_sampling(uv, num_points, h=3)
        mask_fps = uv[kdline_fps_samples_idx]
        confidence = 1
    elif len(uv) > 512:
        a = num_points // len(uv)
        b = num_points % len(uv)
        index = [np.arange(uv.shape[0])] * a
        extra_index = np.random.choice(np.arange(uv.shape[0]), b, replace=False)
        index = np.concatenate([*index, extra_index], axis=0)
        mask_fps = uv[index]
        confidence = 0.5
    else:
        mask_fps = np.zeros((num_points, 2), dtype=np.int32)
        confidence = 0

    return mask_fps, confidence


def load_camera_data(camera_dir):
    rgb_dir = os.path.join(camera_dir, 'rgb')
    mask_dir = os.path.join(camera_dir, 'mask_obj2')
    cam_extr_dir = os.path.join(camera_dir, 'cam_extrinsic')
    timestamp_p = os.path.join(camera_dir, 'timestamp.txt')

    rgb_p_ls = natsort.natsorted(glob.glob(os.path.join(rgb_dir, '*.jpg')))
    timestamp_ls = np.loadtxt(timestamp_p)

    mask_uv_ls = []
    cam_extr_ls = []
    confidence_ls = []
    for i in range(len(rgb_p_ls)):
        mask_p = rgb_p_ls[i].replace('rgb', 'mask_obj2').replace('jpg', 'png')
        cam_extr_p = rgb_p_ls[i].replace('rgb', 'cam_extrinsic').replace('jpg', 'txt')
        if os.path.exists(mask_p) and os.path.exists(cam_extr_p):
            mask = cv2.imread(mask_p, -1) > 0
            mask_uv, confidence = fps_mask(mask)
            mask_uv_ls.append(mask_uv)
            confidence_ls.append(confidence)
            cam_extr_ls.append(np.loadtxt(cam_extr_p))
        else:
            mask_uv_ls.append(np.zeros((2048, 2), dtype=np.int32))
            confidence_ls.append(0)
            cam_extr_ls.append(np.eye(4))
            # print("*"*100)
            # print(f"mask or cam_extr not found: {mask_p} or {cam_extr_p}")

        if i == 40000:
            break

    mask_uv_ls = np.array(mask_uv_ls)
    confidence_ls = np.array(confidence_ls)
    cam_extr_ls = np.array(cam_extr_ls)
    rgb_p_ls = np.array(rgb_p_ls)[:len(mask_uv_ls)]
    timestamp_ls = timestamp_ls[:len(mask_uv_ls)]

    return rgb_p_ls, mask_uv_ls, confidence_ls, timestamp_ls, cam_extr_ls


def avg_data_n_times(x, n=2, is_rot=False):
    for _ in range(n):
        try:
            x = avg_data_1_time(x, window_size=3, is_rot=is_rot)
        except:
            x = x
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

def optim_step_1(
    obj_pcd,
    mask_uv_ls,
    confidence_ls,
    cam_E_ls,
    cam_K_ls,
    rgb_p_ls,
    init_pose,
    is_k4a,
    is_fisheye,
    iter_num=100,
    viz_path=None,
):
    time_start = time.time()
    rm = init_pose[None, :3, :3].clone().detach()
    op_rq = roma.rotmat_to_unitquat(rm).requires_grad_(True)
    op_t = init_pose[None, :3, 3].clone().detach().requires_grad_(True)

    cam_weight = is_k4a
    cam_weight[cam_weight==0] = 0.2
    
    op_cam_offset = torch.zeros([cam_E_ls.shape[0]-6, 3], device=op_rq.device, dtype=torch.float32).requires_grad_(True)

    optimizer = torch.optim.Adam(
        [
            {
                "params": op_rq,
                "lr": 0.003
            },
            {
                "params": op_t,
                "lr": 1
            },
            {
                "params": op_cam_offset,
                "lr": 1
            }
        ],
        lr=0.001
    )

    for i in range(iter_num):
        if i == iter_num // 2:
            optimizer.param_groups[0]["lr"] = 0.001
            optimizer.param_groups[1]["lr"] = 0.3
            optimizer.param_groups[2]["lr"] = 0.3

        unit_op_rq = op_rq / (torch.norm(op_rq, dim=-1, keepdim=True) + 1e-8)
        op_rt = torch.cat([roma.unitquat_to_rotmat(unit_op_rq), op_t[:, :, None]], dim=-1)
        fill_tensor = torch.tensor([0, 0, 0, 1], device=op_rt.device)[None, None, :].repeat(op_rt.shape[0], 1, 1)
        op_rt = torch.cat([op_rt, fill_tensor], dim=-2)


        op_rt_cam_c = torch.einsum('cij,cjk->cik', cam_E_ls, op_rt)
        op_rt_cam_c[6:, :3, 3] += op_cam_offset
        obj_pcd_transf = torch.einsum('cij,nj->cni', op_rt_cam_c[:, :3, :3], obj_pcd)
        obj_pcd_transf = obj_pcd_transf + op_rt_cam_c[:, None, :3, 3]

        # obj_pcd_transf[6:] += op_cam_offset[:, None]

        # region [fisheye]
        obj_pcd_transf[is_fisheye] = canonical_to_fisheye_space_batch(obj_pcd_transf[is_fisheye], fisheye_dist_coeffs.to(obj_pcd_transf.device))
        # endregion [fisheye]

        obj_proj_uv = torch.einsum('cij,cnj->cni', cam_K_ls, obj_pcd_transf)
        obj_proj_uv = obj_proj_uv[:, :, :2] / obj_proj_uv[:, :, 2:3]

        mask2proj_idx = nearest_neighbor_pth(mask_uv_ls, obj_proj_uv)
        idx_tensor = torch.arange(mask2proj_idx.shape[0])[:, None].repeat(1, mask2proj_idx.shape[1])
        mask2proj_obj_pcd = obj_proj_uv[idx_tensor, mask2proj_idx]
        mask2proj_diff = mask_uv_ls - mask2proj_obj_pcd
        mask2proj_error = torch.norm(mask2proj_diff, dim=-1) # (C, M)
        weight = get_weight_from_dist(mask2proj_error, dist_thresh=(5, 10))
        mask2proj_error = mask2proj_error * confidence_ls[:, None] * weight * cam_weight[:, None]

        loss_op_trans = torch.norm(op_cam_offset, dim=-1).mean()
        loss = torch.mean(mask2proj_error) + loss_op_trans * 1e-4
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

        if i == 0:
            loss_init = loss.item()

    # region [viz]
    if viz_path is not None:
        rgb_ls = []
        for i, rgb_p in enumerate(rgb_p_ls):
            rgb_ls.append(cv2.imread(rgb_p))

            rgb_ls[-1] = draw_kpt2d(rgb_ls[-1], mask_uv_ls[i], color=(0, 255, 0), size=1)
            rgb_ls[-1] = draw_kpt2d(rgb_ls[-1], obj_proj_uv[i], color=(0, 0, 255), size=1)
        
        rgb_cat_ls = []
        fisheye_cat_ls = []
        for k in range(0, len(rgb_ls), 3):
            rgb_cat_i_ls = []
            for j in range(3):
                if k+j < len(rgb_ls):
                    if not is_fisheye[k+j]:
                        rgb_cat_i_ls.append(rgb_ls[k+j])
                    else:
                        fisheye_cat_ls.append(rgb_ls[k+j])
                        rgb_cat_i_ls.append(np.zeros_like(rgb_ls[0]))
                else:
                    rgb_cat_i_ls.append(np.zeros_like(rgb_ls[0]))
            rgb_cat_i = np.concatenate(rgb_cat_i_ls, axis=1)
            rgb_cat_ls.append(rgb_cat_i)
        rgb_cat = np.concatenate(rgb_cat_ls, axis=0)
        os.makedirs(os.path.dirname(viz_path), exist_ok=True)
        cv2.imwrite(viz_path, rgb_cat)
        if len(fisheye_cat_ls) > 0:
            fisheye_cat = np.concatenate(fisheye_cat_ls, axis=0)
            cv2.imwrite(viz_path.replace(".jpg", "_fisheye.jpg"), fisheye_cat)
    # endregion [viz]

    time_end = time.time()
    info = f"consumed time: {time_end - time_start:.2f} loss_init: {loss_init:.3f} loss: {loss.item():.3f}"
    for i in range(op_cam_offset.shape[0]):
        f_op_cam_offset = op_cam_offset[i].clone()
        f_op_cam_offset = torch.nan_to_num(f_op_cam_offset, 1000)
        info += f" ({f_op_cam_offset[0].item():.1f}, {f_op_cam_offset[1].item():.1f}, {f_op_cam_offset[2].item():.1f})"
    print('\t', info)

    return op_rt[0], op_cam_offset



def get_smooth_rt(rq, t, n=2):
    sm_rq = avg_data_n_times(rq, n=n, is_rot=True)
    sm_rq = sm_rq / torch.norm(sm_rq, dim=-1, keepdim=True)
    sm_rm = roma.unitquat_to_rotmat(sm_rq)
    sm_t = avg_data_n_times(t, n=n, is_rot=False)
    sm_rt = torch.cat([sm_rm, sm_t[:, :, None]], dim=-1)
    padding_tensor = torch.tensor([0, 0, 0, 1], device=sm_rt.device)[None, None, :].repeat(sm_rt.shape[0], 1, 1)
    sm_rt = torch.cat([sm_rt, padding_tensor], dim=-2)
    return sm_rt


def get_nearset_n_timestamp(base_ts, other_ts, n=5):
    diff = other_ts[:, None] - base_ts[None, :]
    idx = torch.argsort(torch.abs(diff), dim=-1)[:, :n]
    nn_idx = torch.sort(idx, dim=-1, descending=False)[0]
    nn_dist = torch.gather(diff, dim=-1, index=nn_idx)
    return nn_idx, nn_dist

def optim_step_2(
    obj_pcd,
    obj_pose,
    k4a_mask_uv_ls,
    k4a_confidence_ls,
    k4a_cam_E_ls,
    k4a_cam_K_ls,
    k4a_rgb_p_ls,
    k4a_ts_ls,
    other_mask_uv_ls,
    other_confidence_ls,
    other_cam_E_ls,
    other_cam_K_ls,
    other_rgb_p_ls,
    other_ts_ls,
    other_offset_ls,
    iter_num=300,
):
    op_rq = roma.rotmat_to_unitquat(obj_pose[:, :3, :3]).requires_grad_(True)
    op_t = obj_pose[:, :3, 3].clone().detach().requires_grad_(True)
    op_time_offset_base = torch.zeros([len(other_ts_ls)], device=op_rq.device, dtype=torch.float32).requires_grad_(True)
    op_time_offset_each = [torch.zeros([len(other_ts_ls[i])], device=op_rq.device, dtype=torch.float32).requires_grad_(True) for i in range(len(other_ts_ls))]

    for i in range(len(other_cam_E_ls)):
        other_cam_E_ls[i] = other_cam_E_ls[i].to(obj_pose.device)
        other_cam_E_ls[i][:, :3, 3] += other_offset_ls[i]
    other_cam_E_ls = [fill_extrinsic(other_cam_E_ls[i]) for i in range(len(other_cam_E_ls))]
    op_other_cam_E_ls = [x.clone().detach() for x in other_cam_E_ls]
    op_other_cam_rq_ls = [roma.rotmat_to_unitquat(op_other_cam_E_ls[i][:, :3, :3]) for i in range(len(op_other_cam_E_ls))]
    op_other_cam_t_ls = [op_other_cam_E_ls[i][:, :3, 3] for i in range(len(op_other_cam_E_ls))]

    base_timestamp = k4a_ts_ls[0]

    optimizer = torch.optim.Adam(
        [
            {
                "params": op_rq,
                "lr": 0.003
            },
            {
                "params": op_t,
                "lr": 1
            },
            {
                "params": op_time_offset_base, # assume less then 3 frames (100ms)
                "lr": 0.001
            },
            {
                "params": op_time_offset_each, # assume less then 3 ms
                "lr": 0.01
            },
            {
                "params": op_other_cam_rq_ls,
                "lr": 0.00003
            },
            {
                "params": op_other_cam_t_ls,
                "lr": 0.3
            }
        ],
        lr=0.001
    )


    for iter_i in range(iter_num):
        # region [smooth obj pose & other cam extrinsic]
        sm_op_rt = get_smooth_rt(op_rq, op_t, n=2)
        sm_op_rv = roma.rotmat_to_rotvec(sm_op_rt[:, :3, :3])
        sm_op_t = sm_op_rt[:, :3, 3]


        sm_other_cam_E_ls = []
        for j in range(len(op_other_cam_E_ls)):
            i_sm_other_cam_E = get_smooth_rt(op_other_cam_rq_ls[j], op_other_cam_t_ls[j], n=2)
            sm_other_cam_E_ls.append(i_sm_other_cam_E)
        # endregion [smooth]

        # region [get interp obj pose for other cam]
        interp_op_rt_ls = []
        time_offset_base_ls = []
        time_offset_each_ls = []
        avg_time_offset_base_ls = []
        avg_time_offset_each_ls = []
        for j in range(len(other_ts_ls)):
            j_time_offset_base = (torch.nn.functional.sigmoid(op_time_offset_base[j]) - 0.5) * 2 * 0.1
            j_time_offset_each = (torch.nn.functional.sigmoid(op_time_offset_each[j]) - 0.5) * 2 * 0.01
            j_other_ts = other_ts_ls[j] + j_time_offset_base + j_time_offset_each
            nn_idx, nn_dist = get_nearset_n_timestamp(base_timestamp, j_other_ts, n=5)
            nn_dist = torch.nan_to_num(nn_dist, 0)
            normal_distrib = torch.distributions.Normal(torch.zeros_like(nn_dist), 0.01)
            time_weight = normal_distrib.log_prob(nn_dist).exp()
            time_weight = time_weight / (time_weight.sum(dim=-1, keepdim=True) + 1e-8)

            if j == 1:
                j_interp_op_rv = sm_op_rv[nn_idx].clone().detach()
                j_interp_op_t = sm_op_t[nn_idx].clone().detach()
            else:
                j_interp_op_rv = sm_op_rv[nn_idx]
                j_interp_op_t = sm_op_t[nn_idx]

            j_interp_op_rv = average_rotvec_torch_batch(j_interp_op_rv, time_weight)
            j_interp_op_rv = roma.rotvec_to_rotmat(j_interp_op_rv)
            j_interp_op_t = torch.einsum('fki,fk->fi', j_interp_op_t, time_weight)
            j_interp_op_rt = torch.cat([j_interp_op_rv, j_interp_op_t[:, :, None]], dim=-1)
            padding_tensor = torch.tensor([0, 0, 0, 1], device=j_interp_op_rt.device)[None, None, :].repeat(j_interp_op_rt.shape[0], 1, 1)
            j_interp_op_rt = torch.cat([j_interp_op_rt, padding_tensor], dim=-2)
            interp_op_rt_ls.append(j_interp_op_rt)

            j_time_offset_base = torch.nan_to_num(j_time_offset_base, 0)
            j_time_offset_each = torch.nan_to_num(j_time_offset_each, 0)
        
            time_offset_base_ls.append(j_time_offset_base)
            time_offset_each_ls.append(j_time_offset_each)
            avg_time_offset_base_ls.append(torch.abs(j_time_offset_base))
            avg_time_offset_each_ls.append(torch.mean(torch.abs(j_time_offset_each)))
        
        loss_time_offset_base = avg_time_offset_base_ls[0] + avg_time_offset_base_ls[1] + avg_time_offset_base_ls[2]
        loss_time_offset_each = avg_time_offset_each_ls[0] + avg_time_offset_each_ls[1] + avg_time_offset_each_ls[2]
        # endregion [get interp obj pose for other cam]

        # region [project to k4a camera]
        obj_to_k4a_rt = torch.einsum('cfij,fjk->cfik', k4a_cam_E_ls, sm_op_rt)
        obj_pcd_transf = torch.einsum('cfij,nj->cfni', obj_to_k4a_rt[:, :, :3, :3], obj_pcd)
        obj_pcd_transf = obj_pcd_transf + obj_to_k4a_rt[:, :, None, :3, 3]

        obj_proj_uv = torch.einsum('cij,cfnj->cfni', k4a_cam_K_ls, obj_pcd_transf)
        obj_proj_uv = obj_proj_uv[:, :, :, :2] / obj_proj_uv[:, :, :, 2:3]

        mask2proj_idx_ls = []
        for i in range(len(k4a_mask_uv_ls)):
            mask2proj_idx = nearest_neighbor_pth(k4a_mask_uv_ls[i], obj_proj_uv[i])
            mask2proj_idx_ls.append(mask2proj_idx)
        mask2proj_idx = torch.stack(mask2proj_idx_ls, dim=0)
        
        idx_tensor1 = torch.arange(obj_proj_uv.shape[0])[:, None, None].repeat(1, obj_proj_uv.shape[1], obj_proj_uv.shape[2])
        idx_tensor2 = torch.arange(obj_proj_uv.shape[1])[None, :, None].repeat(obj_proj_uv.shape[0], 1, obj_proj_uv.shape[2])
        mask2proj_obj_pcd = obj_proj_uv[idx_tensor1, idx_tensor2, mask2proj_idx]
        mask2proj_diff = k4a_mask_uv_ls - mask2proj_obj_pcd
        mask2proj_dist = torch.norm(mask2proj_diff, dim=-1) # (C, M)
        dist_weight = get_weight_from_dist(mask2proj_dist, dist_thresh=(5, 10))
        mask2proj_error = mask2proj_dist * k4a_confidence_ls[:, :, None] * dist_weight
        mask2proj_error = torch.nan_to_num(mask2proj_error, nan=0)
        loss_k4a_proj = torch.mean(mask2proj_error)
        # endregion [project to k4a camera]

        # region [project to other cam]
        other_obj_proj_uv_ls = []
        loss_other = 0
        for j in range(len(sm_other_cam_E_ls)):
            j_obj_to_other_cam_rt = torch.einsum('fij,fjk->fik', sm_other_cam_E_ls[j], interp_op_rt_ls[j])
            j_obj_pcd_transf = torch.einsum('fij,nj->fni', j_obj_to_other_cam_rt[:, :3, :3], obj_pcd)
            j_obj_pcd_transf = j_obj_pcd_transf + j_obj_to_other_cam_rt[:, None, :3, 3]

            if "fisheye" in other_rgb_p_ls[j][0]:
                j_obj_pcd_transf = canonical_to_fisheye_space_batch(j_obj_pcd_transf, fisheye_dist_coeffs.to(j_obj_pcd_transf.device))

            j_obj_proj_uv = torch.einsum('ij,fnj->fni', other_cam_K_ls[j], j_obj_pcd_transf)
            j_obj_proj_uv = j_obj_proj_uv[:, :, :2] / j_obj_proj_uv[:, :, 2:3]
            other_obj_proj_uv_ls.append(j_obj_proj_uv)

            j_mask2proj_idx = nearest_neighbor_pth(other_mask_uv_ls[j], j_obj_proj_uv)
            idx_tensor = torch.arange(j_obj_proj_uv.shape[0])[:, None].repeat(1, j_obj_proj_uv.shape[1])
            j_mask2proj_obj_pcd = j_obj_proj_uv[idx_tensor, j_mask2proj_idx]

            j_mask2proj_diff = other_mask_uv_ls[j] - j_mask2proj_obj_pcd
            j_mask2proj_dist = torch.norm(j_mask2proj_diff, dim=-1)
            j_dist_weight = get_weight_from_dist(j_mask2proj_dist, dist_thresh=(5, 10))
            j_mask2proj_error = j_mask2proj_dist * other_confidence_ls[j][:, None] * j_dist_weight
            loss_other_proj = torch.mean(j_mask2proj_error)
            loss_other_proj = torch.nan_to_num(loss_other_proj, nan=0)
            loss_other += loss_other_proj
        # endregion [project to other cam]

        # region [loss]
        loss_dt = {
            "k4a": loss_k4a_proj,
            "other": loss_other,
            "time_base": loss_time_offset_base,
            "time_each": loss_time_offset_each,
        }

        loss =  loss_k4a_proj * 6 + \
                loss_other * 1 + \
                loss_time_offset_base * 0.001 + \
                loss_time_offset_each * 0.001

        if torch.isnan(loss):
            print('*'*100)
            print("detect nan loss")
            break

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
            max_norm=1.0
        )

        optimizer.step()
        # endregion [loss]

        # region [viz]
        def viz(idx=0, save_path=""):
            viz_img_ls = []
            i_is_fisheye = []
            for j in range(k4a_mask_uv_ls.shape[0]):
                rgb_p = k4a_rgb_p_ls[j][idx]
                rgb = cv2.imread(rgb_p)
                rgb = draw_kpt2d(rgb, k4a_mask_uv_ls[j][idx].clone().detach().cpu().numpy(), color=(0, 255, 0), size=3)
                obj_proj_uv[j][idx] = torch.nan_to_num(obj_proj_uv[j][idx], nan=0)
                rgb = draw_kpt2d(rgb, obj_proj_uv[j][idx].clone().detach().cpu().numpy(), color=(255, 0, 255), size=2)
                viz_img_ls.append(rgb)
                i_is_fisheye.append(False)

            viz_time = k4a_ts_ls[0][idx]
            for j in range(len(other_ts_ls)):
                other_time = other_ts_ls[j] + op_time_offset_base[j] + op_time_offset_each[j]
                other_idx = torch.argmin(torch.abs(other_time - viz_time))

                rgb = cv2.imread(other_rgb_p_ls[j][other_idx])
                rgb = draw_kpt2d(rgb, other_mask_uv_ls[j][other_idx].clone().detach().cpu().numpy(), color=(0, 255, 0), size=3)
                other_obj_proj_uv_ls[j][other_idx] = torch.nan_to_num(other_obj_proj_uv_ls[j][other_idx], nan=0)
                rgb = draw_kpt2d(rgb, other_obj_proj_uv_ls[j][other_idx].clone().detach().cpu().numpy(), color=(255, 0, 255), size=2)
                viz_img_ls.append(rgb)
                if "fisheye" in other_rgb_p_ls[j][0]:
                    i_is_fisheye.append(True)
                else:
                    i_is_fisheye.append(False)

            viz_cat_img_ls = []
            fisheye_cat_img_ls = []
            for k in range(0, len(viz_img_ls), 3):
                rgb_cat_i_ls = []
                for j in range(3):
                    if k+j < len(viz_img_ls):
                        if not i_is_fisheye[k+j]:
                            rgb_cat_i_ls.append(viz_img_ls[k+j])
                        else:
                            fisheye_cat_img_ls.append(viz_img_ls[k+j])
                            rgb_cat_i_ls.append(np.zeros_like(viz_img_ls[0]))
                    else:
                        rgb_cat_i_ls.append(np.zeros_like(viz_img_ls[0]))
                rgb_cat_i = np.concatenate(rgb_cat_i_ls, axis=1)
                viz_cat_img_ls.append(rgb_cat_i)
            viz_cat_img = np.concatenate(viz_cat_img_ls, axis=0)
            cv2.imwrite(save_path, viz_cat_img)
            fisheye_cat_img = np.concatenate(fisheye_cat_img_ls, axis=0)
            cv2.imwrite(save_path.replace(".jpg", "_fisheye.jpg"), fisheye_cat_img)
        # endregion [viz]

        # region [log]
        if iter_i == 10 or iter_i % 100 == 0 or iter_i == iter_num - 1:
            info = f"iter: {iter_i} loss: {loss.item():.4f}"
            for k, v in loss_dt.items():
                info += f" {k}: {v.item():.4f}"
            info += f" time_base: "
            for i in range(len(avg_time_offset_base_ls)):
                info += f" {avg_time_offset_base_ls[i]:.4f}"
            info += f" time_each: "
            for i in range(len(avg_time_offset_each_ls)):
                info += f" {avg_time_offset_each_ls[i]:.4f}"
            print(info)
            
            for j in range(0, len(k4a_rgb_p_ls[0]), 100):
                split_dir = k4a_rgb_p_ls[0][j].split('/k4a')[0].replace("1-0_split", "1-1_split_viz")
                base_name = os.path.basename(k4a_rgb_p_ls[0][j])
                viz_path = os.path.join(split_dir, "pose_obj", "step2", base_name)
                os.makedirs(os.path.dirname(viz_path), exist_ok=True)
                viz(idx=j, save_path=viz_path)
        # endregion [log]

    time_offset = []
    for i in range(len(time_offset_base_ls)):
        time_offset.append(time_offset_base_ls[i] + time_offset_each_ls[i])
    return sm_op_rt, sm_other_cam_E_ls, time_offset


def run(img_dir, obj_pcd, init_pose, device):
    # region [load from disk]
    camera_name_ls = natsort.natsorted(os.listdir(img_dir))
    # camera_name_ls = [camera_name for camera_name in camera_name_ls if 'fisheye' not in camera_name and "pressure" not in camera_name]
    camera_name_ls = [camera_name for camera_name in camera_name_ls if "pressure" not in camera_name]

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
        elif head == 'fisheye':
            if camera_id in FISHEYE:
                cam_K_ls.append(FISHEYE[camera_id]["INTRINSIC"])
        else:
            raise ValueError(f"Camera {camera_name} not found in AZURE_KINECT, REALSENSE, or SMART_PHONE")
    cam_K_ls = np.array(cam_K_ls)
    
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
                'mask_uv_ls': data_ls[i][1],
                'confidence_ls': data_ls[i][2],
                'timestamp_ls': data_ls[i][3],
                'cam_E': data_ls[i][4],
                'cam_K': cam_K_ls[i],
            }
            k4a_i += 1
        else:
            other_data_dt[other_i] = {
                'rgb_p_ls': data_ls[i][0],
                'mask_uv_ls': data_ls[i][1],
                'confidence_ls': data_ls[i][2],
                'timestamp_ls': data_ls[i][3],
                'cam_E': data_ls[i][4],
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

    init_pose = torch.from_numpy(init_pose).float().to(device)
    obj_pcd = torch.from_numpy(obj_pcd).float().to(device)
    # endregion [load data from disk]

    # region [step 1]
    def run_step1():
        step1_pose = []
        for idx in range(len(k4a_data_dt[0]['timestamp_ls'])):
            # cur_time = k4a_data_dt[0]['timestamp_ls'][idx]
            if idx == 0:
                cur_time = k4a_data_dt[0]['timestamp_ls'][idx]
                next_time = k4a_data_dt[0]['timestamp_ls'][idx+1]
                start_time = cur_time
                end_time = (cur_time + next_time) / 2
            elif idx == len(k4a_data_dt[0]['timestamp_ls']) - 1:
                prev_time = k4a_data_dt[0]['timestamp_ls'][idx-1]
                curr_time = k4a_data_dt[0]['timestamp_ls'][idx]
                start_time = (prev_time + curr_time) / 2
                end_time = curr_time
            else:
                prev_time = k4a_data_dt[0]['timestamp_ls'][idx-1]
                curr_time = k4a_data_dt[0]['timestamp_ls'][idx]
                next_time = k4a_data_dt[0]['timestamp_ls'][idx+1]
                start_time = (prev_time + curr_time) / 2
                end_time = (curr_time + next_time) / 2

            i_mask_uv_ls = []
            i_confidence_ls = []
            i_cam_E_ls = []
            i_cam_K_ls = []
            i_rgb_p_ls = []
            i_is_k4a = []
            i_is_fisheye = []
            for k, v in k4a_data_dt.items():
                i_mask_uv_ls.append(v['mask_uv_ls'][[idx]])
                i_confidence_ls.append(v['confidence_ls'][[idx]])
                i_cam_E_ls.append(v['cam_E'][[idx]])
                i_cam_K_ls.append(v['cam_K'][None])
                i_rgb_p_ls.append(v['rgb_p_ls'][[idx]])
                i_is_k4a.append(True)
                i_is_fisheye.append(False)

            for k, v in other_data_dt.items():
                v_ts = v['timestamp_ls']
                select_mask = (v_ts >= start_time) & (v_ts <= end_time)
                i_mask_uv_ls.append(v['mask_uv_ls'][select_mask])
                i_confidence_ls.append(v['confidence_ls'][select_mask])
                i_cam_E_ls.append(v['cam_E'][select_mask])
                i_cam_K_ls.append(v['cam_K'][None].repeat(select_mask.sum(), 1, 1))
                i_rgb_p_ls.append(v['rgb_p_ls'][select_mask.cpu().numpy()])
                i_is_k4a.extend([False] * select_mask.sum())
                is_fisheye = 'fisheye' in v['rgb_p_ls'][0]
                i_is_fisheye.extend([is_fisheye] * select_mask.sum())

            i_mask_uv_ls = torch.cat(i_mask_uv_ls, dim=0)
            i_confidence_ls = torch.cat(i_confidence_ls, dim=0)
            i_cam_E_ls = torch.cat(i_cam_E_ls, dim=0)
            i_cam_K_ls = torch.cat(i_cam_K_ls, dim=0)
            i_rgb_p_ls = np.concatenate(i_rgb_p_ls, axis=0)
            i_is_k4a = torch.tensor(i_is_k4a, device=device, dtype=torch.float32)
            i_is_fisheye = torch.tensor(i_is_fisheye, device=device, dtype=torch.bool)


            if idx <= 5:
                i_init_pose = init_pose.clone().detach()
            else:
                i_init_pose = i_op_pose.clone().detach()

            viz_path = img_dir.replace("1-0_split", "1-1_split_viz")
            frame_name = os.path.basename(i_rgb_p_ls[0])
            viz_path = os.path.join(viz_path, 'pose_obj', 'step1', frame_name)
            
            print(f'optimizing step 1: {idx} frames: {len(i_cam_E_ls)}')

            i_op_pose, i_op_cam_offset = optim_step_1(
                obj_pcd.clone().detach(),
                i_mask_uv_ls,
                i_confidence_ls,
                i_cam_E_ls,
                i_cam_K_ls,
                i_rgb_p_ls,
                i_init_pose,
                i_is_k4a,
                i_is_fisheye,
                viz_path=viz_path if idx % 30 == 0 else None
            )
            if torch.isnan(i_op_pose).any():
                i_op_pose = i_init_pose.clone().detach()
                i_op_cam_offset = torch.zeros_like(i_op_cam_offset)
            step1_pose.append(i_op_pose)

            i_op_cam_offset = i_op_cam_offset.detach().cpu().numpy()
            for j in range(len(i_op_cam_offset)):
                rgb_p = i_rgb_p_ls[j+6]
                offset_p = rgb_p.replace("rgb", "obj_spatial_offset_1").replace(".jpg", ".txt")
                os.makedirs(os.path.dirname(offset_p), exist_ok=True)
                np.savetxt(offset_p, i_op_cam_offset[j])

            rgb_p = i_rgb_p_ls[0]
            obj_pose_p = rgb_p.replace("rgb", "obj_pose_1").replace(".jpg", ".txt")
            os.makedirs(os.path.dirname(obj_pose_p), exist_ok=True)
            np.savetxt(obj_pose_p, i_op_pose.detach().cpu().numpy())
            
    run_step1()
    print("step 1 done")
    # endregion [step 1]


    # region [step 2]
    def run_step2():
        # load trans offset
        for k, v in other_data_dt.items():
            rgb_p_ls = v['rgb_p_ls']
            offset_ls = []
            for rgb_p in rgb_p_ls:
                offset_p = rgb_p.replace("rgb", "obj_spatial_offset_1").replace(".jpg", ".txt")
                if os.path.exists(offset_p):
                    offset = np.loadtxt(offset_p)
                else:
                    offset = np.zeros(3)
                offset_ls.append(offset)
            offset_ls = np.stack(offset_ls, axis=0)
            offset_ls = torch.from_numpy(offset_ls).float().to(device)
            other_data_dt[k]['offset_ls'] = offset_ls

        # load obj pose from step 1
        rgb_p_ls = k4a_data_dt[0]['rgb_p_ls']
        step1_pose = []
        for rgb_p in rgb_p_ls:
            obj_pose_p = rgb_p.replace("rgb", "obj_pose_1").replace(".jpg", ".txt")
            if os.path.exists(obj_pose_p):
                obj_pose = np.loadtxt(obj_pose_p)
            else:
                obj_pose = np.eye(4)
            step1_pose.append(obj_pose)
        step1_pose = np.stack(step1_pose, axis=0)
        step1_pose = torch.from_numpy(step1_pose).float().to(device)

        # load camera data
        base_timestamp = k4a_data_dt[0]['timestamp_ls'][0]
        k4a_mask_uv_ls = []
        k4a_confidence_ls = []
        k4a_cam_E_ls = []
        k4a_cam_K_ls = []
        k4a_rgb_p_ls = []
        k4a_ts_ls = []
        for k, v in k4a_data_dt.items():
            k4a_mask_uv_ls.append(v['mask_uv_ls'])
            k4a_confidence_ls.append(v['confidence_ls'])
            k4a_cam_E_ls.append(v['cam_E'])
            k4a_cam_K_ls.append(v['cam_K'])
            k4a_rgb_p_ls.append(v['rgb_p_ls'])
            k4a_ts_ls.append(v['timestamp_ls'] - base_timestamp)
        k4a_mask_uv_ls = torch.stack(k4a_mask_uv_ls, dim=0)
        k4a_confidence_ls = torch.stack(k4a_confidence_ls, dim=0)
        k4a_cam_E_ls = torch.stack(k4a_cam_E_ls, dim=0)
        k4a_cam_K_ls = torch.stack(k4a_cam_K_ls, dim=0)
        k4a_rgb_p_ls = np.stack(k4a_rgb_p_ls, axis=0)
        k4a_ts_ls = torch.stack(k4a_ts_ls, dim=0)

        other_mask_uv_ls = []
        other_confidence_ls = []
        other_cam_E_ls = []
        other_cam_K_ls = []
        other_rgb_p_ls = []
        other_ts_ls = []
        other_offset_ls = []
        for k, v in other_data_dt.items():
            other_mask_uv_ls.append(v['mask_uv_ls'])
            other_confidence_ls.append(v['confidence_ls'])
            other_cam_E_ls.append(v['cam_E'])
            other_cam_K_ls.append(v['cam_K'])
            other_rgb_p_ls.append(v['rgb_p_ls'])
            other_ts_ls.append(v['timestamp_ls'] - base_timestamp)
            other_offset_ls.append(v['offset_ls'])
            # sm_op_rt, sm_other_cam_E_ls, time_offset

        
        # # region [tmp]
        # k4a_confidence_ls[0] *= 0
        # # endregion [tmp]

        step2_pose, cam_extrinsic2, other_time_offset = optim_step_2(
            obj_pcd.clone().detach(),
            step1_pose,
            k4a_mask_uv_ls,
            k4a_confidence_ls,
            k4a_cam_E_ls,
            k4a_cam_K_ls,
            k4a_rgb_p_ls,
            k4a_ts_ls,
            other_mask_uv_ls,
            other_confidence_ls,
            other_cam_E_ls,
            other_cam_K_ls,
            other_rgb_p_ls,
            other_ts_ls,
            other_offset_ls,
            iter_num=100,
        )

        # save step2 result
        rgb_p_ls = k4a_data_dt[0]['rgb_p_ls']
        for i, rgb_p in enumerate(rgb_p_ls):
            obj_pose_p = rgb_p.replace("rgb", "obj_pose_2").replace(".jpg", ".txt")
            os.makedirs(os.path.dirname(obj_pose_p), exist_ok=True)
            np.savetxt(obj_pose_p, step2_pose[i].detach().cpu().numpy())

        for j in range(len(other_rgb_p_ls)):
            for k in range(len(other_rgb_p_ls[j])):
                rgb_p = other_rgb_p_ls[j][k]
                cam_extrinsic_p = rgb_p.replace("rgb", "cam_extrinsic_2").replace(".jpg", ".txt")
                os.makedirs(os.path.dirname(cam_extrinsic_p), exist_ok=True)
                extr = cam_extrinsic2[j][k].detach().cpu().numpy()
                if np.isnan(extr).sum() > 0:
                    extr = np.eye(4)
                np.savetxt(cam_extrinsic_p, extr)

                time_offset_p = rgb_p.replace("rgb", "time_offset_2").replace(".jpg", ".txt")
                os.makedirs(os.path.dirname(time_offset_p), exist_ok=True)
                to = other_time_offset[j][k].detach().cpu().numpy()[None]
                if np.isnan(to).sum() > 0:
                    to = 0
                np.savetxt(time_offset_p, to)
    run_step2()
    print("step 2 done")
    # endregion [step 2]
    

def get_weight_from_dist(x, dist_thresh=(10, 20)):
    # x: (C, M)
    w = torch.ones_like(x)
    w[x < dist_thresh[0]] = 1
    w[x > dist_thresh[1]] = 0
    inter_mask = (x >= dist_thresh[0]) & (x <= dist_thresh[1])
    w[inter_mask] = 1 - (x[inter_mask] - dist_thresh[0]) / (dist_thresh[1] - dist_thresh[0])
    w = w.detach()
    return w

def optim_one_period(
        obj_pcd,
        mask_uv,
        init_pose, 
        camera_conf,
        camera_K,
        camera_E,
        camera_ts,
        t_curr,
        t_next,
        rgb_p_ls,
        iter_num=150,
        info=None,
        idx=0
):
    """ Optimize the object pose at t and t+1 using the camera confidence
    Args:
        obj_pcd: (N, 3)
        mask_uv: (M, 2)
        init_pose: (2, 4, 4)
        camera_conf: (C)
        camera_K: (C, 3, 3)
        camera_E: (C, 4, 4)
        camera_ts: (C)
        t_curr: float
        t_next: float
        iter_num: int

    Returns:
        op_rt: (2, 4, 4)
    """

    time0 = time.time()

    log_img_n = 100
    if idx % log_img_n == 1:
        rgb_ls = []
        for rgb_p in rgb_p_ls:
            rgb_ls.append(cv2.imread(rgb_p))

    rm = init_pose[:, :3, :3].clone().detach()
    op_rq = roma.rotmat_to_unitquat(rm).requires_grad_(True)
    op_t = init_pose[:, :3, 3].clone().detach().requires_grad_(True)
    time_offset = torch.zeros([1]).to(op_t).requires_grad_(True)

    optimizer = torch.optim.Adam(
        [
            {
                "params": op_rq,
                "lr": 0.001
            },
            {
                "params": op_t,
                "lr": 1
            },
            {
                "params": time_offset,
                "lr": 0.0003
            }
        ],
        lr=0.01
    )

    for i in range(iter_num):
        if i == 0:
        #     optimizer.param_groups[0]["lr"] = 0
        #     optimizer.param_groups[1]["lr"] = 3
        # if i == iter_num // 4:
            optimizer.param_groups[0]["lr"] = 0.003
            optimizer.param_groups[1]["lr"] = 1
        elif i == iter_num // 2:
            optimizer.param_groups[0]["lr"] = 0.001
            optimizer.param_groups[1]["lr"] = 0.5

        camera_ts_w1 = (camera_ts - t_curr) / (t_next - t_curr) + time_offset
        camera_ts_w2 = (t_next - camera_ts) / (t_next - t_curr) - time_offset

        op_rq_w = op_rq[0] * camera_ts_w1[:, None] + op_rq[1] * camera_ts_w2[:, None]
        op_rq_w = op_rq_w / torch.norm(op_rq_w, dim=-1, keepdim=True)
        op_rm_w = roma.unitquat_to_rotmat(op_rq_w)
        op_t_w = op_t[0] * camera_ts_w1[:, None] + op_t[1] * camera_ts_w2[:, None]
        op_rt_w = torch.cat([op_rm_w, op_t_w[:, :, None]], dim=-1) # (C, 3, 4)
        fill_tensor = torch.tensor([0, 0, 0, 1], device=op_rt_w.device)[None, None, :].repeat(op_rt_w.shape[0], 1, 1)
        op_rt_w = torch.cat([op_rt_w, fill_tensor], dim=-2)
        
        op_rt_w_cam_c = torch.einsum('cij,cjk->cik', camera_E, op_rt_w)

        # obj_pcd_transf = torch.einsum('cij,nj->cni', op_rt_w[:, :3, :3], obj_pcd)
        # obj_pcd_transf = obj_pcd_transf + op_rt_w[:, :3, 3][:, None, :]

        # obj_pcd_cam_c = torch.einsum('cij,cnj->cni', camera_E[:, :3, :3], obj_pcd_transf)
        # obj_pcd_cam_c = obj_pcd_cam_c + camera_E[:, :3, 3][:, None, :]

        obj_pcd_cam_c = torch.einsum('cij,nj->cni', op_rt_w_cam_c[:, :3, :3], obj_pcd)
        obj_pcd_cam_c = obj_pcd_cam_c + op_rt_w_cam_c[:, :3, 3][:, None, :] # (C, N, 3)

        obj_pcd_cam_c_proj = torch.einsum('cij,cnj->cni', camera_K, obj_pcd_cam_c)
        obj_pcd_cam_c_proj = obj_pcd_cam_c_proj / obj_pcd_cam_c_proj[..., -1:]
        obj_pcd_cam_c_proj = obj_pcd_cam_c_proj[..., :2] # (C, N, 2)

        mask2proj_idx = nearest_neighbor_pth(mask_uv, obj_pcd_cam_c_proj)
        idx_tensor = torch.arange(mask2proj_idx.shape[0])[:, None].repeat(1, mask2proj_idx.shape[1])
        mask2proj_obj_pcd = obj_pcd_cam_c_proj[idx_tensor, mask2proj_idx]
        mask2proj_diff = mask_uv - mask2proj_obj_pcd
        mask2proj_error = torch.norm(mask2proj_diff, dim=-1) # (C, M)
        weight = get_weight_from_dist(mask2proj_error)
        mask2proj_error = mask2proj_error * camera_conf[:, None] * weight

        loss = torch.mean(mask2proj_error)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if i == 0 or i == iter_num - 1:
            info_i = f"\titer {i}, loss: {loss.item():.4f}"

            rgb_draw_ls = []
            img_cat = []

            if idx % log_img_n == 1:
                for j, rgb in enumerate(rgb_ls):
                    rgb_draw = (rgb.copy() * 0.5).astype(np.uint8)
                    mask_uv_np = mask_uv[j].clone().detach().cpu().numpy()
                    obj_pcd_cam_c_proj_np = obj_pcd_cam_c_proj[j].clone().detach().cpu().numpy()
                    rgb_draw = draw_kpt2d(rgb_draw, mask_uv_np, color=(0, 255, 0), size=3)
                    rgb_draw = draw_kpt2d(rgb_draw, obj_pcd_cam_c_proj_np, color=(0, 0, 255), size=2)
                    rgb_draw_ls.append(rgb_draw)

                H, W = math.ceil(len(rgb_draw_ls) / 6), 6
                dummy_img = np.zeros_like(rgb_draw_ls[0])
                for hi in range(H):
                    img_row = []
                    for wi in range(W):
                        img_idx = hi * W + wi
                        if img_idx < len(rgb_draw_ls):
                            img_row.append(rgb_draw_ls[img_idx])
                        else:
                            img_row.append(dummy_img)
                    img_cat.append(np.concatenate(img_row, axis=1))
                img_cat = np.concatenate(img_cat, axis=0)
            if i == 0:
                img_cat0 = img_cat
                info_0 = info_i
            elif i == iter_num - 1:
                img_cat1 = img_cat
                info_1 = info_i

    op_rq = op_rq.clone().detach()
    op_rq = op_rq / torch.norm(op_rq, dim=-1, keepdim=True)
    op_rt = roma.unitquat_to_rotmat(op_rq)
    op_rt = torch.cat([op_rt, op_t[:, :, None]], dim=-1)
    op_rt[:, :3, 3] = op_t
    op_rt = torch.cat([op_rt, torch.zeros(op_rt.shape[0], 1, 4, device=op_rt.device)], dim=-2)
    op_rt[:, 3, 3] = 1

    if idx % log_img_n == 1:
        img_cat = np.concatenate([img_cat0, img_cat1], axis=0)
        # "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Jun/1-0_split/split_6_tablesalt/k4a_000050215012/pose_obj/015616.txt"
        log_save_p = rgb_p_ls[0]
        base_name = os.path.basename(log_save_p)
        log_save_p = log_save_p.split("k4a")[0]
        log_save_p = log_save_p.replace("1-0_split", "1-1_split_viz")
        log_save_p = os.path.join(os.path.dirname(log_save_p), "pose_obj", base_name)
        os.makedirs(os.path.dirname(log_save_p), exist_ok=True)
        cv2.imwrite(log_save_p, img_cat[::2, ::2])

    time1 = time.time()
    info_time = f"\ttime: {time1 - time0:.2f}s"
    info_print = info + '\n' + info_0 + info_1 + info_time
    print(info_print)

    op_rt_w_cam_c_np = op_rt_w_cam_c.clone().detach().cpu().numpy()
    for i in range(len(op_rt_w_cam_c_np)):
        i_conf = camera_conf[i]
        # if i_conf > 0:
        i_rgb_p = rgb_p_ls[i]
        i_save_p = i_rgb_p.replace('rgb', 'pose_obj').replace('jpg', 'txt')
        os.makedirs(os.path.dirname(i_save_p), exist_ok=True)
        np.savetxt(i_save_p, op_rt_w_cam_c_np[i])

    return op_rt


if __name__ == '__main__':
    """ In this script, there are 3 steps:
        1. optimize the object pose using k4a cameras frame by frame
        2. optimize the time offset from k4a cameras to moving cameras
        3. joint optimize the time offset and the object pose using all cameras
    """
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--img_dir', type=str, required=True)
    parser.add_argument('--init_pose', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    split_name = os.path.basename(args.img_dir)
    split = split_name.split('_')
    if len(split) == 3:
        obj_name = split[-1]
    else:
        obj_name = split[-2] + '_' + split[-1]
    obj_name = obj_name + '_align.obj_fps_2048.npy'
    obj_pcd_path = os.path.join("/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/XElement_3D_Scanner", obj_name)
    obj_pcd = np.load(obj_pcd_path) * 1000
    init_pose = eval(args.init_pose)
    init_pose = np.array(init_pose)
#     init_pose = np.array([[-3.96969153e-01,  9.17300582e-01, -3.12271250e-02, -5.00556958e+01],
#  [ 2.32223326e-01,  6.74644658e-02, -9.70319985e-01,  7.85749815e+01],
#  [-8.87968366e-01, -3.92438769e-01, -2.39799904e-01,  5.37197283e+02],
#  [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],)

    device = torch.device(args.device)
    run(args.img_dir, obj_pcd, init_pose, device)