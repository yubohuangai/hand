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
from lib.camera_transf import CamTransfRt
from lib.camera_info import AZURE_KINECT, REALSENSE, SMART_PHONE
from lib.viz_img import draw_kpt2d
from lib.pcl import nearest_neighbor_pth
from lib.camera_transf import CamTransfRt



def fps_mask(mask, num_points=2048):
    UU, VV = np.meshgrid(np.arange(mask.shape[1]), np.arange(mask.shape[0]), indexing='xy')
    uv = np.stack([UU[mask > 0], VV[mask > 0]], axis=1)
    if len(uv) > num_points * 2:
        kdline_fps_samples_idx = fpsample.bucket_fps_kdline_sampling(uv, num_points, h=3)
        mask_fps = uv[kdline_fps_samples_idx]
        confidence = 1
    # elif len(uv) > 512:
    #     a = num_points // len(uv)
    #     b = num_points % len(uv)
    #     index = [np.arange(uv.shape[0])] * a
    #     extra_index = np.random.choice(np.arange(uv.shape[0]), b, replace=False)
    #     index = np.concatenate([*index, extra_index], axis=0)
    #     mask_fps = uv[index]
    #     confidence = 0.5
    else:
        mask_fps = np.zeros((num_points, 2), dtype=np.int32)
        confidence = 0

    return mask_fps, confidence


def load_camera_data(camera_dir, break_num=10000):
    rgb_dir = os.path.join(camera_dir, 'rgb')
    mask_dir = os.path.join(camera_dir, 'mask_obj')
    cam_extr_dir = os.path.join(camera_dir, 'cam_extrinsic')
    timestamp_p = os.path.join(camera_dir, 'timestamp.txt')

    rgb_p_ls = natsort.natsorted(glob.glob(os.path.join(rgb_dir, '*.jpg')))
    timestamp_ls = np.loadtxt(timestamp_p)

    mask_uv_ls = []
    cam_extr_ls = []
    confidence_ls = []
    for i in tqdm.trange(len(rgb_p_ls)):
        mask_p = rgb_p_ls[i].replace('rgb', 'mask_obj').replace('jpg', 'png')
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
            print("*"*100)
            print(f"mask or cam_extr not found: {mask_p} or {cam_extr_p}")

        if i > break_num:
            break

    mask_uv_ls = np.array(mask_uv_ls)
    confidence_ls = np.array(confidence_ls)
    cam_extr_ls = np.array(cam_extr_ls)
    rgb_p_ls = np.array(rgb_p_ls)[:len(mask_uv_ls)]
    timestamp_ls = timestamp_ls[:len(mask_uv_ls)]

    return rgb_p_ls, mask_uv_ls, confidence_ls, timestamp_ls, cam_extr_ls


def run(img_dir, obj_pcd, device):
    camera_name_ls = natsort.natsorted(os.listdir(img_dir))
    camera_name_ls = [camera_name for camera_name in camera_name_ls if 'fisheye' not in camera_name]
    camera_name_ls = [x for x in camera_name_ls if 'pressure' not in x]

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

    obj_pcd = torch.from_numpy(obj_pcd).float().to(device)
    start_time = k4a_data_dt[0]['timestamp_ls'][1]

    pose_obj_ls = []
    for idx in range(len(k4a_data_dt[0]['timestamp_ls'])):
        if k4a_data_dt[0]['timestamp_ls'][idx] < start_time:
            continue

        pose_obj_path = k4a_data_dt[0]['rgb_p_ls'][idx].replace('rgb', 'pose_obj').replace('jpg', 'txt')
        pose_obj_ls.append(np.loadtxt(pose_obj_path))

    pose_obj_ls = np.array(pose_obj_ls)


    k4a_mask_uv_ls = []
    k4a_confidence_ls = []
    k4a_cam_E_ls = []
    k4a_cam_K_ls = []
    k4a_ts_ls = []
    k4a_rgb_p_ls = []
    for k, v in k4a_data_dt.items():
        mask = v['timestamp_ls'] >= start_time
        mask = mask.cpu().numpy()
        k4a_mask_uv_ls.append(v['mask_uv_ls'][mask])
        k4a_confidence_ls.append(v['confidence_ls'][mask])
        k4a_cam_E_ls.append(v['cam_E'][mask])
        k4a_cam_K_ls.append(v['cam_K'])
        k4a_ts_ls.append(v['timestamp_ls'][mask])
        k4a_rgb_p_ls.append(v['rgb_p_ls'][mask])


    k4a_mask_uv_ls = torch.stack(k4a_mask_uv_ls, dim=0)
    k4a_confidence_ls = torch.stack(k4a_confidence_ls, dim=0)
    k4a_cam_E_ls = torch.stack(k4a_cam_E_ls, dim=0)
    k4a_cam_K_ls = torch.stack(k4a_cam_K_ls, dim=0)
    k4a_ts_ls = torch.stack(k4a_ts_ls, dim=0)
    k4a_rgb_p_ls = np.array(k4a_rgb_p_ls)


    # near frame for other camera

    other_mask_uv_ls = []
    other_confidence_ls = []
    other_cam_E_ls = []
    other_cam_K_ls = []
    other_ts_ls = []
    other_near_k_idx = []
    other_rgb_p_ls = []

    near_k_num = 5
    base_timestamp = k4a_data_dt[0]['timestamp_ls'][k4a_data_dt[0]['timestamp_ls'] >= start_time]
    for other_i, other_data in other_data_dt.items():
        i_time_diff = other_data['timestamp_ls'][:, None] - base_timestamp[None, :]
        near_k_idx = torch.argsort(torch.abs(i_time_diff), dim=1)[:, :near_k_num]
        idx_tensor = torch.arange(i_time_diff.shape[0])[:, None].repeat(1, near_k_num).to(near_k_idx)
        other_data['near_k_idx'] = near_k_idx
    
    for k, v in other_data_dt.items():
        mask = v['timestamp_ls'] >= start_time
        mask = mask.cpu().numpy()
        other_mask_uv_ls.append(v['mask_uv_ls'][mask])
        other_confidence_ls.append(v['confidence_ls'][mask])
        other_cam_E_ls.append(v['cam_E'][mask])
        other_cam_K_ls.append(v['cam_K'])
        other_ts_ls.append(v['timestamp_ls'][mask])
        other_near_k_idx.append(v['near_k_idx'][mask])
        other_rgb_p_ls.append(v['rgb_p_ls'][mask])

    pose_obj_ls = torch.from_numpy(pose_obj_ls).float().to(device)

    optim_global(
        obj_pcd,
        pose_obj_ls,
        k4a_mask_uv_ls,
        k4a_confidence_ls,
        k4a_cam_E_ls,
        k4a_cam_K_ls,
        k4a_ts_ls,
        k4a_rgb_p_ls,
        other_mask_uv_ls,
        other_confidence_ls,
        other_cam_E_ls,
        other_cam_K_ls,
        other_ts_ls,
        other_near_k_idx,
        other_rgb_p_ls,
    )


def optim_global(
        obj_pcd,
        pose_obj_ls,
        k4a_mask_uv_ls,
        k4a_confidence_ls,
        k4a_cam_E_ls,
        k4a_cam_K_ls,
        k4a_ts_ls,
        k4a_rgb_p_ls,
        other_mask_uv_ls,
        other_confidence_ls,
        other_cam_E_ls,
        other_cam_K_ls,
        other_ts_ls,
        other_near_k_idx,
        other_rgb_p_ls,
):
    near_k_num = other_near_k_idx[0].shape[1]
    w1 = torch.zeros([len(other_mask_uv_ls[0])]).to(device).float()
    w2 = torch.zeros([len(other_mask_uv_ls[1])]).to(device).float()
    w3 = torch.zeros([len(other_mask_uv_ls[2])]).to(device).float()

    # pose_obj_ls = pose_obj_ls.requires_grad_(True)
    op_pose_obj_rq_ls = roma.rotmat_to_unitquat(pose_obj_ls[:, :3, :3]).requires_grad_(True)
    op_pose_obj_t_ls = pose_obj_ls[:, :3, 3].clone().detach().requires_grad_(True)
    w1 = w1.requires_grad_(True)
    w2 = w2.requires_grad_(True)
    w3 = w3.requires_grad_(True)

    optim = torch.optim.Adam([
        {'params': op_pose_obj_rq_ls, 'lr': 1e-4},
        {'params': op_pose_obj_t_ls, 'lr': 0.1},
        {'params': w1, 'lr': 3e-2},
        {'params': w2, 'lr': 3e-2},
        {'params': w3, 'lr': 3e-2},
    ])

    for i in range(600):
        if i == 200 or i == 400:
            optim.param_groups[0]['lr'] *= 0.3
            optim.param_groups[1]['lr'] *= 0.3
            optim.param_groups[2]['lr'] *= 0.3
            optim.param_groups[3]['lr'] *= 0.3
            optim.param_groups[4]['lr'] *= 0.3

        pose_obj_rq_ls = op_pose_obj_rq_ls / (torch.norm(op_pose_obj_rq_ls, dim=-1, keepdim=True) + 1e-8)
        pose_obj_rv_ls = roma.unitquat_to_rotvec(pose_obj_rq_ls)
        pose_obj_t_ls = op_pose_obj_t_ls

        loss_dt = {}
        error_dt = {}
        # k4a
        i_pose_obj_rm_ls = roma.unitquat_to_rotmat(pose_obj_rq_ls)
        i_pose_obj_rt_ls = torch.cat([i_pose_obj_rm_ls, op_pose_obj_t_ls[:, :, None]], dim=-1)
        padding_tensor = torch.tensor([0, 0, 0, 1], device=i_pose_obj_rt_ls.device)[None, None, :].repeat(i_pose_obj_rt_ls.shape[0], 1, 1)
        i_pose_obj_rt_ls = torch.cat([i_pose_obj_rt_ls, padding_tensor], dim=-2)

        i_pose_obj_cam = torch.einsum('cfij,fjk->cfik', k4a_cam_E_ls, i_pose_obj_rt_ls)
        i_obj_3d_cam = torch.einsum('cfik,nk->cfni', i_pose_obj_cam[:, :, :3, :3], obj_pcd) + i_pose_obj_cam[:, :, :3, 3][:, :, None]
        i_obj_2d_cam = torch.einsum('cij,cfnj->cfni', k4a_cam_K_ls, i_obj_3d_cam)
        i_obj_2d_cam = i_obj_2d_cam[..., :2] / i_obj_2d_cam[..., 2:3]

        nc, nf, npcd, _ = k4a_mask_uv_ls.shape
        i_mask2proj_idx = nearest_neighbor_pth(k4a_mask_uv_ls.reshape(nc*nf, npcd, 2), i_obj_2d_cam.reshape(nc*nf, npcd, 2))
        i_mask2proj_idx = i_mask2proj_idx.reshape(nc, nf, npcd)

        idx_tensor1 = torch.arange(nc)[:, None, None].repeat(1, nf, npcd).to(i_mask2proj_idx)
        idx_tensor2 = torch.arange(nf)[None, :, None].repeat(nc, 1, npcd).to(i_mask2proj_idx)
        mask2proj_diff = i_obj_2d_cam[idx_tensor1, idx_tensor2, i_mask2proj_idx] - k4a_mask_uv_ls
        mask2proj_error = torch.norm(mask2proj_diff, dim=-1)

        mask2proj_E = torch.mean(mask2proj_error)
        mask2proj_error = mask2proj_error * k4a_confidence_ls[:, :, None]
        mask2proj_error = mask2proj_error.mean(-1)
        # top5_idx = torch.argsort(mask2proj_error, dim=0, descending=False)[:5]
        # idx_tensor = torch.arange(nf)[None, :].repeat(5, 1)
        # mask2proj_error = mask2proj_error[top5_idx, idx_tensor]
        loss_k4a = mask2proj_error.mean()
        loss_dt["k4a_2d"] = loss_k4a
        error_dt["k4a_2d"] = mask2proj_E

        error_t_k4a_time = pose_obj_t_ls[1:-1] - ((pose_obj_t_ls[:-2] + pose_obj_t_ls[2:]) / 2).clone().detach()
        error_t_k4a_time = torch.abs(error_t_k4a_time)
        loss_t_k4a_time = torch.mean(error_t_k4a_time)
        error_r_k4a_time = pose_obj_rv_ls[1:-1] - ((pose_obj_rv_ls[:-2] + pose_obj_rv_ls[2:]) / 2).clone().detach()
        error_r_k4a_time = torch.abs(error_r_k4a_time)
        loss_r_k4a_time = torch.mean(error_r_k4a_time)
        loss_dt["k4a_t_time"] = loss_t_k4a_time
        loss_dt["k4a_r_time"] = loss_r_k4a_time
        error_dt["k4a_t_time"] = loss_t_k4a_time
        error_dt["k4a_r_time"] = loss_r_k4a_time

        # other
        w1_s = torch.sigmoid(w1)
        w2_s = torch.sigmoid(w2)
        w3_s = torch.sigmoid(w3)
        w_s_ls = [w1_s, w2_s, w3_s]
        other_proj_2d_ls = []
        other_obj_pose_ls = []
        for other_j in range(len(other_mask_uv_ls)):
            # calc weight using gaussian
            n_dist = torch.distributions.Normal(w_s_ls[other_j][:, None], 0.1)
            x = torch.tensor([0.5, 0, 0.25, 0.75, 1], device=w_s_ls[other_j].device)
            x = x[None, :].repeat(w_s_ls[other_j].shape[0], 1)
            y = n_dist.log_prob(x).exp()
            y = y / y.sum(dim=-1, keepdim=True)
            j_weight = y


            # calc interp pose
            j_near_k_idx = other_near_k_idx[other_j]
            j_near_rq_ls = pose_obj_rq_ls[j_near_k_idx]
            j_near_rv_ls = roma.unitquat_to_rotvec(j_near_rq_ls)
            j_near_t_ls = op_pose_obj_t_ls[j_near_k_idx]

            if other_j == 1:
                j_near_rv_ls = j_near_rv_ls.clone().detach()
                j_near_t_ls = j_near_t_ls.clone().detach()

            j_rv_ls = torch.einsum('fni,fn->fi', j_near_rv_ls, j_weight)
            j_t_ls = torch.einsum('fni,fn->fi', j_near_t_ls, j_weight)

            j_rm_ls = roma.rotvec_to_rotmat(j_rv_ls)
            j_rt_ls = torch.cat([j_rm_ls, j_t_ls[:, :, None]], dim=-1)
            padding_tensor = torch.tensor([0, 0, 0, 1], device=j_rt_ls.device)[None, None, :].repeat(j_rt_ls.shape[0], 1, 1)
            j_pose_obj_rt_ls = torch.cat([j_rt_ls, padding_tensor], dim=-2)

            j_pose_obj_cam = torch.einsum('fij,fjk->fik', other_cam_E_ls[other_j], j_pose_obj_rt_ls)
            j_obj_3d_cam = torch.einsum('fik,nk->fni', j_pose_obj_cam[:, :3, :3], obj_pcd) + j_pose_obj_cam[:, :3, 3][:, None]
            j_obj_2d_cam = torch.einsum('ij,fnj->fni', other_cam_K_ls[other_j], j_obj_3d_cam)
            j_obj_2d_cam = j_obj_2d_cam[..., :2] / j_obj_2d_cam[..., 2:3]
            other_proj_2d_ls.append(j_obj_2d_cam)
            other_obj_pose_ls.append(j_pose_obj_cam)

            j_mask2proj_idx = nearest_neighbor_pth(other_mask_uv_ls[other_j], j_obj_2d_cam)
            j_idx_tensor = torch.arange(j_mask2proj_idx.shape[0])[:, None].repeat(1, j_mask2proj_idx.shape[1])
            j_mask2proj_diff = j_obj_2d_cam[j_idx_tensor, j_mask2proj_idx] - other_mask_uv_ls[other_j]
            j_mask2proj_error = torch.norm(j_mask2proj_diff, dim=-1)
            j_mask2proj_E = torch.mean(j_mask2proj_error)
            j_mask2proj_error = j_mask2proj_error * other_confidence_ls[other_j][:, None]
            loss_other = torch.mean(j_mask2proj_error)
            loss_dt[f"{other_j}_2d"] = loss_other
            error_dt[f"{other_j}_2d"] = j_mask2proj_E

            error_other_r_time = j_rv_ls[1:-1] - ((j_rv_ls[:-2] + j_rv_ls[2:]) / 2).clone().detach()
            error_other_r_time = torch.abs(error_other_r_time)
            loss_other_r_time = torch.mean(error_other_r_time)
            loss_dt[f"{other_j}_r_time"] = loss_other_r_time
            error_dt[f"{other_j}_r_time"] = loss_other_r_time

            error_other_t_time = j_rt_ls[1:-1] - ((j_rt_ls[:-2] + j_rt_ls[2:]) / 2).clone().detach()
            error_other_t_time = torch.abs(error_other_t_time)
            loss_other_t_time = torch.mean(error_other_t_time)
            loss_dt[f"{other_j}_t_time"] = loss_other_t_time
            error_dt[f"{other_j}_t_time"] = loss_other_t_time

            # loss_other_weight = torch.abs(w[other_j]).mean()
            # loss_dt[f"{other_j}_weight"] = loss_other_weight
            # error_dt[f"{other_j}_weight"] = loss_other_weight

        loss = loss_dt["k4a_2d"] * 6
        loss += loss_dt["k4a_t_time"] * 0.6
        loss += loss_dt["k4a_r_time"] * 0.6
        loss += loss_dt["0_2d"] * 1
        loss += loss_dt["1_2d"] * 1
        loss += loss_dt["2_2d"] * 1
        loss += loss_dt["0_r_time"] * 0.1
        loss += loss_dt["1_r_time"] * 0.1
        loss += loss_dt["2_r_time"] * 0.1
        loss += loss_dt["0_t_time"] * 0.1
        loss += loss_dt["1_t_time"] * 0.1
        loss += loss_dt["2_t_time"] * 0.1
        
        optim.zero_grad()
        loss.backward()
        optim.step()

        info = f"iter {i} | loss {loss.item():.3f} | "
        info += f"k4a: 2d {loss_dt['k4a_2d'].item():.3f} r {loss_dt['k4a_r_time'].item():.3f} t {loss_dt['k4a_t_time'].item():.3f} | "
        info += f"other: 2d {loss_dt['0_2d'].item():.3f} {loss_dt['1_2d'].item():.3f} {loss_dt['2_2d'].item():.3f} | "
        info += f"r {loss_dt['0_r_time'].item():.3f} {loss_dt['1_r_time'].item():.3f} {loss_dt['2_r_time'].item():.3f} | "
        info += f"t {loss_dt['0_t_time'].item():.3f} {loss_dt['1_t_time'].item():.3f} {loss_dt['2_t_time'].item():.3f} | "
        # info += f"weight {loss_dt['0_weight'].item():.3f} {loss_dt['1_weight'].item():.3f} {loss_dt['2_weight'].item():.3f}"
        print(info)
        

        if i % 10 == 0: # viz a random frame
            idx = torch.randint(0, len(k4a_ts_ls[0]), (1,)).item()
            time = k4a_ts_ls[0][idx]
            img_cat = []
            for k in range(len(k4a_rgb_p_ls)):
                rgb_p = k4a_rgb_p_ls[k][idx]
                mask_uv = k4a_mask_uv_ls[k, idx]
                obj_2d = i_obj_2d_cam[k, idx]
                img_k = cv2.imread(rgb_p) // 2
                img_k = draw_kpt2d(img_k, mask_uv.clone().detach().cpu().numpy(), color=(0, 255, 0), size=3)
                img_k = draw_kpt2d(img_k, obj_2d.clone().detach().cpu().numpy(), color=(0, 0, 255), size=2)
                img_cat.append(img_k)
                
            for j in range(len(other_rgb_p_ls)):
                diff_time = other_ts_ls[j] - time
                idx = torch.argmin(torch.abs(diff_time)).item()
                
                rgb_p = other_rgb_p_ls[j][idx]
                mask_uv = other_mask_uv_ls[j][idx]
                obj_2d = other_proj_2d_ls[j][idx]
                img_j = cv2.imread(rgb_p) // 2
                img_j = draw_kpt2d(img_j, mask_uv.clone().detach().cpu().numpy(), color=(0, 255, 0), size=3)
                img_j = draw_kpt2d(img_j, obj_2d.clone().detach().cpu().numpy(), color=(0, 0, 255), size=2)
                img_cat.append(img_j)
            img1 = np.concatenate(img_cat[:3], axis=1)
            img2 = np.concatenate(img_cat[3:6], axis=1)
            img3 = np.concatenate(img_cat[6:9], axis=1)
            img = np.concatenate([img1, img2, img3], axis=0)
            cv2.imwrite("tmp.jpg", img)


    for nc in range(len(k4a_rgb_p_ls)):
        for idx, rgb_p in enumerate(k4a_rgb_p_ls[nc]):
            save_path = rgb_p.replace('rgb', 'pose_obj_global').replace('jpg', 'txt')
            pose = i_pose_obj_cam[nc, idx].clone().detach().cpu().numpy()
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            np.savetxt(save_path, pose)

    for other_j in range(len(other_rgb_p_ls)):
        for idx, rgb_p in enumerate(other_rgb_p_ls[other_j]):
            save_path = rgb_p.replace('rgb', 'pose_obj_global').replace('jpg', 'txt')
            pose = other_obj_pose_ls[other_j][idx].clone().detach().cpu().numpy()
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            np.savetxt(save_path, pose)
                

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--img_dir', type=str, required=True)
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

    device = torch.device(args.device)
    run(args.img_dir, obj_pcd, device)