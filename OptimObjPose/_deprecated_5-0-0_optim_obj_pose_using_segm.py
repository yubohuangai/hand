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
    for i in tqdm.trange(len(rgb_p_ls)):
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
            print("*"*100)
            print(f"mask or cam_extr not found: {mask_p} or {cam_extr_p}")

        if i == 10000:
            break

    mask_uv_ls = np.array(mask_uv_ls)
    confidence_ls = np.array(confidence_ls)
    cam_extr_ls = np.array(cam_extr_ls)
    rgb_p_ls = np.array(rgb_p_ls)[:len(mask_uv_ls)]
    timestamp_ls = timestamp_ls[:len(mask_uv_ls)]

    return rgb_p_ls, mask_uv_ls, confidence_ls, timestamp_ls, cam_extr_ls


def run(img_dir, obj_pcd, init_pose, device):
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

    for idx in range(len(k4a_data_dt[0]['timestamp_ls'])):
        if idx < 1 or idx == len(k4a_data_dt[0]['timestamp_ls']) - 1:
            continue

        if idx == 1:
            i_init_pose = init_pose.clone()[None]
        else:
            i_init_pose = i_op_rt.clone().detach()[[1]]
        i_init_pose = i_init_pose.repeat(2, 1, 1)

        t_curr = k4a_data_dt[0]['timestamp_ls'][idx]
        t_next = k4a_data_dt[0]['timestamp_ls'][idx + 1]

        i_mask_uv_ls = []
        i_confidence_ls = []
        i_cam_E_ls = []
        i_cam_K_ls = []
        i_ts_ls = []
        i_rgb_p_ls = []
        for k, v in k4a_data_dt.items():
            v_ts = v['timestamp_ls']
            select_mask = (v_ts >= t_curr) & (v_ts <= t_next)
            i_v_ts = v_ts[select_mask].clone()
            i_v_mask_uv = v['mask_uv_ls'][select_mask]
            i_v_confidence = v['confidence_ls'][select_mask]
            i_v_cam_E = v['cam_E'][select_mask]
            i_v_cam_K = v['cam_K'][None].repeat(len(i_v_ts), 1, 1)
            i_v_rgb_p = v['rgb_p_ls'][select_mask.clone().cpu().numpy()]
            i_ts_ls.append(i_v_ts)
            i_mask_uv_ls.append(i_v_mask_uv)
            i_confidence_ls.append(i_v_confidence)

            i_cam_E_ls.append(i_v_cam_E)
            i_cam_K_ls.append(i_v_cam_K)
            i_rgb_p_ls.append(i_v_rgb_p)

        for k, v in other_data_dt.items():
            v_ts = v['timestamp_ls']
            select_mask = (v_ts >= t_curr) & (v_ts <= t_next)
            i_v_ts = v_ts[select_mask].clone()
            i_v_mask_uv = v['mask_uv_ls'][select_mask]
            i_v_confidence = v['confidence_ls'][select_mask]
            i_v_cam_E = v['cam_E'][select_mask]
            i_v_cam_K = v['cam_K'][None].repeat(len(i_v_ts), 1, 1)
            i_v_rgb_p = v['rgb_p_ls'][select_mask.clone().cpu().numpy()]
            i_ts_ls.append(i_v_ts)
            i_mask_uv_ls.append(i_v_mask_uv)
            i_confidence_ls.append(i_v_confidence)
            i_cam_E_ls.append(i_v_cam_E)
            i_cam_K_ls.append(i_v_cam_K)
            i_rgb_p_ls.append(i_v_rgb_p)

        i_mask_uv_ls = torch.cat(i_mask_uv_ls, dim=0)
        i_confidence_ls = torch.cat(i_confidence_ls, dim=0)
        i_cam_E_ls = torch.cat(i_cam_E_ls, dim=0)
        i_cam_K_ls = torch.cat(i_cam_K_ls, dim=0)
        i_ts_ls = torch.cat(i_ts_ls, dim=0)
        i_rgb_p_ls = np.concatenate(i_rgb_p_ls, axis=0)

        i_op_rt = optim_one_period(
            obj_pcd,
            i_mask_uv_ls,
            i_init_pose,
            i_confidence_ls,
            i_cam_K_ls,
            i_cam_E_ls,
            i_ts_ls,
            t_curr,
            t_next,
            i_rgb_p_ls,
            iter_num=100,
            info=img_dir.split("1-0_split/")[-1] + f" {idx}",
            idx=idx
        )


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
    op_offset = torch.zeros([camera_E.shape[0]-12, 3], device=op_t.device, dtype=torch.float32).requires_grad_(True)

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
            # {
            #     "params": time_offset,
            #     "lr": 0.0003
            # }
            {
                "params": op_offset,
                "lr": 0.0003
            }
        ],
        lr=0.01
    )

    for i in range(iter_num):
        if i == 0:
            optimizer.param_groups[0]["lr"] = 0.003
            optimizer.param_groups[1]["lr"] = 1
            optimizer.param_groups[2]["lr"] = 0.001
        elif i == iter_num // 2:
            optimizer.param_groups[0]["lr"] = 0.001
            optimizer.param_groups[1]["lr"] = 0.5
            optimizer.param_groups[2]["lr"] = 0.0003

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

        obj_pcd_cam_c[12:] += op_offset[:, None]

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

        loss_op_offset = torch.norm(op_offset, dim=-1).mean()
        loss = torch.mean(mask2proj_error) #+ loss_op_offset * 1e-4

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if i == 0 or i == iter_num - 1:
            info_i = f"\titer {i}, loss: {loss.item():.4f}, loss_op_offset: {loss_op_offset.item():.4f}"

            rgb_draw_ls = []
            img_cat = []

            if idx % log_img_n == 1:
                for j, rgb in enumerate(rgb_ls):
                    rgb_draw = (rgb.copy() * 0.5).astype(np.uint8)
                    mask_uv_np = mask_uv[j].clone().detach().cpu().numpy()
                    obj_pcd_cam_c_proj_np = obj_pcd_cam_c_proj[j].clone().detach().cpu().numpy()
                    rgb_draw = draw_kpt2d(rgb_draw, mask_uv_np, color=(0, 255, 0), size=2)
                    rgb_draw = draw_kpt2d(rgb_draw, obj_pcd_cam_c_proj_np, color=(0, 0, 255), size=1)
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