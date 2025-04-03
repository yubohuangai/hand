import cv2
import numpy as np
import os
import natsort
import pickle
from scipy.spatial.transform import Rotation as R
import tqdm
import glob
import torch
import time
from collections import defaultdict

from lib.camera_info import AZURE_KINECT, REALSENSE, SMART_PHONE, FISHEYE
from lib.avg_rot import average_quaternion_numpy, average_quaternion_torch, average_rt_top_ratio
from lib.rt_utils import cat_rt_torch
from lib.viz_img import draw_kpt2d
from lib.fisheye_utils import fisheye_project_points


fisheye_dist_coeffs = FISHEYE['INSTA360X4']['DISTORTION'].reshape(1, -1)


def optim_float_camera(
    k4a_rgb_dir_ls,
    k4a_aruco_pose_dir_ls,
    other_rgb_dir_ls,
    other_aruco_pose_dir_ls,
    # fisheye_rgb_dir_ls,
    # fisheye_aruco_pose_dir_ls,
    k4a_cam_K_ls, 
    other_cam_K_ls,
    # fisheye_cam_K_ls,
    # fisheye_dist_coeffs,
    cam_E_ls, 
    aruco_pts_ori, 
    init_rel_aruco_pose,
    key_aruco_id=18,
    top_ratio=0.7
):
    cache_file = '/dev/shm/tmp_cache_data.pkl'
    name_ls = natsort.natsorted(os.listdir(k4a_rgb_dir_ls[0]))
    if not os.path.exists(cache_file):

        float_cam_num = len(other_rgb_dir_ls) #+ len(fisheye_rgb_dir_ls)
        float_cam_aruco_rq = torch.ones((len(name_ls), float_cam_num, 4)) * -1
        float_cam_aruco_t = torch.ones((len(name_ls), float_cam_num, 3)) * -1

        fixed_cam_num = len(k4a_rgb_dir_ls)
        fixed_cam_aruco_rq = torch.ones((fixed_cam_num, 4)) * -1
        fixed_cam_aruco_t = torch.ones((fixed_cam_num, 3)) * -1

        fixed_frame_rq_ls = []
        fixed_frame_t_ls = []

        fixed_pts_dt = defaultdict(list)
        float_pts_dt = {}
        # fisheye_pts_dt = {}

        corners_th = [[] for i in range(len(k4a_rgb_dir_ls) + len(other_rgb_dir_ls) + len(fisheye_rgb_dir_ls))]
        for n, name in enumerate(name_ls):
            k4a_rt_ls = []
            for i, k4a_aruco_dir in enumerate(k4a_aruco_pose_dir_ls):
                corners_i = np.ones((72, 4, 2)) * -1
                pose_p = os.path.join(k4a_aruco_dir, name.replace('.jpg', '.pkl'))
                if os.path.exists(pose_p):
                    with open(pose_p, 'rb') as f:
                        pose_dt = pickle.load(f)
                    if len(pose_dt) == 0:
                        corners_th[i].append(corners_i)
                        continue


                    rt_ls = []
                    for aruco_id, aruco_data in pose_dt.items():
                        if aruco_id >= 72:
                            continue
                        aruco_E = init_rel_aruco_pose[aruco_id]
                        if aruco_E.max() == 0:
                            continue

                        fixed_pts_dt[aruco_id].append(aruco_data['corner'])

                        rvec_i = aruco_data['rvecs'][:, 0]
                        rmat_i = R.from_rotvec(rvec_i).as_matrix()
                        rt_i = np.concatenate([rmat_i, aruco_data['tvecs']], axis=1)
                        rt_i = np.concatenate([rt_i, np.array([0, 0, 0, 1])[None]], axis=0)
                        rt_i = rt_i @ np.linalg.inv(aruco_E)

                        rt_ls.append(rt_i)

                        corners_i[aruco_id] = aruco_data['corner']

                    rt_ls = np.array(rt_ls)
                    rt_mean = average_rt_top_ratio(rt_ls, top_ratio)

                    cam_E = cam_E_ls[i]

                    cam0_rt_i = np.linalg.inv(cam_E) @ rt_mean
                    k4a_rt_ls.append(cam0_rt_i)

                # if 'k4a_000050215012' in k4a_aruco_dir:
                #     print(i)
                #     print(corners_i[0])
                #     time.sleep(3)
                corners_th[i].append(corners_i)
                    
            k4a_rt_ls = np.array(k4a_rt_ls)
            k4a_rq_ls = R.from_matrix(k4a_rt_ls[:, :3, :3]).as_quat()
            k4a_t_ls = k4a_rt_ls[:, :3, 3]

            k4a_rq_mean = average_quaternion_numpy(k4a_rq_ls)
            k4a_t_mean = np.mean(k4a_t_ls, axis=0)

            fixed_frame_rq_ls.append(k4a_rq_mean)
            fixed_frame_t_ls.append(k4a_t_mean)

            for i, other_aruco_dir in enumerate(other_aruco_pose_dir_ls):
                corners_i = np.ones((72, 4, 2)) * -1
                other_i_rt_ls = []
                pose_p = os.path.join(other_aruco_dir, name.replace('.jpg', '.pkl'))
                if os.path.exists(pose_p):
                    with open(pose_p, 'rb') as f:
                        pose_dt = pickle.load(f)
                    if len(pose_dt) == 0:
                        corners_th[i+len(k4a_rgb_dir_ls)].append(corners_i)
                        continue

                    rt_ls = []
                    for aruco_id, aruco_data in pose_dt.items():
                        if aruco_id >= 72:
                            continue
                        aruco_E = init_rel_aruco_pose[aruco_id]
                        if aruco_E.max() == 0:
                            continue

                        float_pts_dt[n, i, aruco_id] = aruco_data['corner']

                        rvec_i = aruco_data['rvecs'][:, 0]
                        rmat_i = R.from_rotvec(rvec_i).as_matrix()
                        rt_i = np.concatenate([rmat_i, aruco_data['tvecs']], axis=1)
                        rt_i = np.concatenate([rt_i, np.array([0, 0, 0, 1])[None]], axis=0)
                        rt_i = rt_i @ np.linalg.inv(aruco_E)
                        other_i_rt_ls.append(rt_i)
                        corners_i[aruco_id] = aruco_data['corner']
                        # if n == 448:
                        #     print(n, i, aruco_id)
                        #     print(pose_p)
                        #     print(rt_i)
                        #     print(aruco_data['corner'])
                        #     exit()

                    if len(other_i_rt_ls) <=8:
                        corners_th[i+len(k4a_rgb_dir_ls)].append(corners_i)
                        continue

                    other_i_rt_ls = np.array(other_i_rt_ls)
                    other_i_rt_mean = average_rt_top_ratio(other_i_rt_ls, top_ratio)
                    other_i_rq_mean = R.from_matrix(other_i_rt_mean[:3, :3]).as_quat()
                    other_i_t_mean = other_i_rt_mean[:3, 3]


                    float_cam_aruco_rq[n, i] = torch.from_numpy(other_i_rq_mean).float()
                    float_cam_aruco_t[n, i] = torch.from_numpy(other_i_t_mean).float()

                corners_th[i+len(k4a_rgb_dir_ls)].append(corners_i)

            # for i, fisheye_aruco_dir in enumerate(fisheye_aruco_pose_dir_ls):
            #     corners_i = np.ones((72, 4, 2)) * -1
            #     fisheye_i_rt_ls = []
            #     pose_p = os.path.join(fisheye_aruco_dir, name.replace('.jpg', '.pkl'))
            #     if os.path.exists(pose_p):
            #         with open(pose_p, 'rb') as f:
            #             pose_dt = pickle.load(f)
            #         if len(pose_dt) == 0:
            #             corners_th[i+len(k4a_rgb_dir_ls)+len(other_rgb_dir_ls)].append(corners_i)
            #             continue

            #         rt_ls = []
            #         for aruco_id, aruco_data in pose_dt.items():
            #             if aruco_id >= 72:
            #                 continue
            #             aruco_E = init_rel_aruco_pose[aruco_id]
            #             if aruco_E.max() == 0:
            #                 continue

            #             fisheye_pts_dt[n, i, aruco_id] = aruco_data['corner']

            #             rvec_i = aruco_data['rvecs'][:, 0]
            #             rmat_i = R.from_rotvec(rvec_i).as_matrix()
            #             rt_i = np.concatenate([rmat_i, aruco_data['tvecs']], axis=1)
            #             rt_i = np.concatenate([rt_i, np.array([0, 0, 0, 1])[None]], axis=0)
            #             rt_i = rt_i @ np.linalg.inv(aruco_E)
            #             fisheye_i_rt_ls.append(rt_i)

            #             corners_i[aruco_id] = aruco_data['corner']

            #         if len(fisheye_i_rt_ls) <= 0:
            #             corners_th[i+len(k4a_rgb_dir_ls)+len(other_rgb_dir_ls)].append(corners_i)
            #             continue

            #         fisheye_i_rt_ls = np.array(fisheye_i_rt_ls)
            #         fisheye_i_rt_mean = average_rt_top_ratio(fisheye_i_rt_ls, top_ratio)
            #         fisheye_i_rq_mean = R.from_matrix(fisheye_i_rt_mean[:3, :3]).as_quat()
            #         fisheye_i_t_mean = fisheye_i_rt_mean[:3, 3]

            #         float_cam_aruco_rq[n, i+len(other_rgb_dir_ls)] = torch.from_numpy(fisheye_i_rq_mean).float()
            #         float_cam_aruco_t[n, i+len(other_rgb_dir_ls)] = torch.from_numpy(fisheye_i_t_mean).float()

            #     corners_th[i+len(k4a_rgb_dir_ls)+len(other_rgb_dir_ls)].append(corners_i)

            

        corners_th = torch.from_numpy(np.array(corners_th)).float()
        fixed_frame_rq_ls = np.array(fixed_frame_rq_ls)
        fixed_frame_t_ls = np.array(fixed_frame_t_ls)
        fixed_cam_pose_rq_mean = average_quaternion_torch(torch.from_numpy(fixed_frame_rq_ls).float())
        fixed_cam_pose_t_mean = torch.mean(torch.from_numpy(fixed_frame_t_ls).float(), dim=0)

        fixed_cam_aruco_rq[:] = fixed_cam_pose_rq_mean
        fixed_cam_aruco_t[:] = fixed_cam_pose_t_mean


        # fixed_pts_dt = defaultdict(list)
        # float_pts_dt = {}
        # fisheye_pts_dt = {}

        fixed_pts = np.ones((72, 4, 2)) * -1
        for i in fixed_pts_dt:
            fixed_pts[i] = np.mean(fixed_pts_dt[i], axis=0)

        float_pts = np.ones((len(name_ls), len(other_rgb_dir_ls), 72, 4, 2)) * -1
        for n, i, a in float_pts_dt:
            float_pts[n, i, a] = float_pts_dt[n, i, a]

        # fisheye_pts = np.ones((len(name_ls), len(fisheye_rgb_dir_ls), 72, 4, 2)) * -1
        # for n, i, a in fisheye_pts_dt:
        #     fisheye_pts[n, i, a] = fisheye_pts_dt[n, i, a]
            

        with open(cache_file, 'wb') as f:
            pickle.dump({
                'float_cam_aruco_rq': float_cam_aruco_rq,
                'float_cam_aruco_t': float_cam_aruco_t,
                'fixed_cam_aruco_rq': fixed_cam_aruco_rq,
                'fixed_cam_aruco_t': fixed_cam_aruco_t,
                'corners_th': corners_th,
            }, f)

    else:
        with open(cache_file, 'rb') as f:
            data = pickle.load(f)
            float_cam_aruco_rq = data['float_cam_aruco_rq']
            float_cam_aruco_t = data['float_cam_aruco_t']
            fixed_cam_aruco_rq = data['fixed_cam_aruco_rq']
            fixed_cam_aruco_t = data['fixed_cam_aruco_t']
            corners_th = data['corners_th']

    float_cam_aruco_rm = R.from_quat(float_cam_aruco_rq.reshape(-1, 4)).as_matrix().reshape(-1, float_cam_aruco_rq.shape[1], 3, 3)
    float_cam_aruco_rt = np.concatenate([float_cam_aruco_rm, float_cam_aruco_t[:, :, :, None]], axis=3)
    pad_array = np.array([0, 0, 0, 1])[None, None, None, :]
    pad_array = np.tile(pad_array, (float_cam_aruco_rt.shape[0], float_cam_aruco_rt.shape[1], 1, 1))
    float_cam_aruco_rt = np.concatenate([float_cam_aruco_rt, pad_array], axis=2)

    fixed_cam_aruco_rm = R.from_quat(fixed_cam_aruco_rq.reshape(-1, 4)).as_matrix().reshape(-1, 3, 3)
    fixed_cam_aruco_rt = np.concatenate([fixed_cam_aruco_rm, fixed_cam_aruco_t[:, :, None]], axis=2)
    pad_array = np.array([0, 0, 0, 1])[None, None, :]

    pad_array = np.tile(pad_array, (fixed_cam_aruco_rt.shape[0], 1, 1))
    fixed_cam_aruco_rt = np.concatenate([fixed_cam_aruco_rt, pad_array], axis=1)

    float_cam_aruco_rt_inv = np.linalg.inv(float_cam_aruco_rt)
    float_to_k4a_rt = np.einsum('nmij,jk->nmik', float_cam_aruco_rt_inv, fixed_cam_aruco_rt[0])
    float_to_k4a_rq = R.from_matrix(float_to_k4a_rt[..., :3, :3].reshape(-1, 3, 3)).as_quat().reshape(float_to_k4a_rt.shape[0], -1, 4)
    float_to_k4a_t = float_to_k4a_rt[..., :3, 3]

    matches = torch.all(float_cam_aruco_rq == torch.ones([4]) * -1, dim=2)
    float_to_k4a_rq[matches] = torch.ones([4]) * -1
    float_to_k4a_t[matches] = torch.ones([3]) * -1

    aruco_corners_float_cam = corners_th[6:]
    mask1 = aruco_corners_float_cam[:, :, :, 0, 0] == -1
    mask2 = aruco_corners_float_cam[:, :, :, 0, 0] == 0
    mask = mask1 | mask2
    aruco_corners_float_cam_valid_mask = torch.all(torch.all(aruco_corners_float_cam != -1, dim=-1), dim=-1)

    float_cam_aruco_rq_th = float_cam_aruco_rq.requires_grad_(True)
    float_cam_aruco_t_th = float_cam_aruco_t.requires_grad_(True)
    fixed_cam_aruco_rq_th = fixed_cam_aruco_rq.requires_grad_(True)
    fixed_cam_aruco_t_th = fixed_cam_aruco_t.requires_grad_(True)
    corners_th = corners_th

    aruco_corners_fixed_cam = corners_th[:6]
    mask1 = aruco_corners_fixed_cam[:, :, :, 0, 0] == -1
    mask2 = aruco_corners_fixed_cam[:, :, :, 0, 0] == 0
    mask = mask1 | mask2
    aruco_corners_fixed_cam = aruco_corners_fixed_cam.clone()
    aruco_corners_fixed_cam[mask] = 0
    # aruco_corners_fixed_cam = aruco_corners_fixed_cam[:, 1]

    aruco_corners_fixed_cam = aruco_corners_fixed_cam.sum(1) / (~mask).float().sum(1)[:, :, None, None]
    aruco_corners_fixed_cam = torch.nan_to_num(aruco_corners_fixed_cam, nan=-1, posinf=-1, neginf=-1)
    aruco_corners_fixed_cam_valid_mask = torch.all(torch.all(aruco_corners_fixed_cam != -1, dim=-1), dim=-1)

    k4a_cam_K_th = torch.from_numpy(k4a_cam_K_ls).float()
    other_cam_K_th = torch.from_numpy(other_cam_K_ls).float()
    # fisheye_cam_K_th = torch.from_numpy(fisheye_cam_K_ls).float()
    # fisheye_dist_coeffs_th = torch.from_numpy(fisheye_dist_coeffs).float()
    cam_E_th = torch.from_numpy(cam_E_ls).float()
    aruco_pts_ori_th = torch.from_numpy(aruco_pts_ori).float()

    rel_aruco_rq = torch.from_numpy(R.from_matrix(init_rel_aruco_pose[:, :3, :3]).as_quat()).float()
    rel_aruco_t = torch.from_numpy(init_rel_aruco_pose[:, :3, 3]).float()
    rel_aruco_pose_th = torch.from_numpy(init_rel_aruco_pose).float()
    mask = torch.all(torch.all(rel_aruco_pose_th == torch.zeros([4, 4]), dim=-1), dim=-1)
    rel_aruco_rq[mask] = -1
    rel_aruco_t[mask] = -1
    rel_aruco_rq = rel_aruco_rq.requires_grad_(True)
    rel_aruco_t = rel_aruco_t.requires_grad_(True)

    optimizer = torch.optim.AdamW([
        {
            'params': float_cam_aruco_rq_th,
            'lr': 0.0003,
        },
        {
            'params': float_cam_aruco_t_th,
            'lr': 0.003,
        },
        {
            'params': fixed_cam_aruco_rq_th,
            'lr': 0.00003,
        },
        {
            'params': fixed_cam_aruco_t_th,
            'lr': 0.0003,
        },
        {
            'params': rel_aruco_rq,
            'lr': 0.0003,
        },
        {
            'params': rel_aruco_t,
            'lr': 0.003,
        },

    ], lr=0.001)

    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[1000, 2000], gamma=0.3)


    for i in range(3000):
        rel_aruco_rt = cat_rt_torch(rel_aruco_rq, rel_aruco_t, r_type='quat')
        rel_aruco_pts_ori = torch.einsum('nij,nkj->nki', rel_aruco_rt[:, :3, :3], aruco_pts_ori_th)
        rel_aruco_pts_ori = rel_aruco_pts_ori + rel_aruco_rt[:, :3, 3][:, None]

        fixed_cam_aruco_rt = cat_rt_torch(fixed_cam_aruco_rq_th, fixed_cam_aruco_t_th, r_type='quat')
        aruco_pts_fixed_cam = torch.einsum('mij,nkj->mnki', fixed_cam_aruco_rt[:, :3, :3], rel_aruco_pts_ori)
        aruco_pts_fixed_cam = aruco_pts_fixed_cam + fixed_cam_aruco_rt[:, :3, 3][:, None, None]
        aruco_pts_fixed_cam0 = aruco_pts_fixed_cam[0] # only use cam0

        aruco_pts_fixed_cam = torch.einsum('mij,nkj->mnki', cam_E_th[:, :3, :3], aruco_pts_fixed_cam0)
        aruco_pts_fixed_cam = aruco_pts_fixed_cam + cam_E_th[:, :3, 3][:, None, None]

        aruco_pts2d_fixed_cam = torch.einsum('mij,mnkj->mnki', k4a_cam_K_th, aruco_pts_fixed_cam)
        aruco_pts2d_fixed_cam = aruco_pts2d_fixed_cam[:, :, :, :2] / aruco_pts2d_fixed_cam[:, :, :, 2:]

        fixed_cam_diff = aruco_pts2d_fixed_cam - aruco_corners_fixed_cam
        fixed_cam_diff = fixed_cam_diff[aruco_corners_fixed_cam_valid_mask]
        loss_fixed_cam = torch.mean(torch.norm(fixed_cam_diff, dim=-1))


        # region [viz fixed camera]
        # img0 = cv2.imread("/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-3_all_devices/k4a_000757214012/2025-03-06_12-09-10.rgb.sync.undistort.split_0_cheezit/005300.jpg")
        # img = draw_kpt2d(img0, aruco_pts2d_fixed_cam[4].reshape(-1, 2), color=[255, 0, 0], size=10)
        # img = draw_kpt2d(img, aruco_corners_fixed_cam[4].reshape(-1, 2), color=[0, 0, 255], size=5)
        # cv2.imwrite("tmp.jpg", img)
        # exit()
        # endregion [viz fixed camera]


        float_cam_aruco_rt = cat_rt_torch(float_cam_aruco_rq_th, float_cam_aruco_t_th, r_type='quat')
        aruco_pts_float_cam = torch.einsum('mnij,klj->nmkli', float_cam_aruco_rt[..., :3, :3], rel_aruco_pts_ori)
        aruco_pts_float_cam = aruco_pts_float_cam + float_cam_aruco_rt[..., :3, 3].transpose(0, 1)[:, :, None, None]

        other_pts2d_float_cam = torch.einsum('nij,nmklj->nmkli', other_cam_K_th, aruco_pts_float_cam[:2])
        other_pts2d_float_cam = other_pts2d_float_cam[..., :2] / other_pts2d_float_cam[..., 2:]

        other_cam_diff = other_pts2d_float_cam - aruco_corners_float_cam[:2]
        other_cam_diff = other_cam_diff[aruco_corners_float_cam_valid_mask[:2]]
        loss_other_cam = torch.mean(torch.norm(other_cam_diff, dim=-1))

        # region [viz float camera]
        if i % 100 == 0:
            img0 = cv2.imread("/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/2-1_calib_Aruco/smartphone_MI14PRO/VID_20250324_112131.rgb.sync.undistort/000832.jpg")
            img = draw_kpt2d(img0, other_pts2d_float_cam[0 ,832].reshape(-1, 2), color=[255, 0, 0], size=10)
            img = draw_kpt2d(img, aruco_corners_float_cam[0 ,832].reshape(-1, 2), color=[0, 0, 255], size=5)
            cv2.imwrite("tmp.jpg", img)
        # exit()
        # endregion [viz float camera]

        # aruco_pts_fisheye_cam = aruco_pts_float_cam[2:].reshape(aruco_pts_float_cam.shape[1], -1, 3)
        # fisheye_cam_K_th_tmp = fisheye_cam_K_th.repeat(aruco_pts_fisheye_cam.shape[0], 1, 1)
        # fisheye_dist_coeffs_th_tmp = fisheye_dist_coeffs_th.repeat(aruco_pts_fisheye_cam.shape[0], 1)
        
        # fisheye_pts2d_float_cam = torch.vmap(fisheye_project_points)(aruco_pts_fisheye_cam, fisheye_cam_K_th_tmp, fisheye_dist_coeffs_th_tmp)
        # fisheye_pts2d_float_cam = fisheye_pts2d_float_cam.reshape(aruco_pts_float_cam.shape[1], -1, 4, 2)

        # fisheye_diff = fisheye_pts2d_float_cam - aruco_corners_float_cam[2]
        # fisheye_diff = fisheye_diff[aruco_corners_float_cam_valid_mask[2]]
        # loss_fisheye = torch.mean(torch.norm(fisheye_diff, dim=-1))

        loss = loss_fixed_cam + loss_other_cam #+ loss_fisheye
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


        scheduler.step()

        if i % 100 == 0:
            info = f"[{i}] Loss: {loss.item():.4f} [fixed_cam: {loss_fixed_cam.item():.4f}, other_cam: {loss_other_cam.item():.4f}]"
            print(info)

            fix_cam0 = fixed_cam_aruco_rt[0]
            fix_cam0_inv = torch.linalg.inv(fix_cam0)
            fix_to_float_rt = torch.einsum('mnij,jk->mnik', float_cam_aruco_rt, fix_cam0_inv)
            fix_to_float_rt[matches] = torch.eye(4)
            fix_to_float_rt = fix_to_float_rt.clone().detach().cpu().numpy()

            for i, dir_p in enumerate(other_rgb_dir_ls):
                save_dir = dir_p + save_ext
                os.system(f"rm -rf {save_dir}")
                os.makedirs(save_dir, exist_ok=True)
                for j, name in enumerate(name_ls):
                    p = os.path.join(dir_p, name)
                    if os.path.exists(p):
                        fix_to_float_rt_ij = fix_to_float_rt[j, i]
                        save_p = os.path.join(save_dir, name).replace('.jpg', '.txt')
                        np.savetxt(save_p, fix_to_float_rt_ij, fmt='%.9f')

            # for i, dir_p in enumerate(fisheye_rgb_dir_ls):
            #     save_dir = dir_p + save_ext
            #     os.system(f"rm -rf {save_dir}")
            #     os.makedirs(save_dir, exist_ok=True)
            #     for j, name in enumerate(name_ls):
                    # p = os.path.join(dir_p, name)
                    # if os.path.exists(p):
                    #     fix_to_float_rt_ij = fix_to_float_rt[j, i+2]
                    #     save_p = os.path.join(save_dir, name).replace('.jpg', '.txt')
                    #     np.savetxt(save_p, fix_to_float_rt_ij, fmt='%.9f')


            save_dt = {
                'rel_aruco_rq': rel_aruco_rq.clone().detach().cpu().numpy(),
                'rel_aruco_t': rel_aruco_t.clone().detach().cpu().numpy(),
            }
            save_p = os.path.join(main_dir, '0-0_tmp/rel_aruco_pose.pkl')
            os.makedirs(os.path.dirname(save_p), exist_ok=True)
            with open(save_p, 'wb') as f:
                pickle.dump(save_dt, f)


if __name__ == "__main__":
    ext = '.rgb.sync.undistort'
    # main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/2-1_calib_Aruco"
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-4-1_all_device_2"
    cam_rgb_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"*/*{ext}")))
    save_ext = '.extrinsic'

    cam_K_ls = []
    for dir_p in cam_rgb_dir_ls:
        camera_name = dir_p.split('/')[-2]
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


    # k4a_rgb_dir_ls = [x for x in cam_rgb_dir_ls if 'k4a' in x]
    # other_rgb_dir_ls = [x for x in cam_rgb_dir_ls if 'k4a' not in x and 'fisheye' not in x]
    # fisheye_rgb_dir_ls = [x for x in cam_rgb_dir_ls if 'fisheye' in x]

    k4a_rgb_dir_ls = []
    k4a_cam_K_ls = []
    other_rgb_dir_ls = []
    other_cam_K_ls = []
    fisheye_rgb_dir_ls = []
    fisheye_cam_K_ls = []
    for dir_p, cam_K in zip(cam_rgb_dir_ls, cam_K_ls):
        if 'k4a' in dir_p:
            k4a_rgb_dir_ls.append(dir_p)
            k4a_cam_K_ls.append(cam_K)
        elif 'fisheye' in dir_p:
            fisheye_rgb_dir_ls.append(dir_p)
            fisheye_cam_K_ls.append(cam_K)
        else:
            other_rgb_dir_ls.append(dir_p)
            other_cam_K_ls.append(cam_K)
    k4a_cam_K_ls = np.array(k4a_cam_K_ls)
    other_cam_K_ls = np.array(other_cam_K_ls)
    fisheye_cam_K_ls = np.array(fisheye_cam_K_ls)

    k4a_aruco_pose_dir_ls = [x + '.aruco_5x5_pose' for x in k4a_rgb_dir_ls]
    other_aruco_pose_dir_ls = [x + '.aruco_5x5_pose' for x in other_rgb_dir_ls]
    fisheye_aruco_pose_dir_ls = [x + '.aruco_5x5_pose' for x in fisheye_rgb_dir_ls]


    from lib.camera_transf import CamTransfRt
    rotquat = np.array([
        [-0.1284, -0.4827, -0.2540,  0.8278],
        [ 0.1508, -0.2592, -0.1102,  0.9482],
        [-0.1564, -0.3909, -0.2162,  0.8795],
        [ 0.1008, -0.1770, -0.0905,  0.9752],
        [-0.0806, -0.4401, -0.2059,  0.8684]
    ])
    trans = np.array([
        [ 348.8903, -251.5074,  131.1548],
        [ 257.8759,   52.3483,  244.1363],
        [ 389.3562, -211.5960,  120.3267],
        [ 296.0640,   77.5711,  114.7320],
        [ 268.0904, -203.9328,   71.7604]
    ])

    cam_Rt = CamTransfRt(rotquat, trans)

    cam_E_ls = [np.eye(4)]
    for i in range(rotquat.shape[0]):
        cam_E_ls.append(cam_Rt.get_n2m_Rt(0, i+1))
    cam_E_ls = np.array(cam_E_ls)


    aruco_pts_ori = np.array([
        [-0.5, 0.5, 0],
        [0.5, 0.5, 0],
        [0.5, -0.5, 0],
        [-0.5, -0.5, 0],
    ])[None].repeat(72, axis=0)
    aruco_pts_ori[:72] *= 45
    # aruco_pts_ori[72:] *= 90
    

    with open(os.path.join(main_dir, 'aruco_relative_pose_mean.pkl'), 'rb') as f:
        mean_rel_pose_dt = pickle.load(f)

    init_rel_aruco_pose = np.zeros((72, 4, 4))
    for i, aruco_id in enumerate(mean_rel_pose_dt):
        init_rel_aruco_pose[aruco_id] = mean_rel_pose_dt[aruco_id]

    # for i in range(84):
    #     print(i)
    #     print(init_rel_aruco_pose[i])
    # exit()

    
    # k4a_rgb_dir_ls = [x for x in cam_rgb_dir_ls if 'k4a' in x]
    # other_rgb_dir_ls = [x for x in cam_rgb_dir_ls if 'k4a' not in x and 'fisheye' not in x]
    # fisheye_rgb_dir_ls = [x for x in cam_rgb_dir_ls if 'fisheye' in x]
    
    # k4a_aruco_pose_dir_ls = [x + '.aruco_5x5_pose' for x in k4a_rgb_dir_ls]
    # other_aruco_pose_dir_ls = [x + '.aruco_5x5_pose' for x in other_rgb_dir_ls]
    # fisheye_aruco_pose_dir_ls = [x + '.aruco_5x5_pose' for x in fisheye_rgb_dir_ls]
    optim_float_camera(
        k4a_rgb_dir_ls,
        k4a_aruco_pose_dir_ls,
        other_rgb_dir_ls,
        other_aruco_pose_dir_ls,
        # fisheye_rgb_dir_ls,
        # fisheye_aruco_pose_dir_ls,
        k4a_cam_K_ls, 
        other_cam_K_ls,
        # fisheye_cam_K_ls,
        # fisheye_dist_coeffs,
        cam_E_ls, 
        aruco_pts_ori, 
        init_rel_aruco_pose
    )

