import pickle
import numpy as np
import cv2
from collections import defaultdict
from scipy.spatial.transform import Rotation as R
import av
import torch
import roma
import os
import natsort
import glob
from tqdm import tqdm

np.set_printoptions(suppress=True, precision=4)

from lib.rel_rt_transf import RelTransfRt
from lib.avg_rot import average_quaternion_numpy, average_quaternion_torch


def cal_chboard_angle(rvec):
    rmat = R.from_rotvec(rvec[:, 0]).as_matrix()
    zvec = rmat[:, 2]
    op_vec = np.array([0, 0, 1])
    angle = np.rad2deg(np.arccos(np.dot(zvec, op_vec)))
    return angle


def clean_data_ls(data_ls):
    valid_mask_ls = []
    min_len = np.inf
    max_len = 0
    for i, data in enumerate(data_ls):
        valid_mask = []
        for j, d in enumerate(data):
            if d[0] is not None and len(d[0]) > 12:
                valid_mask.append(True)
            else:
                data_ls[i][j] = (None, None, None, None)
                valid_mask.append(False)

        if len(valid_mask) < min_len:
            min_len = len(valid_mask)
        if len(valid_mask) > max_len:
            max_len = len(valid_mask)

        valid_mask = np.array(valid_mask)
        valid_mask_ls.append(valid_mask)

    for i, valid_mask in enumerate(valid_mask_ls):
        valid_mask_ls[i] = np.concatenate([valid_mask, np.zeros(max_len - len(valid_mask))])
        valid_mask_ls[i][min_len:] = False

    valid_mask_ls = np.array(valid_mask_ls)
    valid_num = valid_mask_ls.sum(axis=0)
    iso_mask = valid_num == 1
    valid_mask_ls[:, iso_mask] = False
    valid_mask = valid_mask_ls.sum(axis=0).astype(bool)

    clean_data_ls = []
    for i in range(valid_mask_ls.shape[0]):
        clean_data = []
        for j in range(valid_mask_ls.shape[1]):
            if valid_mask[j]:
                clean_data.append(data_ls[i][j])
        clean_data_ls.append(clean_data)

    return clean_data_ls, valid_mask


def initial_process(data_ls, intrinsic_ls):
    num_camera = len(data_ls)
    num_frame = len(data_ls[0])

    frame_shared_pt_id_ls = []
    avg_shared_data = defaultdict(list)
    max_point_num = 0

    for i in range(num_frame):
        valid_camera_id_ls = []
        for j in range(num_camera):
            data_ls[j][i] = list(data_ls[j][i])
            rvec = None
            tvec = None
            if data_ls[j][i][0] is not None:

                device_serial = device_serial_ls[j]
                intrinsic = intrinsic_ls[device_serial]
                distortion = np.zeros(5)
                flag, _rvec, _tvec = cv2.solvePnP(data_ls[j][i][3], data_ls[j][i][2], intrinsic, distortion)
                # flag, _rvec, _tvec, inliers = cv2.solvePnPRansac(data_ls[j][i][3], data_ls[j][i][2], intrinsic, distortion)

                # _rmat = R.from_rotvec(_rvec[:, 0]).as_matrix()
                # _zvec = _rmat[:, 2]
                # opim_vec = np.array([0, 0, 1])
                # angle = cal_angle_between_two_vectors(_zvec, opim_vec)
                # if np.abs(angle - 90) < 20 or np.abs(angle) < 15:
                #     flag = False

                # the r, t are from world to camera
                angle = cal_chboard_angle(_rvec)

                if np.abs(angle - 90) < 30 or np.abs(angle) < 10:
                    flag = False

                if len(data_ls[j][i][0]) > max_point_num:
                    max_point_num = len(data_ls[j][i][0])

                if flag:
                    rvec = _rvec
                    tvec = _tvec
                    valid_camera_id_ls.append(j)
                else:
                    data_ls[j][i] = [None, None, None, None]

            data_ls[j][i].append(rvec)
            data_ls[j][i].append(tvec)
            # data_ls[j][i] = [id,      ori_3d,     img_2d,     phy_3d,     rvec,   tvec    ]
            # data_ls[j][i] = [(n,1),   (n, 1, 3),  (n, 1, 2),  (n, 1, 3),  (3, 1), (3, 1)  ]

        shared_pt_id_ls = defaultdict(list)
        for n in valid_camera_id_ls:
            for m in valid_camera_id_ls:
                if m <= n:
                    continue

                n_seen_id = set(data_ls[n][i][0].squeeze().tolist())
                m_seen_id = set(data_ls[m][i][0].squeeze().tolist())
                intersect_id = n_seen_id & m_seen_id
                if len(intersect_id) < 8:
                    continue
                else:
                    n_ordered_id = []
                    m_ordered_id = []
                    for idx in intersect_id:
                        noi = np.where(data_ls[n][i][0] == idx)[0][0]
                        moi = np.where(data_ls[m][i][0] == idx)[0][0]
                        n_ordered_id.append(noi)
                        m_ordered_id.append(moi)
                    n_ordered_id = np.array(n_ordered_id)
                    m_ordered_id = np.array(m_ordered_id)
                    shared_pt_id_ls[(n, m)] = (n_ordered_id, m_ordered_id)
                    shared_pt_id_ls[(m, n)] = (m_ordered_id, n_ordered_id)

                    avg_shared_data[(n, m)].append((data_ls[n][i], data_ls[m][i]))

        frame_shared_pt_id_ls.append(shared_pt_id_ls)

    # for the cameras that have shared points
    initial_Rt_dt = {}
    for n in range(num_camera):
        initial_Rt_dt[(n, n)] = np.eye(4)
        for m in range(n + 1, num_camera):
            if len(avg_shared_data[(n, m)]) > 0:
                n2m_q_ls = []
                n2m_t_ls = []
                for data_n, data_m in avg_shared_data[(n, m)]:
                    cam_n_rvec = data_n[4].squeeze()
                    cam_n_tvec = data_n[5].squeeze()
                    cam_m_rvec = data_m[4].squeeze()
                    cam_m_tvec = data_m[5].squeeze()

                    cam_n_rmat = R.from_rotvec(cam_n_rvec).as_matrix()
                    cam_m_rmat = R.from_rotvec(cam_m_rvec).as_matrix()

                    cam_n_Rt = np.concatenate([cam_n_rmat, cam_n_tvec[:, None]], axis=1)
                    cam_n_Rt = np.vstack([cam_n_Rt, np.array([0, 0, 0, 1])])
                    cam_m_Rt = np.concatenate([cam_m_rmat, cam_m_tvec[:, None]], axis=1)
                    cam_m_Rt = np.vstack([cam_m_Rt, np.array([0, 0, 0, 1])])

                    n2m_t = cam_m_Rt @ np.linalg.inv(cam_n_Rt)
                    n2m_q = R.from_matrix(n2m_t[:3, :3]).as_quat()
                    n2m_t = n2m_t[:3, 3]

                    n2m_q_ls.append(n2m_q)
                    n2m_t_ls.append(n2m_t)

                n2m_q_ls = np.array(n2m_q_ls)
                n2m_t_ls = np.array(n2m_t_ls)

                n2m_q = average_quaternion_numpy(n2m_q_ls)
                n2m_t = n2m_t_ls.mean(axis=0)

                n2m_rmat = R.from_quat(n2m_q).as_matrix()
                n2m_rt = np.concatenate([n2m_rmat, n2m_t[:, None]], axis=1)
                n2m_rt = np.vstack([n2m_rt, np.array([0, 0, 0, 1])])

                initial_Rt_dt[(n, m)] = n2m_rt
                initial_Rt_dt[(m, n)] = np.linalg.inv(initial_Rt_dt[(n, m)])

    # import pprint
    # pprint.pprint(initial_Rt_dt)
    # # for the cameras that have no shared points
    # for n in range(num_camera):

    #     for m in range(n+1, num_camera):
    #         if (n, m) not in initial_Rt_dt:
    #             best_k = 5
    #             best_val = 0
    #             for k in range(num_camera):
    #                 nk = best_shared_num[(n, k)]
    #                 mk = best_shared_num[(m, k)]
    #                 if nk * mk > best_val:
    #                     best_val = nk * mk
    #                     best_k = k

    #             initial_Rt_dt[(n, m)] = initial_Rt_dt[(n, best_k)] @ initial_Rt_dt[(best_k, m)]
    #             initial_Rt_dt[(m, n)] = np.linalg.inv(initial_Rt_dt[(n, m)])

    return initial_Rt_dt, data_ls, frame_shared_pt_id_ls, max_point_num


def optimize_Rt(
    initial_Rt_dt,
    data_ls,
    frame_shared_pt_id_ls,
    intrinsic_ls,
    epoch_num=1000,
    accumulate_num=200,
):
    num_camera = len(data_ls)
    num_frame = len(data_ls[0])

    for i in range(num_camera):
        for j in range(num_frame):
            if data_ls[i][j][0] is not None:
                for k in range(len(data_ls[i][j])):
                    if data_ls[i][j][k].dtype not in [np.int32, np.int64]:
                        data_ls[i][j][k] = torch.from_numpy(data_ls[i][j][k][:, 0]).to(torch.float32)
                    else:
                        data_ls[i][j][k] = torch.from_numpy(data_ls[i][j][k][:, 0]).to(torch.int32)
    for i in range(num_frame):
        for k, v in frame_shared_pt_id_ls[i].items():
            shared_n = torch.from_numpy(frame_shared_pt_id_ls[i][k][0]).to(torch.int32)
            shared_m = torch.from_numpy(frame_shared_pt_id_ls[i][k][1]).to(torch.int32)
            frame_shared_pt_id_ls[i][k] = (shared_n, shared_m)

    cam_R_quat = torch.zeros(num_camera - 1, 4)
    cam_t = torch.zeros(num_camera - 1, 3)
    for i in range(num_camera - 1):
        j = i + 1
        cam_1_to_2_Rt = initial_Rt_dt[(i, j)]
        cam_1_to_2_R = torch.from_numpy(cam_1_to_2_Rt[:3, :3]).to(torch.float32)
        cam_1_to_2_R = roma.rotmat_to_unitquat(cam_1_to_2_R)
        cam_1_to_2_t = torch.from_numpy(cam_1_to_2_Rt[:3, 3]).to(torch.float32)
        cam_R_quat[i] = cam_1_to_2_R
        cam_t[i] = cam_1_to_2_t

    w2c_R_quat = torch.zeros(num_frame, num_camera, 4)
    w2c_t = torch.zeros(num_frame, num_camera, 3)
    for i in range(num_frame):
        for j in range(num_camera):
            if data_ls[j][i][0] is not None:
                w2c_R_vec = data_ls[j][i][4]
                w2c_R_vec = w2c_R_vec.to(torch.float32)
                w2c_R_quat[i, j] = roma.rotvec_to_unitquat(w2c_R_vec)
                w2c_t[i, j] = data_ls[j][i][5].to(torch.float32)

    cam_R_quat = cam_R_quat.requires_grad_(True)
    cam_t = cam_t.requires_grad_(True)
    w2c_R_quat = w2c_R_quat.requires_grad_(True)
    w2c_t = w2c_t.requires_grad_(True)

    cam_Rt = RelTransfRt(cam_R_quat, cam_t)

    intrinsic = []
    for device_serial in device_serial_ls:
        intrinsic.append(intrinsic_ls[device_serial])
    intrinsic = torch.from_numpy(np.array(intrinsic)).to(torch.float32)

    optimizer = torch.optim.AdamW(
        [
            {
                'params': cam_R_quat,
                'lr': 1e-4
            },
            {
                'params': cam_t,
                'lr': 1e-2
            },
            {
                'params': w2c_R_quat,
                'lr': 1e-4
            },
            {
                'params': w2c_t,
                'lr': 1e-2
            },
            # {'params': w2c_R_quat, 'lr':0},
            # {'params': w2c_t, 'lr': 0},
        ],
        weight_decay=1e-4,
        betas=(0.9, 0.999))

    milestone = [100, 200]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestone, gamma=0.3)

    validation(cam_Rt, w2c_R_quat, w2c_t, data_ls, frame_shared_pt_id_ls, intrinsic)

    accum_step = 0
    for epoch in range(epoch_num):
        random_index = np.arange(num_frame)
        np.random.shuffle(random_index)

        loss = torch.tensor([0])
        # bar = tqdm(random_index, desc=f'epoch {epoch}')
        iter_num = 0
        overall_loss_reproj = 0
        overall_loss_proj = 0
        for i in random_index:
            data_i = [data_ls[j][i] for j in range(len(data_ls))]
            # data_i = [cam_data, ...]
            # cam_data = [id, ori_3d, img_2d, phy_3d, rvec, tvec]

            shared_pt_id_dt = frame_shared_pt_id_ls[i]
            # {(n, m): (n_ordered_id, m_ordered_id)}

            error_reproj = []
            error_proj = []
            for n in range(num_camera):
                for m in range(n + 1, num_camera):
                    if (n, m) in shared_pt_id_dt:
                        n_ordered_id, m_ordered_id = shared_pt_id_dt[(n, m)]
                        n_2d = data_i[n][2][n_ordered_id]
                        n_w2c_Rvec = w2c_R_quat[i, n]
                        n_w2c_tvec = w2c_t[i, n]
                        n_w2c_Rmat = roma.unitquat_to_rotmat(n_w2c_Rvec)
                        n_w2c_Rt = torch.cat([n_w2c_Rmat, n_w2c_tvec[:, None]], dim=1)
                        n_phy_3d = data_i[n][3][n_ordered_id]
                        n_cam_3d = n_phy_3d @ n_w2c_Rt[:3, :3].T + n_w2c_Rt[:3, 3]

                        m_2d = data_i[m][2][m_ordered_id]
                        m_w2c_Rvec = w2c_R_quat[i, m]
                        m_w2c_tvec = w2c_t[i, m]
                        m_w2c_Rmat = roma.unitquat_to_rotmat(m_w2c_Rvec)
                        m_w2c_Rt = torch.cat([m_w2c_Rmat, m_w2c_tvec[:, None]], dim=1)
                        m_phy_3d = data_i[m][3][m_ordered_id]
                        m_cam_3d = m_phy_3d @ m_w2c_Rt[:3, :3].T + m_w2c_Rt[:3, 3]

                        n2m_Rt = cam_Rt.get_n2m_Rt(n, m)
                        m2n_Rt = cam_Rt.get_n2m_Rt(m, n)

                        n2m_cam_3d = n_cam_3d @ n2m_Rt[:3, :3].T + n2m_Rt[:3, 3]
                        m2n_cam_3d = m_cam_3d @ m2n_Rt[:3, :3].T + m2n_Rt[:3, 3]

                        n2m_cam_2d = n2m_cam_3d @ intrinsic[m].T
                        n2m_cam_2d = n2m_cam_2d[:, :2] / n2m_cam_2d[:, 2:3]

                        m2n_cam_2d = m2n_cam_3d @ intrinsic[n].T
                        m2n_cam_2d = m2n_cam_2d[:, :2] / m2n_cam_2d[:, 2:3]

                        error_reproj.append(n2m_cam_2d - m_2d)
                        error_reproj.append(m2n_cam_2d - n_2d)

                        m_proj_2d = m_cam_3d @ intrinsic[m].T
                        m_proj_2d = m_proj_2d[:, :2] / m_proj_2d[:, 2:3]
                        n_proj_2d = n_cam_3d @ intrinsic[n].T
                        n_proj_2d = n_proj_2d[:, :2] / n_proj_2d[:, 2:3]
                        error_proj.append(m_proj_2d - m_2d)
                        error_proj.append(n_proj_2d - n_2d)

            if len(error_reproj) > 0:
                error_reproj = torch.concat(error_reproj, dim=0)
                error_proj = torch.concat(error_proj, dim=0)
                loss_reproj = torch.linalg.norm(error_reproj, axis=1).mean()
                loss_proj = torch.linalg.norm(error_proj, axis=1).mean()
                loss = loss_reproj + loss_proj
                loss.backward()
                accum_step += 1
                overall_loss_reproj += loss_reproj.item()
                overall_loss_proj += loss_proj.item()

            if accum_step == accumulate_num:
                for param_group in optimizer.param_groups:
                    for param in param_group['params']:
                        param.grad /= accumulate_num

                optimizer.step()
                optimizer.zero_grad()
                accum_step = 0

                lr = optimizer.param_groups[0]['lr']
                info = f'epoch: {epoch} iter {iter_num} lr: {lr:.2e} acc_step: {accum_step} loss_reproj: {overall_loss_reproj / iter_num:.4f} loss_proj: {overall_loss_proj / iter_num:.4f}'
                print(info)
                # bar.set_description(info)
                if num_frame - iter_num < accumulate_num:
                    break

            iter_num += 1

        scheduler.step()

        if epoch % 5 == 0:
            validation(cam_Rt, w2c_R_quat, w2c_t, data_ls, frame_shared_pt_id_ls, intrinsic)

        print(cam_Rt.cam_R_quat)
        print(cam_Rt.cam_t)

        # save_dt = {
        #     'cam_R_quat': cam_Rt.cam_R_quat.detach().cpu().numpy(),
        #     'cam_t': cam_Rt.cam_t.detach().cpu().numpy(),
        #     'w2c_R_quat': w2c_R_quat.detach().cpu().numpy(),
        #     'w2c_t': w2c_t.detach().cpu().numpy(),
        # }
        # with open(op_save_path, 'wb') as f:
        #     pickle.dump(save_dt, f)

        os.makedirs(os.path.join(main_dir, "0-0_tmp"), exist_ok=True)
        np.savetxt(os.path.join(main_dir, "0-0_tmp", "k4a_extrinsic_rq.txt"), cam_Rt.cam_R_quat.detach().cpu().numpy())
        np.savetxt(os.path.join(main_dir, "0-0_tmp", "k4a_extrinsic_t.txt"), cam_Rt.cam_t.detach().cpu().numpy())


@torch.no_grad()
def validation(cam_Rt, w2c_R_quat, w2c_t, data_ls, frame_shared_pt_id_ls, intrinsic):
    num_camera = len(data_ls)
    num_frame = len(data_ls[0])

    data_index = np.arange(num_frame)
    # bar = tqdm(data_index, desc=f'validation')
    iter_num = 0
    loss_reproj = [[[] for _ in range(num_camera)] for _ in range(num_camera)]
    loss_proj = [[] for _ in range(num_camera)]
    for i in data_index:
        data_i = [data_ls[j][i] for j in range(len(data_ls))]
        # data_i = [cam_data, ...]
        # cam_data = [id, ori_3d, img_2d, phy_3d, rvec, tvec]

        shared_pt_id_dt = frame_shared_pt_id_ls[i]
        # {(n, m): (n_ordered_id, m_ordered_id)}

        error_reproj = []
        error_proj = []

        for n in range(num_camera):
            for m in range(n + 1, num_camera):
                if (n, m) in shared_pt_id_dt:
                    n_ordered_id, m_ordered_id = shared_pt_id_dt[(n, m)]
                    n_2d = data_i[n][2][n_ordered_id]
                    n_w2c_Rvec = w2c_R_quat[i, n]
                    n_w2c_tvec = w2c_t[i, n]
                    n_w2c_Rmat = roma.unitquat_to_rotmat(n_w2c_Rvec)
                    n_w2c_Rt = torch.cat([n_w2c_Rmat, n_w2c_tvec[:, None]], dim=1)
                    n_phy_3d = data_i[n][3][n_ordered_id]
                    n_cam_3d = n_phy_3d @ n_w2c_Rt[:3, :3].T + n_w2c_Rt[:3, 3]

                    m_2d = data_i[m][2][m_ordered_id]
                    m_w2c_Rvec = w2c_R_quat[i, m]
                    m_w2c_tvec = w2c_t[i, m]
                    m_w2c_Rmat = roma.unitquat_to_rotmat(m_w2c_Rvec)
                    m_w2c_Rt = torch.cat([m_w2c_Rmat, m_w2c_tvec[:, None]], dim=1)
                    m_phy_3d = data_i[m][3][m_ordered_id]
                    m_cam_3d = m_phy_3d @ m_w2c_Rt[:3, :3].T + m_w2c_Rt[:3, 3]

                    n2m_Rt = cam_Rt.get_n2m_Rt(n, m)
                    m2n_Rt = cam_Rt.get_n2m_Rt(m, n)

                    n2m_cam_3d = n_cam_3d @ n2m_Rt[:3, :3].T + n2m_Rt[:3, 3]
                    m2n_cam_3d = m_cam_3d @ m2n_Rt[:3, :3].T + m2n_Rt[:3, 3]

                    n2m_cam_2d = n2m_cam_3d @ intrinsic[m].T
                    n2m_cam_2d = n2m_cam_2d[:, :2] / n2m_cam_2d[:, 2:3]

                    m2n_cam_2d = m2n_cam_3d @ intrinsic[n].T
                    m2n_cam_2d = m2n_cam_2d[:, :2] / m2n_cam_2d[:, 2:3]

                    n2m_error = torch.linalg.norm(n2m_cam_2d - m_2d, axis=1)
                    m2n_error = torch.linalg.norm(m2n_cam_2d - n_2d, axis=1)
                    loss_reproj[n][m].append(n2m_error)
                    loss_reproj[m][n].append(m2n_error)

                    m_proj_2d = m_cam_3d @ intrinsic[m].T
                    m_proj_2d = m_proj_2d[:, :2] / m_proj_2d[:, 2:3]
                    n_proj_2d = n_cam_3d @ intrinsic[n].T
                    n_proj_2d = n_proj_2d[:, :2] / n_proj_2d[:, 2:3]
                    m_proj_error = torch.linalg.norm(m_proj_2d - m_2d, axis=1)
                    n_proj_error = torch.linalg.norm(n_proj_2d - n_2d, axis=1)
                    loss_proj[n].append(n_proj_error)
                    loss_proj[m].append(m_proj_error)

    for n in range(num_camera):
        for m in range(num_camera):
            if len(loss_reproj[n][m]) == 0:
                loss_reproj[n][m] = 0
            else:
                loss_reproj[n][m] = torch.cat(loss_reproj[n][m], axis=0)
                loss_reproj[n][m] = loss_reproj[n][m].mean()

        if len(loss_proj[n]) == 0:
            loss_proj[n] = 0
        else:
            loss_proj[n] = torch.cat(loss_proj[n], axis=0)
            loss_proj[n] = loss_proj[n].mean()

    loss_reproj = torch.tensor(loss_reproj).numpy()
    loss_proj = torch.tensor(loss_proj).numpy()

    print("cross-camera reprojection error:")
    print(loss_reproj)
    print("camera projection error:")
    print(loss_proj)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--main_dir",
        type=str,
        default="/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-0-0_calib_multi_k4a")
    args = parser.parse_args()

    main_dir = args.main_dir

    ext = '.rgb.sync.undistort.corners.pkl'
    # main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-0-0_calib_multi_k4a"
    data_path_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"k4a_*/*{ext}")))
    # data_path_ls = [
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000050215012/2025-02-18_11-52-40.rgb_split_0.corners.pkl",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000619514412/2025-02-18_11-52-40.rgb_split_0.corners.pkl",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000623301312/2025-02-18_10-47-00.rgb_split_0.corners.pkl",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000756301312/2025-02-18_10-47-00.rgb_split_0.corners.pkl",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000757214012/2025-02-18_11-56-12.rgb_split_0.corners.pkl",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/001512595012/2025-02-18_11-56-12.rgb_split_0.corners.pkl",
    # ]
    initial_data_save_path = rf"{main_dir}/0-0_tmp/rgb_initial.pkl"
    # op_save_path = rf"{main_dir}/0-0_tmp/rgb_optim.pkl"

    # region [Intrinsic & Distortion]
    device_serial_ls = []
    for data_path in data_path_ls:
        name = os.path.split(os.path.split(data_path)[0])[-1]
        device_serial = name.split('_')[-1]
        device_serial_ls.append(device_serial)

    is_load_initial_data = os.path.exists(initial_data_save_path)

    from lib.camera_info import AZURE_KINECT
    intrinsic_ls = {}
    for device_serial in device_serial_ls:
        intrinsic_ls[device_serial] = AZURE_KINECT[device_serial]['1080P']['INTRINSIC']
    # endregion [Intrinsic]

    # region [load 2D & 3D points]
    # if is_load_initial_data:
    #     with open(initial_data_save_path, 'rb') as f:
    #         initial_Rt_dt, data_ls, frame_shared_pt_id_ls, max_point_num = pickle.load(f)

    # else:
    data_ls = []
    for data_path in data_path_ls:
        with open(data_path, 'rb') as f:
            data_ls.append(pickle.load(f))

    data_ls, valid_mask = clean_data_ls(data_ls)
    print('clean data done')

    initial_Rt_dt, data_ls, frame_shared_pt_id_ls, max_point_num = initial_process(data_ls, intrinsic_ls)
    print('initial process done')

    tmp_initial_data = [initial_Rt_dt, data_ls, frame_shared_pt_id_ls, max_point_num, valid_mask]
    os.makedirs(os.path.dirname(initial_data_save_path), exist_ok=True)
    with open(initial_data_save_path, 'wb') as f:
        pickle.dump(tmp_initial_data, f)
    # endregion [load 2D & 3D points]

    optimize_Rt(
        initial_Rt_dt,
        data_ls,
        frame_shared_pt_id_ls,
        intrinsic_ls,
        epoch_num=1000,
        accumulate_num=500,
    )

    # [[0.     0.5568 1.2585 0.753  0.     0.    ]
    # [0.6765 0.     1.3237 0.7    1.3001 0.5391]
    # [1.5475 1.5243 0.     0.5501 0.7661 0.6048]
    # [1.2969 1.2318 0.748  0.     0.7835 0.5443]
    # [0.     1.778  0.8784 0.6474 0.     0.52  ]
    # [0.     0.7297 0.6845 0.5141 0.8011 0.    ]]
    # camera projection error:
    # [0.6667 0.559  0.5299 0.4058 0.6817 0.4475]

    # tensor([[ 0.0337, -0.3945, -0.0704,  0.9146],
    #     [-0.0301, -0.6741, -0.1142,  0.7289],
    #     [ 0.0422, -0.4456, -0.1115,  0.8842],
    #     [-0.0282, -0.5150, -0.0983,  0.8551],
    #         [ 0.0104,  0.2491,  0.0666,  0.9650]], requires_grad=True)
    # tensor([[ 924.8428,   77.5206,  482.9994],
    #         [2502.9875, -330.6490, 1920.8313],
    #         [1071.9847, -103.7346,  371.7149],
    #         [1363.7180, -292.4016, 1527.2543],
    #         [-867.2410,  -45.0062,   48.5180]], requires_grad=True)

    # cross-camera reprojection error:
    # [[0.     2.7461 0.     0.     0.     0.    ]
    # [2.1864 0.     2.0386 0.     0.     0.    ]
    # [0.     2.028  0.     0.7094 1.1552 2.9375]
    # [0.     0.     0.8498 0.     2.2096 2.9549]
    # [0.     0.     4.0786 3.5567 0.     1.0399]
    # [0.     0.     2.2542 2.7408 1.4068 0.    ]]
    # camera projection error:
    # [0.9682 1.2851 0.4987 0.4349 0.9773 1.2748]
    # epoch: 769 iter 4948 lr: 2.70e-07 loss_reproj: 2.2030 loss_proj: 1.0163

# tensor([[-0.1374, -0.4858, -0.2506,  0.8258],
#         [ 0.1612, -0.2583, -0.1068,  0.9469],
#         [-0.1577, -0.3911, -0.2162,  0.8801],
#         [ 0.1015, -0.1771, -0.0907,  0.9753],
#         [-0.0813, -0.4397, -0.2064,  0.8706]], requires_grad=True)
# tensor([[ 347.9003, -249.0916,  137.5535],
#         [ 258.6821,   51.5804,  243.1439],
#         [ 390.0245, -213.0262,  119.6181],
#         [ 296.5571,   78.0992,  115.3964],
#         [ 268.6212, -205.3658,   70.3195]], requires_grad=True)
