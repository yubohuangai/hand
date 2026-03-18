import os
import glob
import pickle
import numpy as np
import cv2
import natsort
from scipy.spatial.transform import Rotation as R
from collections import defaultdict
import tqdm

from lib.avg_rot import average_quaternion_numpy
from lib.camera_transf import CamTransfRt


def cal_float_cam_extrinsic(main_dir, desk2k4a_rt):
    ...


def cal_desk2k4a_rt(d2c_p_ls, k4a_extrinsic):
    k4a_d2c_rt_ls = defaultdict(list)
    for d2c_p in tqdm.tqdm(d2c_p_ls):
        d2c_rt = np.loadtxt(d2c_p)
        if "k4a_000050215012" in d2c_p:
            k4a_d2c_rt_ls["k4a_000050215012"].append(d2c_rt)
        elif "k4a_000619514412" in d2c_p:
            k4a_d2c_rt_ls["k4a_000619514412"].append(d2c_rt)
        elif "k4a_000623301312" in d2c_p:
            k4a_d2c_rt_ls["k4a_000623301312"].append(d2c_rt)
        elif "k4a_000756301312" in d2c_p:
            k4a_d2c_rt_ls["k4a_000756301312"].append(d2c_rt)
        elif "k4a_000757214012" in d2c_p:
            k4a_d2c_rt_ls["k4a_000757214012"].append(d2c_rt)
        elif "k4a_001512595012" in d2c_p:
            k4a_d2c_rt_ls["k4a_001512595012"].append(d2c_rt)

    k4a_rt_ls = []
    for k, v in k4a_d2c_rt_ls.items():
        rt_ls = np.stack(v, axis=0)
        rm_ls = rt_ls[:, :3, :3]
        rq_ls = R.from_matrix(rm_ls).as_quat()
        rq_avg = average_quaternion_numpy(rq_ls)
        rm_avg = R.from_quat(rq_avg).as_matrix()
        tm_ls = rt_ls[:, :3, 3]
        tm_avg = np.mean(tm_ls, axis=0)
        rt_avg = np.eye(4)
        rt_avg[:3, :3] = rm_avg
        rt_avg[:3, 3] = tm_avg
        k4a_d2c_rt_ls[k] = rt_avg
        k4a_rt_ls.append(rt_avg)

    k4a_rt_ls = np.stack(k4a_rt_ls, axis=0)
    # # tmp
    # k4a_rt_inv = [np.linalg.inv(x) for x in k4a_rt_ls[1:]]
    # k4a_rt_inv = np.stack(k4a_rt_inv, axis=0)
    # n_to_0 = np.einsum('cij,cjk->cik', k4a_rt_ls[[0]], k4a_rt_inv)

    # q = np.loadtxt("/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/subject_08/pengyu_calib/0-0_tmp/k4a_extrinsic_rq.txt")
    # t = np.loadtxt("/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/subject_08/pengyu_calib/0-0_tmp/k4a_extrinsic_t.txt")
    # from lib.camera_transf import CamTransfRt
    # cam_transf = CamTransfRt(
    #     q, t
    # )
    # theta_to_n = [cam_transf.get_n2m_Rt(0, i) for i in range(1, 6)]
    # n_to_theta = [cam_transf.get_n2m_Rt(i, 0) for i in range(1, 6)]
    # theta_to_0 = np.einsum('cij,cjk->cik', n_to_0, theta_to_n)
    # r = theta_to_0[:, :3, :3]
    # t = theta_to_0[:, :3, 3]
    # rq = R.from_matrix(r).as_quat()
    # rq_avg = average_quaternion_numpy(rq)
    # rm_avg = R.from_quat(rq_avg).as_matrix()
    # t_avg = np.mean(t, axis=0)
    # theta_to_0_avg = np.eye(4)
    # theta_to_0_avg[:3, :3] = rm_avg
    # theta_to_0_avg[:3, 3] = t_avg

    # print(theta_to_0)

    # n_to_theta_to_0 = np.einsum('cij,jk->cik', theta_to_n, np.linalg.inv(theta_to_0_avg))
    # print(n_to_theta_to_0)
    # r = n_to_theta_to_0[:, :3, :3]
    # t = n_to_theta_to_0[:, :3, 3]
    # rq = R.from_matrix(r).as_quat()
    # np.savetxt("rq.txt", rq)
    # np.savetxt("t.txt", t)
    # exit()
    # # tmp
    k4a0_d2c_rt_ls = np.einsum('cij,cjk->cik', k4a_extrinsic, k4a_rt_ls)
    
    rm = k4a0_d2c_rt_ls[:, :3, :3]
    rq = R.from_matrix(rm).as_quat()
    t = k4a0_d2c_rt_ls[:, :3, 3]
    rq_avg = average_quaternion_numpy(rq)
    rm_avg = R.from_quat(rq_avg).as_matrix()
    tm_avg = np.mean(t, axis=0)
    rt_avg = np.eye(4)
    rt_avg[:3, :3] = rm_avg
    rt_avg[:3, 3] = tm_avg
    return rt_avg


def cal_other_to_k4a_rt(d2c_p_ls, desk2k4a0_rt):
    for d2c_p in tqdm.tqdm(d2c_p_ls):
        if 'k4a' not in d2c_p:
            d2c_rt = np.loadtxt(d2c_p)
            other2k4a_rt = d2c_rt @ np.linalg.inv(desk2k4a0_rt)
            save_path = d2c_p.replace("desk2cam_rt", "cam_extrinsic")
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            np.savetxt(save_path, other2k4a_rt)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--main_dir", type=str, required=True)
    parser.add_argument("--k4a_extrinsic_dir", type=str, required=True)
    args = parser.parse_args()

    main_dir = args.main_dir

    ext = 'desk2cam_rt'
    # main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Jun"
    
    d2c_p_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, '1-0_split', f"*/*/desk2cam_rt/*.txt")))


    k4a_extrinsic_dir = args.k4a_extrinsic_dir
    k4a_extrinsic_rq = np.loadtxt(os.path.join(k4a_extrinsic_dir, 'k4a_extrinsic_rq.txt'))
    k4a_extrinsic_t = np.loadtxt(os.path.join(k4a_extrinsic_dir, 'k4a_extrinsic_t.txt'))
    k4a_cam_transf = CamTransfRt(k4a_extrinsic_rq, k4a_extrinsic_t)
    k4a_extrinsic_ls = [k4a_cam_transf.get_n2m_Rt(0, i) for i in range(6)]
    k4a_extrinsic_ls = np.array(k4a_extrinsic_ls)

    desk2k4a0_rt = cal_desk2k4a_rt(d2c_p_ls, np.array([k4a_cam_transf.get_n2m_Rt(i, 0) for i in range(6)]))
    cal_other_to_k4a_rt(d2c_p_ls, desk2k4a0_rt)

    d2c_p_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, '1-0_split', f"*/*/{ext}/*.txt")))
    if len(d2c_p_ls) == 0:
        raise ValueError(f'No data found in {os.path.join(main_dir, "1-0_split", f"*/*/{ext}/*.txt")}')

    k4a_0_d2c_p = [x for x in d2c_p_ls if 'k4a_000050215012' in x]
    k4a_0_d2c_rt = np.stack([np.loadtxt(x) for x in k4a_0_d2c_p], axis=0)
    k4a_0_d2c_r = k4a_0_d2c_rt[:, :3, :3]
    k4a_0_d2c_rq = R.from_matrix(k4a_0_d2c_r).as_quat()
    k4a_0_d2c_rq_avg = average_quaternion_numpy(k4a_0_d2c_rq)
    k4a_0_d2c_r_avg = R.from_quat(k4a_0_d2c_rq_avg).as_matrix()
    k4a_0_d2c_t_avg = np.mean(k4a_0_d2c_rt[:, :3, 3], axis=0)
    k4a_0_d2c_rt_avg = np.eye(4)
    k4a_0_d2c_rt_avg[:3, :3] = k4a_0_d2c_r_avg
    k4a_0_d2c_rt_avg[:3, 3] = k4a_0_d2c_t_avg

    k4a_1_d2c_p = [x for x in d2c_p_ls if 'k4a_000619514412' in x]
    k4a_1_d2c_rt = np.stack([np.loadtxt(x) for x in k4a_1_d2c_p], axis=0)
    k4a_1_d2c_r = k4a_1_d2c_rt[:, :3, :3]
    k4a_1_d2c_rq = R.from_matrix(k4a_1_d2c_r).as_quat()
    k4a_1_d2c_rq_avg = average_quaternion_numpy(k4a_1_d2c_rq)
    k4a_1_d2c_r_avg = R.from_quat(k4a_1_d2c_rq_avg).as_matrix()
    k4a_1_d2c_t_avg = np.mean(k4a_1_d2c_rt[:, :3, 3], axis=0)
    k4a_1_d2c_rt_avg = np.eye(4)
    k4a_1_d2c_rt_avg[:3, :3] = k4a_1_d2c_r_avg
    k4a_1_d2c_rt_avg[:3, 3] = k4a_1_d2c_t_avg
    k4a_10_d2c_rt_avg = np.linalg.inv(k4a_extrinsic_ls[1]) @ k4a_1_d2c_rt_avg

    k4a_2_d2c_p = [x for x in d2c_p_ls if 'k4a_000623301312' in x]
    k4a_2_d2c_rt = np.stack([np.loadtxt(x) for x in k4a_2_d2c_p], axis=0)
    k4a_2_d2c_r = k4a_2_d2c_rt[:, :3, :3]
    k4a_2_d2c_rq = R.from_matrix(k4a_2_d2c_r).as_quat()
    k4a_2_d2c_rq_avg = average_quaternion_numpy(k4a_2_d2c_rq)
    k4a_2_d2c_r_avg = R.from_quat(k4a_2_d2c_rq_avg).as_matrix()
    k4a_2_d2c_t_avg = np.mean(k4a_2_d2c_rt[:, :3, 3], axis=0)
    k4a_2_d2c_rt_avg = np.eye(4)
    k4a_2_d2c_rt_avg[:3, :3] = k4a_2_d2c_r_avg
    k4a_2_d2c_rt_avg[:3, 3] = k4a_2_d2c_t_avg
    k4a_20_d2c_rt_avg = np.linalg.inv(k4a_extrinsic_ls[2]) @ k4a_2_d2c_rt_avg

    k4a_3_d2c_p = [x for x in d2c_p_ls if 'k4a_000756301312' in x]
    k4a_3_d2c_rt = np.stack([np.loadtxt(x) for x in k4a_3_d2c_p], axis=0)
    k4a_3_d2c_r = k4a_3_d2c_rt[:, :3, :3]
    k4a_3_d2c_rq = R.from_matrix(k4a_3_d2c_r).as_quat()
    k4a_3_d2c_rq_avg = average_quaternion_numpy(k4a_3_d2c_rq)
    k4a_3_d2c_r_avg = R.from_quat(k4a_3_d2c_rq_avg).as_matrix()
    k4a_3_d2c_t_avg = np.mean(k4a_3_d2c_rt[:, :3, 3], axis=0)
    k4a_3_d2c_rt_avg = np.eye(4)
    k4a_3_d2c_rt_avg[:3, :3] = k4a_3_d2c_r_avg
    k4a_3_d2c_rt_avg[:3, 3] = k4a_3_d2c_t_avg
    k4a_30_d2c_rt_avg = np.linalg.inv(k4a_extrinsic_ls[3]) @ k4a_3_d2c_rt_avg

    k4a_4_d2c_p = [x for x in d2c_p_ls if 'k4a_000757214012' in x]
    k4a_4_d2c_rt = np.stack([np.loadtxt(x) for x in k4a_4_d2c_p], axis=0)
    k4a_4_d2c_r = k4a_4_d2c_rt[:, :3, :3]
    k4a_4_d2c_rq = R.from_matrix(k4a_4_d2c_r).as_quat()
    k4a_4_d2c_rq_avg = average_quaternion_numpy(k4a_4_d2c_rq)
    k4a_4_d2c_r_avg = R.from_quat(k4a_4_d2c_rq_avg).as_matrix()
    k4a_4_d2c_t_avg = np.mean(k4a_4_d2c_rt[:, :3, 3], axis=0)
    k4a_4_d2c_rt_avg = np.eye(4)
    k4a_4_d2c_rt_avg[:3, :3] = k4a_4_d2c_r_avg
    k4a_4_d2c_rt_avg[:3, 3] = k4a_4_d2c_t_avg
    k4a_40_d2c_rt_avg = np.linalg.inv(k4a_extrinsic_ls[4]) @ k4a_4_d2c_rt_avg

    k4a_5_d2c_p = [x for x in d2c_p_ls if 'k4a_001512595012' in x]
    k4a_5_d2c_rt = np.stack([np.loadtxt(x) for x in k4a_5_d2c_p], axis=0)
    k4a_5_d2c_r = k4a_5_d2c_rt[:, :3, :3]
    k4a_5_d2c_rq = R.from_matrix(k4a_5_d2c_r).as_quat()
    k4a_5_d2c_rq_avg = average_quaternion_numpy(k4a_5_d2c_rq)
    k4a_5_d2c_r_avg = R.from_quat(k4a_5_d2c_rq_avg).as_matrix()
    k4a_5_d2c_t_avg = np.mean(k4a_5_d2c_rt[:, :3, 3], axis=0)
    k4a_5_d2c_rt_avg = np.eye(4)
    k4a_5_d2c_rt_avg[:3, :3] = k4a_5_d2c_r_avg
    k4a_5_d2c_rt_avg[:3, 3] = k4a_5_d2c_t_avg
    k4a_50_d2c_rt_avg = np.linalg.inv(k4a_extrinsic_ls[5]) @ k4a_5_d2c_rt_avg

    k4a_0_d2c_rt_ls = np.stack([
        k4a_0_d2c_rt_avg, k4a_10_d2c_rt_avg, k4a_20_d2c_rt_avg, k4a_30_d2c_rt_avg, k4a_40_d2c_rt_avg, k4a_50_d2c_rt_avg
    ],
                               axis=0)
    k4a_0_d2c_rq_ls = R.from_matrix(k4a_0_d2c_rt_ls[:, :3, :3]).as_quat()
    k4a_0_d2c_rq_avg = average_quaternion_numpy(k4a_0_d2c_rq_ls)
    k4a_0_d2c_r_avg = R.from_quat(k4a_0_d2c_rq_avg).as_matrix()
    k4a_0_d2c_t_avg = np.mean(k4a_0_d2c_rt_ls[:, :3, 3], axis=0)
    k4a_0_d2c_rt_avg = np.eye(4)
    k4a_0_d2c_rt_avg[:3, :3] = k4a_0_d2c_r_avg
    k4a_0_d2c_rt_avg[:3, 3] = k4a_0_d2c_t_avg

    for d2c_p in d2c_p_ls:
        if "k4a" in d2c_p:
            if "k4a_000050215012" in d2c_p:
                ki = 0
            elif "k4a_000619514412" in d2c_p:
                ki = 1
            elif "k4a_000623301312" in d2c_p:
                ki = 2
            elif "k4a_000756301312" in d2c_p:
                ki = 3
            elif "k4a_000757214012" in d2c_p:
                ki = 4
            elif "k4a_001512595012" in d2c_p:
                ki = 5

            extrinsic = k4a_extrinsic_ls[ki]

            # if "k4a_000619514412" in d2c_p:
            #     print(ki)
            #     print(d2c_p)
            #     print(extrinsic)

            #     d2c_rt_ = np.loadtxt(d2c_p)
            #     d2c_rt = np.eye(4)
            #     d2c_rt[:3] = d2c_rt_
            #     extrinsic = d2c_rt @ np.linalg.inv(k4a_0_d2c_rt_avg)
            #     print(extrinsic)
            #     exit()

        else:
            d2c_rt = np.loadtxt(d2c_p)
            # d2c_rt = np.eye(4)
            # d2c_rt[:3] = d2c_rt_
            extrinsic = d2c_rt @ np.linalg.inv(k4a_0_d2c_rt_avg)

        save_path = d2c_p.replace("desk2cam_rt", "cam_extrinsic")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.savetxt(save_path, extrinsic)
