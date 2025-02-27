import numpy as np
import cv2
import os
import glob
import pickle
import natsort
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt
import time


from lib.camera_info import AZURE_KINECT
from lib.camera_transf import CamTransfRt
from lib.avg_rot import average_quaternion_numpy
from lib.viz_img import draw_kpt2d


def plot_depth_diff(error, path):
    plt.hist(error, bins=100)
    plt.savefig(path, dpi=300)
    plt.close()


def get_depth_values(
    chessboard_R_quat_ls,
    chessboard_t_ls,
    chessboard_3d,
    rgb_intrinsic_ls,
    ir_intrinsic_ls,
    rgb2ir_extrinsic_ls,
    rgb_extrinsic_ls,
    depth_dir_ls,
    valid_mask,
):
    # aggregate chessboard pose
    chessboard_Rt_cam0_ls = []
    for i in range(len(chessboard_R_quat_ls)):
        chessboard_Rq_i0_ls = []
        chessboard_t_i0_ls = []
        for j in range(len(chessboard_R_quat_ls[i])):
            if chessboard_R_quat_ls[i][j][0] != 0:
                chessboard_Rmat = R.from_quat(chessboard_R_quat_ls[i][j]).as_matrix()
                chessboard_tvec = chessboard_t_ls[i][j]
                chessboard_Rt = np.concatenate([chessboard_Rmat, chessboard_tvec.reshape(-1, 1)], axis=1)
                chessboard_Rt = np.concatenate([chessboard_Rt, np.array([0, 0, 0, 1]).reshape(1, 4)], axis=0)
                chessboard_Rt_cam0 = rgb_extrinsic_ls[j] @ chessboard_Rt
                chessboard_Rq_cam0 = R.from_matrix(chessboard_Rt_cam0[:3, :3]).as_quat()
                chessboard_t_cam0 = chessboard_Rt_cam0[:3, 3]
                chessboard_Rq_i0_ls.append(chessboard_Rq_cam0)
                chessboard_t_i0_ls.append(chessboard_t_cam0)

        if len(chessboard_Rq_i0_ls) > 0:
            chessboard_Rq_i0_ls = np.stack(chessboard_Rq_i0_ls, axis=0)
            chessboard_t_i0_ls = np.stack(chessboard_t_i0_ls, axis=0)
            chessboard_Rq_cam0 = average_quaternion_numpy(chessboard_Rq_i0_ls)
            chessboard_R_cam0 = R.from_quat(chessboard_Rq_cam0).as_matrix()
            chessboard_t_cam0 = np.mean(chessboard_t_i0_ls, axis=0)
            chessboard_Rt_cam0 = np.concatenate([chessboard_R_cam0, chessboard_t_cam0.reshape(-1, 1)], axis=1)
            chessboard_Rt_cam0 = np.concatenate([chessboard_Rt_cam0, np.array([0, 0, 0, 1]).reshape(1, 4)], axis=0)
            chessboard_Rt_cam0_ls.append(chessboard_Rt_cam0)
        else:
            chessboard_Rt_cam0_ls.append(None)
            
    # 
    img_cam_ls = []
    for img_dir in depth_dir_ls:
        img_ls = natsort.natsorted(glob.glob(os.path.join(img_dir, '*.png')))
        img_cam_ls.append(img_ls)

    actual_depth_ls = [[] for _ in range(len(chessboard_R_quat_ls[0]))]
    record_depth_ls = [[] for _ in range(len(chessboard_R_quat_ls[0]))]
    kpt2d_ls = [[] for _ in range(len(chessboard_R_quat_ls[0]))]

    ii = 0
    for i in range(len(valid_mask)):
        if not valid_mask[i]:
            continue

        chessboard_Rt_cam0 = chessboard_Rt_cam0_ls[ii]

        for j in range(len(img_cam_ls)):
            if chessboard_R_quat_ls[ii][j][0] == 0:
                continue
            
            rgb_extrinsic_0i = np.linalg.inv(rgb_extrinsic_ls[j])
            chessboard_Rt_cami = rgb_extrinsic_0i @ chessboard_Rt_cam0
            chessboard_Rt_cami_ir = rgb2ir_extrinsic_ls[j] @ chessboard_Rt_cami

            chessboard_kpt3d = chessboard_3d @ chessboard_Rt_cami_ir[:3, :3].T + chessboard_Rt_cami_ir[:3, 3]
            chessboard_kpt2d = chessboard_kpt3d @ ir_intrinsic_ls[j].T
            chessboard_kpt2d = chessboard_kpt2d[:, :2] / chessboard_kpt2d[:, 2:3]
            chessboard_kpt2d = chessboard_kpt2d.astype(np.uint16)

            depth_path = img_cam_ls[j][i]
            depth_img = cv2.imread(depth_path, -1)
            h, w = depth_img.shape
            in_img_mask = (chessboard_kpt2d[:, 0] < w) & (chessboard_kpt2d[:, 0] >= 0) & (chessboard_kpt2d[:, 1] < h) & (chessboard_kpt2d[:, 1] >= 0)
            chessboard_kpt2d = chessboard_kpt2d[in_img_mask]
            kpt2d_ls[j].append(chessboard_kpt2d)
            
            record_depth = depth_img[chessboard_kpt2d[:, 1], chessboard_kpt2d[:, 0]]
            record_depth_ls[j].append(record_depth)
            
            actual_depth = chessboard_kpt3d[in_img_mask, 2]
            actual_depth_ls[j].append(actual_depth)
        ii += 1

    
    for j in range(len(kpt2d_ls)):
        kpt2d_ls[j] = np.concatenate(kpt2d_ls[j], axis=0)
        record_depth_ls[j] = np.concatenate(record_depth_ls[j], axis=0)
        actual_depth_ls[j] = np.concatenate(actual_depth_ls[j], axis=0)

    return kpt2d_ls, record_depth_ls, actual_depth_ls
    
            

def calib_depth(
    kpt2d_ls,
    record_depth_ls,
    actual_depth_ls,
):
    model = 'az^2 + bz + cu^2 + du + ev^2 + fv + g'
    save_dt = {
        'model': model,
    }
    for i in range(len(kpt2d_ls)):
        kpt2d = kpt2d_ls[i]
        record_depth = record_depth_ls[i]
        actual_depth = actual_depth_ls[i]

        depth_diff = actual_depth - record_depth
        mask = np.abs(depth_diff) < 30

        kpt2d = kpt2d[mask]
        depth_diff = depth_diff[mask]
        record_depth = record_depth[mask]
        actual_depth = actual_depth[mask]

        error_before = np.abs(depth_diff).mean()
        plot_depth_diff(depth_diff, 'tmp1.jpg')

        z2 = record_depth ** 2
        z1 = record_depth
        u = kpt2d[:, 0]
        u2 = u ** 2
        v = kpt2d[:, 1]
        v2 = v ** 2
        c = np.ones(len(z2))

        A = np.stack([z2, z1, u2, v2, u, v, c], axis=1)
        b = depth_diff[:, None]

        x = np.linalg.inv(A.T @ A) @ A.T @ b
        print(x)

        d = record_depth
        u = kpt2d[:, 0]
        v = kpt2d[:, 1]
        e = x[0]*d**2 + x[1]*d + x[2] * u**2 + x[3] * v**2 + x[4] * u + x[5] * v + x[6]
        new_d = d + e

        print("min offset: ",  e.min(), "max offset: ", e.max())
        print(record_depth[::3000], actual_depth[::3000].astype(np.int32), new_d[::3000].astype(np.int32))

        depth_diff = actual_depth - new_d
        plot_depth_diff(depth_diff, 'tmp2.jpg')
        error_after = np.abs(depth_diff).mean()

        print("camera: ", i)
        print("before: ", error_before)
        print("after: ", error_after)

        save_dt[f"camera_{i}"] = x

    for k, v in save_dt.items():
        print(k)
        print(v)
        print()

    with open(save_path, 'wb') as f:
        pickle.dump(save_dt, f)


if __name__ == "__main__":
    chessboard_pose_path = r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/rgb_optim.pkl"
    rgb_extrinsic_path = r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/rgb_optim.pkl"
    init_extrinsic_path = r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/rgb_initial.pkl"
    
    depth_dir_ls = [
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000050215012/2025-02-18_11-52-40.depth_origin_split_0",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000619514412/2025-02-18_11-52-40.depth_origin_split_0",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000623301312/2025-02-18_10-47-00.depth_origin_split_0",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000756301312/2025-02-18_10-47-00.depth_origin_split_0",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000757214012/2025-02-18_11-56-12.depth_origin_split_0",  
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/001512595012/2025-02-18_11-56-12.depth_origin_split_0",
    ]
    cache_path = r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/cache_calib_depth.pkl"
    save_path = r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/calib_depth.pkl"

    chessboard_3d = np.array([
        [ 200.,  200.,    0.],
        [ 400.,  200.,    0.],
        [ 600.,  200.,    0.],
        [ 800.,  200.,    0.],
        [ 200.,  400.,    0.],
        [ 400.,  400.,    0.],
        [ 600.,  400.,    0.],
        [ 800.,  400.,    0.],
        [ 200.,  600.,    0.],
        [ 400.,  600.,    0.],
        [ 600.,  600.,    0.],
        [ 800.,  600.,    0.],
        [ 200.,  800.,    0.],
        [ 400.,  800.,    0.],
        [ 600.,  800.,    0.],
        [ 800.,  800.,    0.],
        [ 200., 1000.,    0.],
        [ 400., 1000.,    0.],
        [ 600., 1000.,    0.],
        [ 800., 1000.,    0.],
        [ 200., 1200.,    0.],
        [ 400., 1200.,    0.],
        [ 600., 1200.,    0.],
        [ 800., 1200.,    0.],
    ]) * 38.2857 / 200

    if not os.path.exists(cache_path):

        # 1. load chessboard pose
        with open(chessboard_pose_path, 'rb') as f:
            data = pickle.load(f)
        chessboard_R_quat_ls = data['w2c_R_quat']
        chessboard_t_ls = data['w2c_t']

        # 2. load ir camera intrinsic, extrinsic
        #    load rgb camera intrinsic, extrinsic
        camera_serial_ls = list(AZURE_KINECT.keys())
        ir_intrinsic_ls = []
        rgb_intrinsic_ls = []
        rgb2ir_extrinsic_ls = []
        for camera_serial in camera_serial_ls:
            ir_intrinsic = AZURE_KINECT[camera_serial]['DEPTH_NFOV_UNBINNED']['INTRINSIC']
            ir_intrinsic_ls.append(ir_intrinsic)

            rgb_intrinsic = AZURE_KINECT[camera_serial]['1080P']['INTRINSIC']
            rgb_intrinsic_ls.append(rgb_intrinsic)

            ir2rgb_extrinsic = AZURE_KINECT[camera_serial]['D2C_EXTRINSIC']
            rgb2ir_extrinsic = np.linalg.inv(ir2rgb_extrinsic)
            rgb2ir_extrinsic_ls.append(rgb2ir_extrinsic)

        # 3. load rgb extrinsic
        with open(rgb_extrinsic_path, 'rb') as f:
            data = pickle.load(f)
        rgb_R_quat_ls = data['cam_R_quat']
        rgb_t_ls = data['cam_t']
        rgbTransfRt = CamTransfRt(rgb_R_quat_ls, rgb_t_ls)
        
        rgb_extrinsic_ls = [np.eye(4)]
        for i in range(len(rgb_R_quat_ls)):
            rgb_extrinsic_ls.append(rgbTransfRt.get_n2m_Rt(i+1, 0))

        with open(init_extrinsic_path, 'rb') as f:
            data = pickle.load(f)
        valid_mask = data[4]

        kpt2d_ls, record_depth_ls, actual_depth_ls = get_depth_values(
            chessboard_R_quat_ls,
            chessboard_t_ls,
            chessboard_3d,
            rgb_intrinsic_ls,
            ir_intrinsic_ls,
            rgb2ir_extrinsic_ls,
            rgb_extrinsic_ls,
            depth_dir_ls,
            valid_mask,
        )

        save_data = {
            'kpt2d_ls': kpt2d_ls,
            'record_depth_ls': record_depth_ls,
            'actual_depth_ls': actual_depth_ls,
        }
        with open(cache_path, 'wb') as f:
            pickle.dump(save_data, f)

    else:
        with open(cache_path, 'rb') as f:
            data = pickle.load(f)
        kpt2d_ls = data['kpt2d_ls']
        record_depth_ls = data['record_depth_ls']
        actual_depth_ls = data['actual_depth_ls']
    

    calib_depth(
        kpt2d_ls,
        record_depth_ls,
        actual_depth_ls,
    )