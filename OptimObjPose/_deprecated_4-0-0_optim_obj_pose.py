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
from lib.camera_transf import CamTransfRt
from lib.camera_info import AZURE_KINECT
from lib.viz_img import draw_kpt2d
from lib.pcl import nearest_neighbor_pth


def fps_mask(mask, num_points=2048):
    UU, VV = np.meshgrid(np.arange(mask.shape[1]), np.arange(mask.shape[0]), indexing='xy')
    uv = np.stack([UU[mask > 0], VV[mask > 0]], axis=1)
    if len(uv) > num_points * 2:
        kdline_fps_samples_idx = fpsample.bucket_fps_kdline_sampling(uv, num_points, h=3)
        mask_fps = uv[kdline_fps_samples_idx]
        is_valid = True
    # elif len(uv) > num_points//2:
    #     a = num_points // len(uv)
    #     b = num_points % len(uv)
    #     index = [np.arange(uv.shape[0])] * a
    #     extra_index = np.random.choice(np.arange(uv.shape[0]), b, replace=False)
    #     index = np.concatenate([*index, extra_index], axis=0)
    #     mask_fps = uv[index]
    #     is_valid = True
    else:
        mask_fps = np.zeros((num_points, 2), dtype=np.int32)
        is_valid = False

    return mask_fps, is_valid


def op_single_frame(init_rt, obj_pcd, mask_uv, is_valid, cam_K, cam_E, iter_num=300, is_first=True, info=None):
    init_obj_rq = roma.rotmat_to_unitquat(init_rt[:3, :3])
    init_obj_t = init_rt[:3, 3]

    op_rq = init_obj_rq.clone().detach().requires_grad_(True)
    op_t = init_obj_t.clone().detach().requires_grad_(True)

    optimizer = torch.optim.Adam(
        [
            {
                "params": op_rq,
                "lr": 0.001
            },
            {
                "params": op_t,
                "lr": 1
            }
        ],
        lr=0.01
    )

    loss_ls = np.array([])
    is_break = False
    for i in range(iter_num):
        if is_first:
            if i == 0:
                optimizer.param_groups[0]["lr"] = 0
                optimizer.param_groups[1]["lr"] = 3
            elif i == iter_num // 4:
                optimizer.param_groups[0]["lr"] = 0.003
                optimizer.param_groups[1]["lr"] = 1
            elif i == iter_num // 2:
                optimizer.param_groups[0]["lr"] = 0.001
                optimizer.param_groups[1]["lr"] = 0.3
        else:
            if i == 0:
                optimizer.param_groups[0]["lr"] = 0.003
                optimizer.param_groups[1]["lr"] = 1
            elif i == 100:
                optimizer.param_groups[0]["lr"] = 0.001
                optimizer.param_groups[1]["lr"] = 0.3

        op_rq_ = op_rq / torch.norm(op_rq, dim=-1, keepdim=True)
        rm = roma.unitquat_to_rotmat(op_rq_)
        rt = torch.cat([rm, op_t[:, None]], dim=1)
        obj_pcd_transf = obj_pcd @ rt[:3, :3].T + rt[:3, 3]
        obj_pcd_cam_n = torch.einsum('nij,mj->nmi', cam_E[:, :3, :3], obj_pcd_transf)
        obj_pcd_cam_n = obj_pcd_cam_n + cam_E[:, :3, 3][:, None, :]

        obj_pcd_cam_n_proj = torch.einsum('nij,nmj->nmi', cam_K, obj_pcd_cam_n)
        obj_pcd_cam_n_proj = obj_pcd_cam_n_proj[:, :, :2] / obj_pcd_cam_n_proj[:, :, 2:]

        mask2proj_idx = nearest_neighbor_pth(mask_uv, obj_pcd_cam_n_proj)
        idx_tensor = torch.arange(mask2proj_idx.shape[0])[:, None].repeat(1, mask2proj_idx.shape[1])
        mask2proj_obj_pcd = obj_pcd_cam_n_proj[idx_tensor, mask2proj_idx]
        mask2proj_diff = mask_uv - mask2proj_obj_pcd
        mask2proj_error = torch.norm(mask2proj_diff, dim=-1)
        mask2proj_error = mask2proj_error[is_valid]

        topK_mask2proj_error = torch.topk(mask2proj_error, k=obj_pcd.shape[0] // 10, dim=-1, largest=False).values
        topK_mask2proj_error_mean = torch.mean(topK_mask2proj_error, dim=-1).mean()

        # topK_mask2proj_error_mean_top4 = torch.topk(topK_mask2proj_error_mean, k=4, dim=0, largest=False).values
        # topK_mask2proj_error_mean_top4_mean = topK_mask2proj_error_mean_top4.mean()

        # mask2proj_error_mean = torch.mean(topK_mask2proj_error_mean[is_valid])
        mask2proj_error_mean = mask2proj_error.mean(dim=-1).mean()
        # mask2proj_error_mean_top4 = torch.topk(mask2proj_error_mean, k=4, dim=0).values
        # mask2proj_error_mean_top4_mean = torch.mean(mask2proj_error_mean_top4, dim=0)

        loss = mask2proj_error_mean ** 2 + topK_mask2proj_error_mean ** 2 * 3

        loss_ls = np.append(loss_ls, loss.item())

        if len(loss_ls) > 40:
            if np.abs(loss_ls[-5:].mean() - loss_ls[-35:-30].mean()) < 0.001:
                is_break = True

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if i % 100 == 0 or i == iter_num - 1 or is_break:
            info_i = info + '\n'
            info_2 = '\t'+ f"{split_name} iter {i}, loss: {loss.item()}, mask2proj_error_mean: {mask2proj_error_mean.item():.2f}"
            info_i = info_i + info_2
            print(info_i)

        if is_break:
            break


    rt_op = rt.clone().detach().requires_grad_(False)
    return rt_op, mask2proj_error_mean.item()


def run(rgb_dirs, mask_dirs, object_mesh_path, cam_K_ls, cam_E_ls, init_rt, device):
    object_mesh = np.load(object_mesh_path) * 1000
    z_min = object_mesh[:, 2].min()
    
    offset_rt = np.eye(4)
    offset_rt[:3, 3] = -z_min
    _rt = np.array([
        [0, 1, 0, 0],
        [-1, 0, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ])
    init_rt = init_rt @ offset_rt @ np.linalg.inv(_rt)
    init_obj_pcd = object_mesh @ init_rt[:3, :3].T + init_rt[:3, 3]
    init_rt = torch.from_numpy(init_rt).to(device)
    obj_pcd = torch.from_numpy(object_mesh).to(device)
    init_obj_pcd = torch.from_numpy(init_obj_pcd).to(device)

    cam_K_ls = torch.from_numpy(cam_K_ls).to(device)
    cam_E_ls = torch.from_numpy(cam_E_ls).to(device)

    mask_names = natsort.natsorted(glob.glob(os.path.join(mask_dirs[0], '*.png')))

    rt_op_ls = []
    mask_point_num_ls = []
    for i, mask_name in enumerate(mask_names):
        mask_name = os.path.basename(mask_name)
        mask_fps_ls = []
        rgb_ls = []
        is_valid_ls = []
        for j, mask_dir in enumerate(mask_dirs):
            mask_path = os.path.join(mask_dir, mask_name)
            mask = cv2.imread(mask_path, -1)
            
            if i == 0:
                mask_point_num_ls.append(mask.shape[0])

            mask_fps, is_valid = fps_mask(mask)
            rgb_path = os.path.join(rgb_dirs[j], mask_name.replace('.png', '.jpg'))
            rgb = cv2.imread(rgb_path)
            rgb_ls.append(rgb)

            if i > 0:
                if mask.sum() < mask_point_num_ls[j] // 3:
                    is_valid = False

            mask_fps_ls.append(mask_fps)
            is_valid_ls.append(is_valid)

        mask_fps_ls = np.array(mask_fps_ls)
        is_valid_ls = np.array(is_valid_ls)
        rgb_ls = np.array(rgb_ls)

        mask_fps_ls = torch.from_numpy(mask_fps_ls).to(device)
        is_valid_ls = torch.from_numpy(is_valid_ls).to(device)

        if i == 0:

            obj_pcd_init_cam_n = torch.einsum('nij,mj->nmi', cam_E_ls[:, :3, :3], init_obj_pcd)
            obj_pcd_init_cam_n = obj_pcd_init_cam_n + cam_E_ls[:, :3, 3][:, None, :]
            obj_pcd_init_cam_n_proj = torch.einsum('nij,nmj->nmi', cam_K_ls, obj_pcd_init_cam_n)
            obj_pcd_init_cam_n_proj = obj_pcd_init_cam_n_proj[:, :, :2] / obj_pcd_init_cam_n_proj[:, :, 2:]
            
            # region [viz init]
            # img = rgb_ls
            # for j in range(6):
            #     img[j] = draw_kpt2d(img[j], obj_pcd_init_cam_n_proj[j].clone().detach().cpu().numpy(), color=(0, 0, 255), size=1)
            #     img[j] = draw_kpt2d(img[j], mask_fps_ls[j].clone().detach().cpu().numpy(), color=(0, 255, 0), size=1)
            # big_img = np.concatenate(img, axis=1)
            # big_img = np.split(big_img, 2, axis=1)
            # big_img = np.concatenate(big_img, axis=0)
            # cv2.imwrite(f"tmp.jpg", big_img)
            # exit()
            # endregion [viz init]
            
            fist_rt_op, error = op_single_frame(init_rt, obj_pcd, mask_fps_ls, is_valid_ls, cam_K_ls, cam_E_ls, iter_num=600, is_first=True, info=f"Optimizing {split_name} first frame:")
            obj_pcd_op = obj_pcd @ fist_rt_op[:3, :3].T + fist_rt_op[:3, 3]
            obj_pcd_op_cam_n = torch.einsum('nij,mj->nmi', cam_E_ls[:, :3, :3], obj_pcd_op)
            obj_pcd_op_cam_n = obj_pcd_op_cam_n + cam_E_ls[:, :3, 3][:, None, :]
            obj_pcd_op_cam_n_proj = torch.einsum('nij,nmj->nmi', cam_K_ls, obj_pcd_op_cam_n)
            obj_pcd_op_cam_n_proj = obj_pcd_op_cam_n_proj[:, :, :2] / obj_pcd_op_cam_n_proj[:, :, 2:]
        
            rt_op_ls.append(fist_rt_op)
        else:
            init_rt = rt_op_ls[-1]
            rt_op, error = op_single_frame(init_rt, obj_pcd, mask_fps_ls, is_valid_ls, cam_K_ls, cam_E_ls, iter_num=400, is_first=False, info=f"Optimizing {split_name} {i} frames:")
            
            obj_pcd_op = obj_pcd @ rt_op[:3, :3].T + rt_op[:3, 3]
            obj_pcd_op_cam_n = torch.einsum('nij,mj->nmi', cam_E_ls[:, :3, :3], obj_pcd_op)
            obj_pcd_op_cam_n = obj_pcd_op_cam_n + cam_E_ls[:, :3, 3][:, None, :]
            obj_pcd_op_cam_n_proj = torch.einsum('nij,nmj->nmi', cam_K_ls, obj_pcd_op_cam_n)
            obj_pcd_op_cam_n_proj = obj_pcd_op_cam_n_proj[:, :, :2] / obj_pcd_op_cam_n_proj[:, :, 2:]

            rt_op_ls.append(rt_op)

        # region [viz op]
        if i % 10 == 0 or error > 4:
            img = rgb_ls
            for j in range(6):
                img[j] = draw_kpt2d(img[j], mask_fps_ls[j].clone().detach().cpu().numpy(), color=(0, 0, 255), size=1)
                img[j] = draw_kpt2d(img[j], obj_pcd_op_cam_n_proj[j].clone().detach().cpu().numpy(), color=(0, 255, 0), size=1)
            big_img = np.concatenate(img, axis=1)
            big_img = np.split(big_img, 2, axis=1)
            big_img = np.concatenate(big_img, axis=0)

            save_viz_p = os.path.join(tmp_dir, split_name, mask_name.replace('.png', '') + f'error_{error:.2f}.jpg')
            os.makedirs(os.path.dirname(save_viz_p), exist_ok=True)
            cv2.imwrite(save_viz_p, big_img)
        # exit()
        # endregion [viz op]
            
        for j in range(6):
            rgb_dir = rgb_dirs[j]
            save_name = mask_name.replace('.png', '.txt')
            rt_op = torch.cat([rt_op_ls[-1], torch.zeros(1, 4, device=rt_op_ls[-1].device)], dim=0)
            rt_op_cam_n = cam_E_ls[j] @ rt_op
            rt_op_cam_n = rt_op_cam_n.cpu().numpy()
            save_dir = os.path.join(rgb_dir + '.obj_pose_op')
            save_path = os.path.join(save_dir, save_name)
            os.makedirs(save_dir, exist_ok=True)
            np.savetxt(save_path, rt_op_cam_n)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mask_ext", type=str, default='.rgb.sync.undistort.split_62_tide.obj_mask')
    parser.add_argument("--main_dir", type=str, default='/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/4-0_Jun')
    parser.add_argument("--device", type=str, default='cuda:0')
    args = parser.parse_args()

    mask_ext = args.mask_ext
    main_dir = args.main_dir

    mask_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"k4a_*/*{mask_ext}")))
    rgb_dir_ls = [x.replace('.obj_mask', '') for x in mask_dir_ls]

    split_name = mask_ext.split('.')[-2]
    tmp_dir = os.path.join(main_dir, '0-0_tmp/object/op_pose_viz')
    os.makedirs(tmp_dir, exist_ok=True)

    obj_name_ = mask_ext.split('.')[-2]
    obj_name_ = obj_name_.split('_')
    if len(obj_name_) == 4:
        obj_name = obj_name_[-2] + '_' + obj_name_[-1]
    else:
        obj_name = obj_name_[-1]
    object_mesh_path = f"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/XElement_3D_Scanner/{obj_name}_align.obj_fps_2048.npy"

    rvecs = np.array([[ 0.63509928],
        [-2.49911141],
        [ 1.28337487]]).reshape(-1)
    # rvecs = np.zeros(3)
    tvecs1 = np.array([[-12.36608038],
        [ 48.60246362],
        [698.62608885]])

    tvecs2 = np.array([[ 91.34075475],
        [ 81.96782003],
        [647.14808036]])

    rmat = R.from_rotvec(rvecs).as_matrix()
    t = tvecs2
    rt = np.concatenate([rmat, t], axis=1)
    init_rt = np.concatenate([rt, np.array([[0, 0, 0, 1]])], axis=0)


    cam_K_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/0-0_camera_intrinsic"
    cam_K_ls = []
    for dir_p in mask_dir_ls:
        cam_name = dir_p.split("/")[-2]
        serial_id = cam_name.split("_")[1]
        cam_K_ls.append(AZURE_KINECT[serial_id]["1080P"]["INTRINSIC"])
    cam_K_ls = np.array(cam_K_ls)


    rotquat = np.array([
        [-0.1374, -0.4858, -0.2506,  0.8258],
        [ 0.1612, -0.2583, -0.1068,  0.9469],
        [-0.1577, -0.3911, -0.2162,  0.8801],
        [ 0.1015, -0.1771, -0.0907,  0.9753],
        [-0.0813, -0.4397, -0.2064,  0.8706]
    ])
    trans = np.array([
        [ 347.9003, -249.0916,  137.5535],
        [ 258.6821,   51.5804,  243.1439],
        [ 390.0245, -213.0262,  119.6181],
        [ 296.5571,   78.0992,  115.3964],
        [ 268.6212, -205.3658,   70.3195]
    ])
    cam_Rt = CamTransfRt(rotquat, trans)
    cam_E_ls = [np.eye(4)]
    for i in range(rotquat.shape[0]):
        cam_E_ls.append(cam_Rt.get_n2m_Rt(0, i+1))
    cam_E_ls = np.array(cam_E_ls)

    device = torch.device(args.device)
    run(rgb_dir_ls, mask_dir_ls, object_mesh_path, cam_K_ls, cam_E_ls, init_rt, device)