import numpy as np
import os
import glob
import cv2
import open3d as o3d
from natsort import natsorted
import torch
import matplotlib.pyplot as plt
import roma
import fpsample
import time
import torch.nn.functional as F
import torch.multiprocessing as mp

from lib.pcl import nearest_neighbor_pth
from lib.camera_info import AZURE_KINECT
from lib.camera_transf import CamTransfRt
from lib.avg_rot import average_quaternion_torch
from lib.viz_img import draw_kpt2d, cat_img_ls


def optim_one_frame(
    obj_pcd_ori,
    cam_K_ls,
    cam_E_ls,
    rgb_p_ls,
    pose_p_ls,
    masks_p_ls,
    device,
    iter_num=150,
    save_p=None,
    do_viz=True,
):
    torch.cuda.init()


    obj_pcd_ori = torch.from_numpy(obj_pcd_ori) * 1000.0
    obj_pcd_ori = obj_pcd_ori.to(device)
    cam_K_ls = torch.from_numpy(cam_K_ls).to(device)
    cam_E_ls = torch.from_numpy(cam_E_ls).to(device)
    
    masks_ls = []
    for masks_p in masks_p_ls:
        masks = cv2.imread(masks_p, -1)
        masks = torch.from_numpy(masks)
        masks_ls.append(masks)
    masks_ls = torch.stack(masks_ls, dim=0)

    UU, VV = torch.meshgrid(torch.arange(masks_ls.shape[2]), torch.arange(masks_ls.shape[1]), indexing='xy')
    UU = UU.to(device)
    VV = VV.to(device)
    
    masks_uv_ls = []
    is_valid_ls = []
    for i in range(masks_ls.shape[0]):
        masks_u = UU[masks_ls[i] > 0]
        masks_v = VV[masks_ls[i] > 0]
        masks_uv = torch.stack([masks_u, masks_v], dim=1)
        uv = masks_uv.clone().detach().cpu().numpy()

        if len(uv) > 2048:
            kdline_fps_samples_idx = fpsample.bucket_fps_kdline_sampling(uv, 2048, h=3)
            masks_uv = masks_uv[kdline_fps_samples_idx]
            is_valid_ls.append(True)
        elif len(uv) > 1024:
            a = 2048 // len(uv)
            b = 2048 % len(uv)
            index = [np.arange(uv.shape[0])] * a
            extra_index = np.random.choice(np.arange(uv.shape[0]), b, replace=False)
            index = np.concatenate([*index, extra_index], axis=0)
            masks_uv = masks_uv[index]
            is_valid_ls.append(True)
        else:
            is_valid_ls.append(False)
            masks_uv = torch.zeros((2048, 2), device=masks_uv.device)

        masks_uv_ls.append(masks_uv)
    masks_uv_ls = torch.stack(masks_uv_ls, dim=0).to(device)
    is_valid_ls = torch.tensor(is_valid_ls).to(torch.bool).to(device)


    rgb_ls = []
    for rgb_p in rgb_p_ls:
        rgb = cv2.imread(rgb_p)
        rgb_ls.append(rgb)


    poses_ls = []
    for pose_p in pose_p_ls:
        pose = np.loadtxt(pose_p.replace('.jpg', '.txt'))
        poses_ls.append(pose)
    poses_ls = torch.from_numpy(np.array(poses_ls)).to(device)
    poses_ls[:, :3, 3] = poses_ls[:, :3, 3] * 1000.0


    pose_cam0 = torch.einsum('bij,bjk->bik', torch.linalg.inv(cam_E_ls), poses_ls)

    # use top 3 views to optimize
    topk = 4
    pose_cam0_rvec = roma.rotmat_to_rotvec(pose_cam0[:, :3, :3])
    diff = pose_cam0_rvec[:, None] - pose_cam0_rvec[None, :, :]
    diff = torch.norm(diff, dim=-1)
    match_topk_idx = torch.argsort(diff, dim=-1)[:, :topk]
    index_tensor = torch.arange(match_topk_idx.shape[0])[:, None].repeat(1, match_topk_idx.shape[1])
    pose_cam0_rvec_match_error = diff[index_tensor, match_topk_idx].mean(dim=-1)
    topk_idx = torch.argsort(pose_cam0_rvec_match_error, dim=-1)[:topk]
    #

    pose_cam0_rq = roma.rotmat_to_unitquat(pose_cam0[:, :3, :3])
    pose_cam0_rq_avg = average_quaternion_torch(pose_cam0_rq[topk_idx])
    pose_cam0_t = pose_cam0[:, :3, 3]
    pose_cam0_t_avg = torch.mean(pose_cam0_t[topk_idx], dim=0)

    op_pose_rq = pose_cam0_rq_avg
    op_pose_t = pose_cam0_t_avg
    op_pose_rq = op_pose_rq.requires_grad_(True)
    op_pose_t = op_pose_t.requires_grad_(True)

    optimizer = torch.optim.AdamW(
        [
            {"params": op_pose_rq, "lr": 0.001},
            {"params": op_pose_t, "lr": 0.1},
        ],
        lr=0.001,
        weight_decay=0.0001,
        betas=(0.9, 0.999),
    )
    # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=iter_num//2, gamma=0.3)

    for i in range(iter_num):
        pose_rm = roma.unitquat_to_rotmat(op_pose_rq)
        pose_rt = torch.cat([pose_rm, op_pose_t[:, None]], dim=1)
        pose_rt = torch.cat([pose_rt, torch.zeros_like(pose_rt[[0]])], dim=0)
        pose_rt[..., 3, 3] = 1.0

        pose_rt_camj = torch.einsum('bij,jk->bik', cam_E_ls, pose_rt)
        obj_pcd_camj = torch.cat([obj_pcd_ori, torch.ones_like(obj_pcd_ori[:, :1])], dim=1)
        obj_pcd_camj = torch.einsum('bij,kj->bki', pose_rt_camj, obj_pcd_camj)
        obj_pcd_camj = obj_pcd_camj[..., :3]

        obj_pcd_camj_proj = torch.einsum('bij,bkj->bki', cam_K_ls, obj_pcd_camj)
        obj_pcd_camj_proj = obj_pcd_camj_proj[..., :2] / obj_pcd_camj_proj[..., 2:3]

        # p2m_nn_idx = nearest_neighbor_pth(obj_pcd_camj_proj, masks_uv_ls)
        # idx_tensor = torch.arange(p2m_nn_idx.shape[0])[:, None].repeat(1, p2m_nn_idx.shape[1])
        # p2m_nn_masks_uv = masks_uv_ls[idx_tensor, p2m_nn_idx]
        # p2m_diff = obj_pcd_camj_proj - p2m_nn_masks_uv
        # p2m_error = torch.norm(p2m_diff, dim=-1)
        # p2m_error_mean = torch.mean(p2m_error)

        m2p_nn_idx = nearest_neighbor_pth(masks_uv_ls, obj_pcd_camj_proj)
        idx_tensor = torch.arange(m2p_nn_idx.shape[0])[:, None].repeat(1, m2p_nn_idx.shape[1])
        m2p_nn_obj_pcd = obj_pcd_camj_proj[idx_tensor, m2p_nn_idx]
        m2p_diff = masks_uv_ls - m2p_nn_obj_pcd
        m2p_error = torch.norm(m2p_diff, dim=-1)

        m2p_error_mean = torch.mean(m2p_error[is_valid_ls])

        loss = torch.mean(m2p_error**2)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        # scheduler.step()
        
        if i == iter_num-1:
            img_name = os.path.basename(save_p).split('.')[0]
            info = f"{img_name}, iter: {i}, loss: {loss.item()}, m2p_error_mean: {m2p_error_mean.item()}"
            print(info)

            if do_viz:
                viz_img_ls = []
                for i in range(len(rgb_ls)):
                    rgb = rgb_ls[i]
                    obj_pcd_cami_proj = obj_pcd_camj_proj[i].clone().detach().cpu().numpy()
                    obj_pcd_cami_proj = obj_pcd_cami_proj.astype(np.int32)
                    _rgb = draw_kpt2d(rgb, obj_pcd_cami_proj, color=[0, 255, 0], size=3)
                    masks_uv = masks_uv_ls[i].clone().detach().cpu().numpy()
                    # _rgb = draw_kpt2d(_rgb, masks_uv, color=[255, 0, 0], size=1)
                    viz_img_ls.append(_rgb)
                viz_img = cat_img_ls(viz_img_ls, len(rgb_ls)//2, 2 )

                viz_save_p = os.path.dirname(save_p)+'.viz'
                os.makedirs(viz_save_p, exist_ok=True)
                viz_save_p = os.path.join(viz_save_p, os.path.basename(save_p))
                viz_save_p = viz_save_p.replace('.txt', '.jpg')
                cv2.imwrite(viz_save_p, viz_img)

    pose_rt = pose_rt.clone().detach().cpu().numpy()
    np.savetxt(save_p, pose_rt)


# def optim_obj_pose(
#     obj_pcd_ori,
#     cam_K_ls,
#     cam_E_ls,
#     pose_dir_ls,
#     rgb_dir_ls,
#     masks_dir_ls,
#     device,
#     iter_num,
#     op_obj_dir,
# ):
#     img_n_ls = natsorted(os.listdir(rgb_dir_ls[0]))
#     for fi in range(len(img_n_ls)):
#         img_n = img_n_ls[fi]
#         rgb_p_ls = []
#         masks_p_ls = []
#         pose_p_ls = []
#         save_p_ls = []
#         for i in range(len(cam_E_ls)):
#             rgb_p = os.path.join(rgb_dir_ls[i], img_n)
#             masks_p = os.path.join(masks_dir_ls[i], img_n)
#             pose_p = os.path.join(pose_dir_ls[i], img_n)
#             rgb_p_ls.append(rgb_p)
#             masks_p_ls.append(masks_p)
#             pose_p_ls.append(pose_p)

#         save_p = os.path.join(op_obj_dir, img_n.replace('.png', '.txt'))

#         optim_one_frame(
#             obj_pcd_ori,
#             cam_K_ls,
#             cam_E_ls,
#             rgb_p_ls,
#             pose_p_ls,
#             masks_p_ls,
#             device,
#             iter_num,
#             save_p,
#         )

def optim_obj_pose_mp(
    obj_pcd_ori,
    cam_K_ls,
    cam_E_ls,
    pose_dir_ls,
    rgb_dir_ls,
    masks_dir_ls,
    device,
    iter_num,
    op_obj_dir,
):
    # Get list of images to process
    img_n_ls = natsorted(os.listdir(rgb_dir_ls[0]))
    
    # Prepare arguments for multiprocessing
    process_args = []
    for n, img_n in enumerate(img_n_ls):
        rgb_p_ls = []
        masks_p_ls = []
        pose_p_ls = []
        
        for i in range(len(cam_E_ls)):
            rgb_p = os.path.join(rgb_dir_ls[i], img_n)
            masks_p = os.path.join(masks_dir_ls[i], img_n).replace('.jpg', '.png')
            pose_p = os.path.join(pose_dir_ls[i], img_n).replace('.jpg', '.txt')
            rgb_p_ls.append(rgb_p)
            masks_p_ls.append(masks_p)
            pose_p_ls.append(pose_p)

        save_p = os.path.join(op_obj_dir, img_n.replace('.jpg', '.txt'))

        device_id = n % torch.cuda.device_count()
        device = torch.device(f"cuda:{device_id}")
        device = f"cuda:{device_id}"
        
        # Create argument tuple for each process
        args = (
            obj_pcd_ori,
            cam_K_ls,
            cam_E_ls,
            rgb_p_ls,
            pose_p_ls,
            masks_p_ls,
            device,
            iter_num,
            save_p,
            True  # do_viz set to False for parallel processing
        )
        process_args.append(args)

    print('args len: ', len(process_args))

    # Create process pool and run optimization in parallel
    num_processes = 4
    with mp.Pool(processes=num_processes) as pool:
        pool.starmap(optim_one_frame, process_args)

    # for args in process_args:
    #     optim_one_frame(*args)



if __name__ == "__main__":
    mp.set_start_method('spawn')

    ext = '.rgb.sync.undistort.split_1_drill'
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-3_all_devices"
    obj_name = "drill"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    iter_num = 150

    ext_sep = ext.split('.')
    op_obj_dir = f"{main_dir}/0-0_tmp/object/{ext_sep[-1]}.pose.optim"
    os.makedirs(op_obj_dir, exist_ok=True)

    masks_ext = ext+'.obj_mask'
    depth_ext = ext.replace('rgb', 'depth_aligned')
    pose_ext = ext+'.obj_pose'

    rgb_dir_ls = natsorted(glob.glob(os.path.join(main_dir, f"k4a_*/*{ext}")))
    masks_dir_ls = natsorted(glob.glob(os.path.join(main_dir, f"k4a_*/*{masks_ext}")))
    depth_dir_ls = natsorted(glob.glob(os.path.join(main_dir, f"k4a_*/*{depth_ext}")))
    pose_dir_ls = natsorted(glob.glob(os.path.join(main_dir, f"k4a_*/*{pose_ext}")))

    mesh_path = f"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/0-2_object_mesh/{obj_name}"

    cam_K_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/0-0_camera_intrinsic"
    cam_K_ls = []
    for dir_p in rgb_dir_ls:
        cam_name = dir_p.split("/")[-2]
        serial_id = cam_name.split("_")[1]
        cam_K_ls.append(AZURE_KINECT[serial_id]["1080P"]["INTRINSIC"])
    cam_K_ls = np.array(cam_K_ls)
    
    rotquat = np.array([
        [-0.0413, -0.4191, -0.3101,  0.8522],
        [ 0.0193, -0.3091, -0.1686,  0.9360],
        [-0.0317, -0.2735, -0.1822,  0.9443],
        [ 0.0497, -0.2800, -0.2184,  0.9331],
        [ 0.0069, -0.3920, -0.2890,  0.8735]
    ])
    trans = np.array([
        [ 348.0091, -112.8366,  209.8444],
        [ 420.4649,  -52.6784,  113.7519],
        [ 409.5848,  -81.0805,  149.9245],
        [ 361.6638,  -65.3563,   67.9880],
        [ 388.9386, -187.1501,  169.3219]
    ])
    cam_Rt = CamTransfRt(rotquat, trans)

    cam_E_ls = [np.eye(4)]
    for i in range(rotquat.shape[0]):
        cam_E_ls.append(cam_Rt.get_n2m_Rt(0, i+1))
    cam_E_ls = np.array(cam_E_ls)

    obj_pcd_ori = np.load(os.path.join(mesh_path, f"fps_2048.npy"))


    optim_obj_pose_mp(
        obj_pcd_ori,
        cam_K_ls,
        cam_E_ls,
        pose_dir_ls,
        rgb_dir_ls,
        masks_dir_ls,
        device,
        iter_num,
        op_obj_dir,
    )