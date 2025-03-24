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
from manopth.manolayer import ManoLayer

from lib.camera_info import AZURE_KINECT, REALSENSE, SMART_PHONE, FISHEYE
from lib.avg_rot import average_quaternion_numpy, average_quaternion_torch, average_rt_top_ratio
from lib.rt_utils import cat_rt_torch
from lib.viz_img import draw_kpt2d
from lib.fisheye_utils import fisheye_project_points, canonical_to_fisheye_space_np
from lib.render import RGBRenderer


fisheye_dist_coeffs = FISHEYE['INSTA360X4']['DISTORTION'].reshape(1, -1)


mano_layer = ManoLayer(
    center_idx=0,
    ncomps=45,
    side='right',
    mano_root="./mano_data/",
    use_pca=False,
    root_rot_mode='axisang',
    joint_rot_mode='axisang',
)
fi = mano_layer.th_faces.clone().detach().cpu().numpy()


def viz_float_camera(
    hand_annotation_dir,
    other_rgb_dir_ls,
    other_cam_K_ls,
    fisheye_rgb_dir_ls,
    fisheye_cam_K_ls,
    other_extrinsic_dir_ls,
    device=torch.device('cpu'),
):
    mano_params_ls = natsort.natsorted(glob.glob(os.path.join(hand_annotation_dir, '*.pkl')))
    
    betas_ls = []
    pose_ls = []
    global_orient_ls = []
    transl_ls = []
    for mano_params_p in mano_params_ls:
        with open(mano_params_p, 'rb') as f:
            mano_params = pickle.load(f)
            betas_ls.append(mano_params['betas'])
            pose_ls.append(mano_params['pose'])
            global_orient_ls.append(mano_params['global_orient'])
            transl_ls.append(mano_params['transl'])
    betas = torch.from_numpy(np.array(betas_ls)).to(device)
    pose = torch.from_numpy(np.array(pose_ls)).to(device)
    global_orient = torch.from_numpy(np.array(global_orient_ls)).to(device)
    transl = torch.from_numpy(np.array(transl_ls)).to(device)
    
    v, j = mano_layer(
        th_pose_coeffs=torch.cat([global_orient, pose], dim=-1),
        th_betas=betas,
        th_trans=transl,
    )
    v = v.clone().detach().cpu().numpy()
    j = j.clone().detach().cpu().numpy()
    
    
    n_ls = []
    for i, mano_p in enumerate(mano_params_ls):
        if i % 10 != 0:
            continue
        name = os.path.basename(mano_p).split('.')[0]
        rgb_name = f"{name}.jpg"
        extrinsic_name = f"{name}.txt"
        for n, dir_p in enumerate(other_rgb_dir_ls):
            cam_name = dir_p.split('/')[-2]
            
            rgb_p = os.path.join(dir_p, rgb_name)
            if not os.path.exists(rgb_p):
                continue

            img = cv2.imread(rgb_p)
            extrinsic_dir = dir_p + extrinsic_ext
            extrinsic_p = os.path.join(extrinsic_dir, extrinsic_name)

            extrinsic = np.loadtxt(extrinsic_p)

            vi = v[i]
            ji = j[i]
            vi = v[i] @ extrinsic[:3, :3].T + extrinsic[:3, 3]
            ji = j[i] @ extrinsic[:3, :3].T + extrinsic[:3, 3]
            ji = np.einsum('ij, nj->ni', other_cam_K_ls[n], ji)
            ji = ji[:, :2] / ji[:, 2:3]
            ji = ji.astype(np.int32)

            render = RGBRenderer(
                resolution=(img.shape[1], img.shape[0]),
                intrinsic_matrix=other_cam_K_ls[n],
            )

            rendered_img, depth = render.get_rgb_img(vi, fi)
            render.release()

            mask = depth > 0
            img[mask] = img[mask] * 0.3 + rendered_img[mask] * 0.7

            save_dir = hand_annotation_dir + '.' + cam_name
            os.makedirs(save_dir, exist_ok=True)
            save_p = os.path.join(save_dir, rgb_name)
            cv2.imwrite(save_p, img)
            # cv2.imwrite('tmp.jpg', img)
            # exit()

        for n, dir_p in enumerate(fisheye_rgb_dir_ls):
            cam_name = dir_p.split('/')[-2]
            rgb_p = os.path.join(dir_p, rgb_name)
            if not os.path.exists(rgb_p):
                continue

            img = cv2.imread(rgb_p)
            extrinsic_dir = dir_p + extrinsic_ext
            extrinsic_p = os.path.join(extrinsic_dir, extrinsic_name)

            extrinsic = np.loadtxt(extrinsic_p)

            vi = v[i]
            ji = j[i]
            vi = v[i] @ extrinsic[:3, :3].T + extrinsic[:3, 3]
            ji = j[i] @ extrinsic[:3, :3].T + extrinsic[:3, 3]

            vi = canonical_to_fisheye_space_np(vi, fisheye_dist_coeffs[0])
            ji = canonical_to_fisheye_space_np(ji, fisheye_dist_coeffs[0])

            ji = np.einsum('ij, nj->ni', fisheye_cam_K_ls[n], ji)
            ji = ji[:, :2] / ji[:, 2:3]
            ji = ji.astype(np.int32)


            render = RGBRenderer(
                resolution=(img.shape[1], img.shape[0]),
                intrinsic_matrix=fisheye_cam_K_ls[n],
            )
            vi = vi * 1000
            rendered_img, depth = render.get_rgb_img(vi, fi)
            render.release()

            mask = depth > 0
            img[mask] = img[mask] * 0.3 + rendered_img[mask] * 0.7

            save_dir = hand_annotation_dir + '.' + cam_name
            os.makedirs(save_dir, exist_ok=True)
            save_p = os.path.join(save_dir, rgb_name)
            img = draw_kpt2d(img, ji, color=(0, 0, 255))
            cv2.imwrite(save_p, img)
            # cv2.imwrite('tmp.jpg', img)
            # exit()



if __name__ == "__main__":
    ext = '.rgb.sync*.split_1_drill'
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-3_all_devices"
    cam_rgb_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"*/*{ext}")))
    extrinsic_ext = '.extrinsic'
    hand_annotation_dir = os.path.join(main_dir, f'0-0_tmp/hand/{ext.split(".")[-1]}.WiLoR.triangl.mano.optim')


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

    other_extrinsic_dir_ls = [x + extrinsic_ext for x in other_rgb_dir_ls]
    fisheye_extrinsic_dir_ls = [x + extrinsic_ext for x in fisheye_rgb_dir_ls]


    from lib.camera_transf import CamTransfRt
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

    from lib.camera_transf import CamTransfRt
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

    viz_float_camera(
        hand_annotation_dir,
        other_rgb_dir_ls,
        other_cam_K_ls,
        fisheye_rgb_dir_ls,
        fisheye_cam_K_ls,
        other_extrinsic_dir_ls,
    )
