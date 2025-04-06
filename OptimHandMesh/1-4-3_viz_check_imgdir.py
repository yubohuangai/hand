import torch
import numpy as np
import os
import pickle
from natsort import natsorted
import roma
from manopth.manolayer import ManoLayer
import copy
import tqdm
import cv2
import multiprocessing as mp
import glob

from lib.mano_warper import MANO
from lib.viz_pcl import visualize_3d_data, visualize_mesh
from lib.avg_rot import average_quaternion_torch, average_quaternion_batch
from lib.render import RGBRenderer
from lib.camera_info import AZURE_KINECT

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


def viz_one(data):
    img_n, vi, ji = data

    img_ls = []
    for j in range(len(img_dir_ls)):
        img_p = os.path.join(img_dir_ls[j], img_n)
        img = cv2.imread(img_p)

        mmpose_p = os.path.join(img_dir_ls[j]+".mmpose", img_n.replace(".jpg", ".pkl"))
        if os.path.exists(mmpose_p):
            with open(mmpose_p, "rb") as f:
                data_2d = pickle.load(f)
            mmpose_pt2d = data_2d["kpts_2d"]
        else:
            mmpose_pt2d = np.ones([21, 2]) * -1

        vij = vi @ cam_E_ls[j][:3, :3].T + cam_E_ls[j][:3, 3]
        jij = ji @ cam_E_ls[j][:3, :3].T + cam_E_ls[j][:3, 3]
        jij[20] = vij[[672, 693]].mean(axis=-2)
        jij[8] = vij[333]

        render = RGBRenderer(
            resolution=(1920, 1080),
            intrinsic_matrix=cam_K_ls[j],
        )
        rendered_img, depth = render.get_rgb_img(vij, fi)
        render.release()

        mask = depth > 0
        img[mask] = img[mask] * 0.3 + rendered_img[mask] * 0.7

        j2d_j = jij @ cam_K_ls[j][:3, :3].T
        j2d_j = j2d_j[:, :2] / j2d_j[:, 2:3]
        j2d_j = j2d_j.astype(np.int32)
        for pt2d in j2d_j:
            img = cv2.circle(img, tuple(pt2d), 2, (0, 255, 0), -1)

        for pt2d in mmpose_pt2d:
            pt2d = pt2d.astype(np.int32)
            img = cv2.circle(img, tuple(pt2d), 2, (255, 0, 0), -1)

        img_ls.append(img)

    img1 = np.concatenate(img_ls[:3], axis=1)
    img2 = np.concatenate(img_ls[3:], axis=1)
    img = np.concatenate([img1, img2], axis=0)
    save_p = os.path.join(viz_check_dir, img_n.replace(".pkl", f".jpg"))
    img = cv2.resize(img, (img.shape[1]//2, img.shape[0]//2))
    cv2.imwrite(save_p, img)


def viz_mano(mano_params_path, img_dir_ls, cam_E_ls, cam_K_ls):
    img_n_ls = natsorted(os.listdir(img_dir_ls[0]))
    img_n_ls = [os.path.basename(x) for x in img_n_ls]
    pt3d_p_ls = []
    betas_ls = []
    pose_ls = []
    global_orient_ls = []
    transl_ls = []
    for i in range(len(img_n_ls)):

        op_mano_p = os.path.join(mano_params_path, img_n_ls[i].replace(".jpg", ".pkl"))
        with open(op_mano_p, "rb") as f:
            mano_params = pickle.load(f)
        betas_ls.append(mano_params["betas"])
        pose_ls.append(mano_params["pose"])
        global_orient_ls.append(mano_params["global_orient"])
        transl_ls.append(mano_params["transl"])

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


    pt3d_p_ls = pt3d_p_ls[::step]
    img_n_ls = img_n_ls[::step]
    v = v[::step]
    j = j[::step]
    # viz_one((img_n_ls[0], v[0], j[0]))
    with mp.Pool(mp.cpu_count()) as pool:
        pool.map(viz_one, zip(img_n_ls, v, j))


if __name__ == "__main__":
    method = "2d3d"
    for i in range(0, 100):
        step = 30
        ext = f'.rgb.sync.undistort.split_{i}_*.WiLoR'
        main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/4-0_Jun"
        optimized_shape = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/0-1_optimized_hand_shape/JunZhou.pkl"

        detection_dir_ls = natsorted(glob.glob(os.path.join(main_dir, f"k4a_*/*{ext}")))
        print(i, len(detection_dir_ls))
        if len(detection_dir_ls) == 0:
            print(f"No detection dir found for {ext}")
            continue

        ext_sep = detection_dir_ls[0].split(".")
        trangl_dir = f"{main_dir}/0-0_tmp/hand/{ext_sep[-2]}.{method}.triangl"
        init_mano_dir = f"{main_dir}/0-0_tmp/hand/{ext_sep[-2]}.{method}.triangl.mano"
        op_mano_dir = f"{main_dir}/0-0_tmp/hand/{ext_sep[-2]}.{method}.triangl.mano.optim"
        viz_check_dir = f"{main_dir}/0-0_tmp/hand/{ext_sep[-2]}.{method}.triangl.mano.optim.viz_check"
        os.makedirs(trangl_dir, exist_ok=True)
        os.makedirs(init_mano_dir, exist_ok=True)
        os.makedirs(op_mano_dir, exist_ok=True)
        os.makedirs(viz_check_dir, exist_ok=True)

        img_ext = ext.split(ext_sep[-1])[0][:-1]
        img_dir_ls = natsorted(glob.glob(os.path.join(main_dir, f"k4a_*/*{img_ext}")))
        img_dir_ls = [x for x in img_dir_ls if x.split('.')[-1].startswith("split")]

        device = torch.device("cpu")
        mano_layer = mano_layer.to(device)
        
        from lib.camera_transf import CamTransfRt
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

        cam_K_ls = []
        for dir_p in img_dir_ls:
            camera_name = dir_p.split('/')[-2]
            head = camera_name.split('_')[0]
            camera_id = camera_name.split('_')[-1]
            if head == 'k4a':
                if camera_id in AZURE_KINECT:
                    cam_K_ls.append(AZURE_KINECT[camera_id]["1080P"]["INTRINSIC"])
                else:
                    raise ValueError(f"Camera {camera_id} not found in AZURE_KINECT")
        cam_K_ls = np.array(cam_K_ls)
        
        viz_mano(op_mano_dir, img_dir_ls, cam_E_ls, cam_K_ls)