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
    pt3d_p, img_n, vi, ji = data
    with open(pt3d_p, "rb") as f:
        pt3d = pickle.load(f)

    # vi, ji = mano_layer(
    #     th_pose_coeffs=torch.cat([global_orient[None], pose[None]], dim=-1),
    #     th_betas=betas[None],
    #     th_trans=transl[None],
    # )
    # fi = mano_layer.th_faces.clone().detach().cpu().numpy()
    # vi = vi.clone().detach().cpu().numpy()[0]
    # ji = ji.clone().detach().cpu().numpy()[0]
    

    error = (ji - pt3d)**2
    print(error.mean())
    # exit()


    # visualize_3d_data(
    #     pcls=[vi],
    #     pcls_color=[np.array([1.0, 0.0, 0.0])],
    #     frames=[np.eye(4)],
    #     frames_color=[np.array([0.0, 1.0, 0.0])],
    # )
    # visualize_mesh((vi, fi))

    img_ls = []
    for j in range(len(image_dir_ls)):
        img_p = os.path.join(image_dir_ls[j], img_n).replace(".pkl", ".png")
        img = cv2.imread(img_p)

        vij = vi @ cam_E_ls[j][:3, :3].T + cam_E_ls[j][:3, 3]
        jij = ji @ cam_E_ls[j][:3, :3].T + cam_E_ls[j][:3, 3]
        jij[20] = vij[[672, 693]].mean(axis=-2)
        jij[8] = vij[333]
        pt3d_j = pt3d @ cam_E_ls[j][:3, :3].T + cam_E_ls[j][:3, 3]

        render = RGBRenderer(
            resolution=(1920, 1080),
            intrinsic_matrix=cam_K_ls[j],
        )
        rendered_img, depth = render.get_rgb_img(vij, fi)
        render.release()

        mask = depth > 0
        img[mask] = img[mask] * 0.3 + rendered_img[mask] * 0.7

        pt2d_j = pt3d_j @ cam_K_ls[j][:3, :3].T
        pt2d_j = pt2d_j[:, :2] / pt2d_j[:, 2:3]
        pt2d_j = pt2d_j.astype(np.int32)
        for pt2d in pt2d_j:
            img = cv2.circle(img, tuple(pt2d), 4, (255, 0, 0), -1)

        j2d_j = jij @ cam_K_ls[j][:3, :3].T
        j2d_j = j2d_j[:, :2] / j2d_j[:, 2:3]
        j2d_j = j2d_j.astype(np.int32)
        for pt2d in j2d_j:
            img = cv2.circle(img, tuple(pt2d), 2, (0, 255, 0), -1)

        img_ls.append(img)

    img1 = np.concatenate(img_ls[:3], axis=1)
    img2 = np.concatenate(img_ls[3:], axis=1)
    img = np.concatenate([img1, img2], axis=0)
    save_p = os.path.join(save_dir, img_n.replace(".pkl", f".png"))
    cv2.imwrite(save_p, img[::2, ::2, :])


def viz_mano(mano_params_path, init_pt3d_dir, image_dir_ls, cam_E_ls, cam_K_ls):
    with open(mano_params_path, "rb") as f:
        mano_params = pickle.load(f)

    pose = torch.from_numpy(mano_params["pose"]).to(device)
    betas = torch.from_numpy(mano_params["betas"]).to(device)[None]
    betas = betas.repeat(pose.shape[0], 1)
    global_orient = torch.from_numpy(mano_params["global_orient"]).to(device)
    transl = torch.from_numpy(mano_params["transl"]).to(device)

    img_n_ls = natsorted(os.listdir(init_pt3d_dir))

    pt3d_p_ls = []
    for i in range(len(img_n_ls)):
        pt3d_p = os.path.join(init_pt3d_dir, img_n_ls[i])
        pt3d_p_ls.append(pt3d_p)

    v, j = mano_layer(
        th_pose_coeffs=torch.cat([global_orient, pose], dim=-1),
        th_betas=betas,
        th_trans=transl,
    )
    v = v.clone().detach().cpu().numpy()
    j = j.clone().detach().cpu().numpy()


    # for i in range(len(img_n_ls)):
    #     viz_one((pt3d_p_ls[i], img_n_ls[i], pose[i], betas[i], global_orient[i], transl[i], cam_E_ls_ls[i], cam_K_ls_ls[i]))
    
    with mp.Pool(mp.cpu_count()) as pool:
        pool.map(viz_one, zip(pt3d_p_ls, img_n_ls, v, j))

    # for i in range(len(img_n_ls)):
    #     pt3d_p = os.path.join(init_pt3d_dir, img_n_ls[i])
    #     with open(pt3d_p, "rb") as f:
    #         pt3d = pickle.load(f)

    #     vi, ji = mano_layer(
    #         th_pose_coeffs=torch.cat([global_orient[[i]], pose[[i]]], dim=-1),
    #         th_betas=betas,
    #         th_trans=transl[[i]],
    #     )
    #     fi = mano_layer.th_faces.clone().detach().cpu().numpy()
    #     vi = vi.clone().detach().cpu().numpy()[0]
    #     ji = ji.clone().detach().cpu().numpy()[0]
        

    #     error = (ji - pt3d)**2
    #     print(error.mean())
    #     # exit()


    #     # visualize_3d_data(
    #     #     pcls=[vi],
    #     #     pcls_color=[np.array([1.0, 0.0, 0.0])],
    #     #     frames=[np.eye(4)],
    #     #     frames_color=[np.array([0.0, 1.0, 0.0])],
    #     # )
    #     # visualize_mesh((vi, fi))

    #     img_ls = []
    #     for j in range(len(image_dir_ls)):
    #         img_p = os.path.join(image_dir_ls[j], img_n_ls[i]).replace(".pkl", ".png")
    #         img = cv2.imread(img_p)

    #         vij = vi @ cam_E_ls[j][:3, :3].T + cam_E_ls[j][:3, 3]
    #         jij = ji @ cam_E_ls[j][:3, :3].T + cam_E_ls[j][:3, 3]
    #         jij[20] = vij[[672, 693]].mean(axis=-2)
    #         jij[8] = vij[333]
    #         pt3d_j = pt3d @ cam_E_ls[j][:3, :3].T + cam_E_ls[j][:3, 3]

    #         render = RGBRenderer(
    #             resolution=(1920, 1080),
    #             intrinsic_matrix=cam_K_ls[j],
    #         )
    #         rendered_img, depth = render.get_rgb_img(vij, fi)
    #         render.release()

    #         mask = depth > 0
    #         img[mask] = img[mask] * 0.3 + rendered_img[mask] * 0.7

    #         pt2d_j = pt3d_j @ cam_K_ls[j][:3, :3].T
    #         pt2d_j = pt2d_j[:, :2] / pt2d_j[:, 2:3]
    #         pt2d_j = pt2d_j.astype(np.int32)
    #         for pt2d in pt2d_j:
    #             img = cv2.circle(img, tuple(pt2d), 4, (255, 0, 0), -1)

    #         j2d_j = jij @ cam_K_ls[j][:3, :3].T
    #         j2d_j = j2d_j[:, :2] / j2d_j[:, 2:3]
    #         j2d_j = j2d_j.astype(np.int32)
    #         for pt2d in j2d_j:
    #             img = cv2.circle(img, tuple(pt2d), 2, (0, 255, 0), -1)

    #         img_ls.append(img)

    #     img1 = np.concatenate(img_ls[:3], axis=1)
    #     img2 = np.concatenate(img_ls[3:], axis=1)
    #     img = np.concatenate([img1, img2], axis=0)
    #     save_p = os.path.join(save_dir, img_n_ls[i].replace(".pkl", f".png"))
    #     cv2.imwrite(save_p, img[::2, ::2, :])
    #     #     cv2.imshow("img", img)
    #     #     cv2.waitKey(0)
    #     # exit()


if __name__ == "__main__":
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device("cpu")
    mano_layer = mano_layer.to(device)

    image_dir_ls = [
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000050215012/2025-02-18_11-52-40.rgb_split_1",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000619514412/2025-02-18_11-52-40.rgb_split_1",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000623301312/2025-02-18_10-47-00.rgb_split_1",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000756301312/2025-02-18_10-47-00.rgb_split_1",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000757214012/2025-02-18_11-56-12.rgb_split_1",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/001512595012/2025-02-18_11-56-12.rgb_split_1",
    ]
    init_pt3d_dir = r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/trianglulation_pt3d"
    mano_params_path = r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/optim_mano_params.pkl"
    save_dir = r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/viz_check"
    os.makedirs(save_dir, exist_ok=True)
    
    from lib.camera_transf import CamTransfRt
    rotquat = np.array([
        [-0.0414, -0.4195, -0.3101,  0.8522],
        [ 0.0193, -0.3098, -0.1683,  0.9359],
        [-0.0316, -0.2729, -0.1819,  0.9447],
        [ 0.0497, -0.2804, -0.2185,  0.9332],
        [ 0.0086, -0.3808, -0.2762,  0.8823]
    ])
    trans = np.array([
        [ 347.5767, -112.8344,  210.0825],
        [ 420.7970,  -52.6390,  114.2151],
        [ 408.7768,  -80.6857,  149.4777],
        [ 362.0745,  -65.4173,   68.1220],
        [ 393.8326, -175.0898,  158.3783]
    ])
    cam_Rt = CamTransfRt(rotquat, trans)
    cam_E_ls = [np.eye(4)]
    for i in range(rotquat.shape[0]):
        cam_E_ls.append(cam_Rt.get_n2m_Rt(0, i+1))
    cam_E_ls = np.array(cam_E_ls)

    cam_K_ls = []
    for dir_p in image_dir_ls:
        cam_name = dir_p.split("/")[-2]
        cam_K_ls.append(AZURE_KINECT[cam_name]["1080P"]["INTRINSIC"])
    cam_K_ls = np.array(cam_K_ls)
    
    viz_mano(mano_params_path, init_pt3d_dir, image_dir_ls, cam_E_ls, cam_K_ls)
