import torch
import numpy as np
import os
import pickle
from natsort import natsorted
import roma
from manopth.manolayer import ManoLayer
import copy
import tqdm
import glob

from lib.mano_warper import MANO
from lib.viz_pcl import visualize_3d_data, visualize_mesh, visulize_o3d
from lib.avg_rot import average_quaternion_torch, average_quaternion_batch


mano_layer = ManoLayer(
    center_idx=0,
    ncomps=45,
    side='right',
    mano_root="./mano_data/",
    use_pca=False,
    root_rot_mode='axisang',
    joint_rot_mode='axisang',
).cuda()

mano_layer_pca = ManoLayer(
    center_idx=0,
    ncomps=15,
    side='right',
    mano_root="./mano_data/",
    use_pca=True,
    root_rot_mode='axisang',
    joint_rot_mode='axisang',
).cuda()

pca_mat = mano_layer_pca.th_comps
# pca_mat = mano_layer_pca.th_selected_comps


def optim_mano(init_3d_dir, init_mano_dir, optimized_shape, device):
    init_3d_p_ls = natsorted(os.listdir(init_3d_dir))
    init_mano_p_ls = natsorted(os.listdir(init_mano_dir))

    init_3d_ls = []
    init_global_orient_ls = []
    init_hand_pose_ls = []
    init_betas_ls = []
    init_transl_ls = []
    for init_3d_p, init_mano_p in zip(init_3d_p_ls, init_mano_p_ls):
        init_3d_p = os.path.join(init_3d_dir, init_3d_p)
        init_mano_p = os.path.join(init_mano_dir, init_mano_p)
        with open(init_3d_p, "rb") as f:
            init_3d = pickle.load(f)
        with open(init_mano_p, "rb") as f:
            init_mano = pickle.load(f)

        init_3d_ls.append(init_3d)
        init_global_orient_ls.append(init_mano['th_global_orient'])
        init_hand_pose_ls.append(init_mano['th_hand_pose'])
        init_betas_ls.append(init_mano['th_betas'])
        init_transl_ls.append(init_mano['transl'])

    init_3d_ls = torch.tensor(init_3d_ls).to(device)
    init_global_orient_ls = torch.cat(init_global_orient_ls, dim=0).to(device)
    init_hand_pose_ls = torch.cat(init_hand_pose_ls, dim=0).to(device)
    init_betas_ls = torch.cat(init_betas_ls, dim=0).to(device)
    init_transl_ls = torch.cat(init_transl_ls, dim=0).to(device)

    with open(optimized_shape, "rb") as f:
        optimized_shape = pickle.load(f)
    optimized_shape = torch.from_numpy(optimized_shape).to(device)

    betas = optimized_shape.repeat(init_global_orient_ls.shape[0], 1)
    op_global_orient = init_global_orient_ls.requires_grad_(True)
    op_pose = init_hand_pose_ls.requires_grad_(True)
    op_transl = init_transl_ls.requires_grad_(True)

    optimizer = torch.optim.AdamW(
        [
            {"params": op_global_orient, "lr": 0.001},
            {"params": op_pose, "lr": 0.003},
            {"params": op_transl, "lr": 0.01},
        ],
        lr=0.001,
    )

    for i in range(op_step):
        pose = torch.cat([op_global_orient, op_pose], dim=-1)

        v, j = mano_layer(
            th_pose_coeffs=pose,
            th_betas=betas,
            th_trans=op_transl,
        )

        j[:, 20] = v[:, [672, 693]].mean(dim=-2)
        j[:, 8] = v[:, 333]

        error_kpt3d = torch.norm(j - init_3d_ls, dim=-1).mean()
        loss = error_kpt3d * 1

        error_time = torch.norm(j[1:] - j[:-1], dim=-1).mean()
        loss += error_time * 0.1
    
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if i % 100 == 0:
            info = f"step [{i}/{op_step}] Loss: {loss.item()} E_abs: {error_kpt3d.item()} E_time: {error_time.item()}"
            print(info)

        for param_group in optimizer.param_groups:
            param_group['lr'] = param_group['lr'] * 0.999


    v = v.detach().cpu().numpy()[0]
    j = j.detach().cpu().numpy()[0]
    f = mano_layer.th_faces.clone().detach().cpu().numpy()
    # visulize_o3d(
    #     pcls=[init_3d_ls[0], j], 
    #     pcls_color=[np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])],
    #     meshes=((v, f))
    # )

    for i, init_3d_p in enumerate(init_3d_p_ls):
        save_p = os.path.join(op_mano_dir, init_3d_p)
        save_dt = {
            "betas": betas[i].detach().cpu().numpy(),
            "pose": op_pose[i].detach().cpu().numpy(),
            "global_orient": op_global_orient[i].detach().cpu().numpy(),
            "transl": op_transl[i].detach().cpu().numpy(),
        }
        with open(save_p, "wb") as f:
            pickle.dump(save_dt, f)
    # save_dt = {
    #     "betas": betas[0].detach().cpu().numpy(),
    #     "pose": op_pose.detach().cpu().numpy(),
    #     "global_orient": op_global_orient.detach().cpu().numpy(),
    #     "transl": op_transl.detach().cpu().numpy(),
    # }
    # with open(op_mano_dir, "wb") as f:
    #     pickle.dump(save_dt, f)


if __name__ == "__main__":
    for i in range(100):
        ext = f'.rgb.sync.undistort.split_{i}_*.WiLoR'
        main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/4-0_Jun"
        optimized_shape = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/0-1_optimized_hand_shape/JunZhou.pkl"

        detection_dir_ls = natsorted(glob.glob(os.path.join(main_dir, f"*/*{ext}")))
        print(i, len(detection_dir_ls))
        if len(detection_dir_ls) == 0:
            print(f"No detection dir found for {ext}")
            continue
        ext_sep = detection_dir_ls[0].split(".")
        trangl_dir = f"{main_dir}/0-0_tmp/hand/{ext_sep[-2]}.{ext_sep[-1]}.triangl"
        init_mano_dir = f"{main_dir}/0-0_tmp/hand/{ext_sep[-2]}.{ext_sep[-1]}.triangl.mano"
        op_mano_dir = f"{main_dir}/0-0_tmp/hand/{ext_sep[-2]}.{ext_sep[-1]}.triangl.mano.optim"
        os.makedirs(trangl_dir, exist_ok=True)
        os.makedirs(init_mano_dir, exist_ok=True)
        os.makedirs(op_mano_dir, exist_ok=True)

        op_step = 3000
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        mano_layer = mano_layer.to(device)

        optim_mano(trangl_dir, init_mano_dir, optimized_shape, device)