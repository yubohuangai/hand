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


def align_pt3d_set(src_pt3d, tgt_pt3d):
    # Convert to torch tensors if not already
    src_pt3d = torch.as_tensor(src_pt3d, dtype=torch.float32)
    tgt_pt3d = torch.as_tensor(tgt_pt3d, dtype=torch.float32)

    # Center the point sets
    src_mean = src_pt3d.mean(dim=1, keepdim=True)  # (B, 1, 3)
    tgt_mean = tgt_pt3d.mean(dim=1, keepdim=True)  # (B, 1, 3)
    src_centered = src_pt3d - src_mean  # (B, n, 3)
    tgt_centered = tgt_pt3d - tgt_mean  # (B, n, 3)

    # Calculate scale
    src_scale = torch.norm(src_centered, dim=2).mean(dim=1)  # (B,)
    tgt_scale = torch.norm(tgt_centered, dim=2).mean(dim=1)  # (B,)
    scale = (tgt_scale / src_scale).unsqueeze(-1).unsqueeze(-1)  # (B, 1, 1)

    # Scale source points
    src_scaled = scale * src_centered

    # Compute rotation using SVD for each batch
    H = src_scaled.transpose(1, 2) @ tgt_centered  # (B, 3, 3)
    U, _, Vt = torch.linalg.svd(H)  # (B, 3, 3), (B, 3), (B, 3, 3)
    R = Vt.transpose(1, 2) @ U.transpose(1, 2)  # (B, 3, 3)

    # Handle reflection case
    det = torch.linalg.det(R)  # (B,)
    Vt_adj = Vt.clone()
    Vt_adj[det < 0, :, -1] *= -1
    R = Vt_adj.transpose(1, 2) @ U.transpose(1, 2)  # (B, 3, 3)

    # Calculate translation
    t = tgt_mean - (R @ (scale * src_mean.transpose(1, 2))).transpose(1, 2)  # (B, 1, 3)

    # Transform source points
    aligned_src = (1 * src_pt3d) @ R.transpose(1, 2) + t  # (B, n, 3)

    return aligned_src, R, t.squeeze(1), scale.squeeze(-1).squeeze(-1)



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
    ncomps=45,
    side='right',
    mano_root="./mano_data/",
    use_pca=True,
    root_rot_mode='axisang',
    joint_rot_mode='axisang',
).cuda()

# pca_mat = mano_layer_pca.th_comps
pca_mat = mano_layer_pca.th_selected_comps
# pca_mat = torch.eye(45).cuda()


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

    init_hand_pose_pca_ls = torch.einsum('bi,ij->bj', init_hand_pose_ls, pca_mat.T)
    init_hand_pose_pca_ls = torch.einsum('bj,jk->bk', init_hand_pose_pca_ls, torch.linalg.inv(pca_mat@pca_mat.T))

    with open(optimized_shape, "rb") as f:
        optimized_shape = pickle.load(f)
    optimized_shape = torch.from_numpy(optimized_shape).to(device)

    betas = optimized_shape.repeat(init_global_orient_ls.shape[0], 1)
    op_global_orient = init_global_orient_ls.requires_grad_(True)
    op_pose_pca = init_hand_pose_pca_ls.requires_grad_(True)
    op_transl = init_transl_ls.requires_grad_(True)

    optimizer = torch.optim.AdamW(
        [
            {"params": op_global_orient, "lr": 0.01},
            {"params": op_pose_pca, "lr": 0.03},
            # {"params": op_transl, "lr": 0.0003},
        ],
        lr=0.001,
    )

    for i in range(op_step):
        pose = torch.cat([op_global_orient, op_pose_pca], dim=-1)
        v, j = mano_layer_pca(
            th_pose_coeffs=pose,
            th_betas=betas,
            th_trans=op_transl,
        )

        # j[:, 20] = v[:, [672, 693]].mean(dim=-2)
        # j[:, 8] = v[:, 333]

        error_kpt3d = torch.norm(j - init_3d_ls, dim=-1).mean()
        loss = error_kpt3d * 1

        aligned_j, _, _, _ = align_pt3d_set(j, init_3d_ls)
        error_kpt3d_aligned = torch.norm(aligned_j - init_3d_ls, dim=-1).mean()
        loss += error_kpt3d_aligned * 3

        # error_tip = torch.norm(j[:, [4, 8, 12, 16, 20]] - init_3d_ls[:, [4, 8, 12, 16, 20]], dim=-1).mean()
        # loss += error_tip * 3

        error_time = torch.norm(j[1:] - j[:-1], dim=-1).mean()
        loss += error_time * 0.1
    
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if i % 100 == 0 or i == op_step - 1:
            info = f"step [{i}/{op_step}] Loss: {loss.item()} E_abs: {error_kpt3d.item()} E_aligned: {error_kpt3d_aligned.item()} E_time: {error_time.item()}"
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

    op_pose = torch.einsum('bi,ij->bj', op_pose_pca.clone().detach(), pca_mat)
    print(op_pose.shape)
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
        trangl_dir = f"{main_dir}/0-0_tmp/hand/{ext_sep[-2]}.{ext_sep[-1]}.triangl_mmpose"
        init_mano_dir = f"{main_dir}/0-0_tmp/hand/{ext_sep[-2]}.{ext_sep[-1]}.triangl_mmpose.mano"
        op_mano_dir = f"{main_dir}/0-0_tmp/hand/{ext_sep[-2]}.{ext_sep[-1]}.triangl_mmpose.mano.optim"
        os.makedirs(trangl_dir, exist_ok=True)
        os.makedirs(init_mano_dir, exist_ok=True)
        os.makedirs(op_mano_dir, exist_ok=True)

        op_step = 3000
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        mano_layer = mano_layer.to(device)

        optim_mano(trangl_dir, init_mano_dir, optimized_shape, device)