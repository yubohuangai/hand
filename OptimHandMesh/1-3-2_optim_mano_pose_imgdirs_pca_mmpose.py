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
from lib.camera_transf import CamTransfRt
from lib.camera_info import AZURE_KINECT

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
    ncomps=25,
    side='right',
    mano_root="./mano_data/",
    use_pca=True,
    root_rot_mode='axisang',
    joint_rot_mode='axisang',
).cuda()

# pca_mat = mano_layer_pca.th_comps
pca_mat = mano_layer_pca.th_selected_comps
# pca_mat = torch.eye(45).cuda()


def smooth_fill_zero(data):
    # data: (N, ...)
    assert data.shape[0] > 0

    mask = data == 0
    for i in range(len(data.shape) - 1):
        mask = torch.all(mask, dim=-1)

    assert not mask[0] and not mask[-1]

    fill_weight = torch.zeros([mask.shape[0], 2], device=data.device)
    fill_index = torch.zeros([mask.shape[0], 2], dtype=torch.int32, device=data.device)
    for i in range(mask.shape[0]):
        if mask[i]:
            prev_true_idx = i - 1
            while 1:
                if not mask[prev_true_idx]:
                    break
                prev_true_idx -= 1
            fill_index[i, 0] = prev_true_idx

            next_true_idx = i + 1
            while 1:
                if not mask[next_true_idx]:
                    break
                next_true_idx += 1
            fill_index[i, 1] = next_true_idx

            fill_weight[i, 1] = (i - fill_index[i, 0]) / (fill_index[i, 1] - fill_index[i, 0])
            fill_weight[i, 0] = (fill_index[i, 1] - i) / (fill_index[i, 1] - fill_index[i, 0])

    for i in range(len(data.shape)-1):
        fill_weight = fill_weight[..., None]

    _fill_data = data[fill_index[:, 0]] * fill_weight[:, 0] + data[fill_index[:, 1]] * fill_weight[:, 1]
    fill_data = data.clone() + _fill_data
    return fill_data


# def remove_abnormal_data(data):



def optim_mano(rgb_dir, mmpose_dir, init_3d_dir, init_mano_dir, optimized_shape, device, cam_E_ls, cam_K_ls):
    name_ls = natsorted(glob.glob(os.path.join(rgb_dir[0], "*.jpg")))
    name_ls = [os.path.basename(x).replace(".jpg", "") for x in name_ls]

    init_3d_ls = []
    init_global_orient_ls = []
    init_hand_pose_ls = []
    init_betas_ls = []
    init_transl_ls = []
    kpt2d_ls = []
    score2d_ls = []
    for name in name_ls:
        init_3d_p = os.path.join(init_3d_dir, name+'.pkl')
        if os.path.exists(init_3d_p):
            with open(init_3d_p, "rb") as f:
                init_3d = pickle.load(f)
        else:
            init_3d = np.zeros([21, 3])
        init_3d_ls.append(init_3d)

        init_mano_p = os.path.join(init_mano_dir, name+'.pkl')
        if os.path.exists(init_mano_p):
            with open(init_mano_p, "rb") as f:
                init_mano = pickle.load(f)
                th_global_orient = init_mano['th_global_orient']
                th_hand_pose = init_mano['th_hand_pose']
                th_betas = init_mano['th_betas']
                transl = init_mano['transl']
        else:
            th_global_orient = torch.zeros([1, 3])
            th_hand_pose = torch.zeros([1, 45])
            th_betas = torch.zeros([1, 10])
            transl = torch.zeros([1, 3])
            
        init_global_orient_ls.append(th_global_orient)
        init_hand_pose_ls.append(th_hand_pose)
        init_betas_ls.append(th_betas)
        init_transl_ls.append(transl)

        kpt2d_i_ls = []
        score2d_i_ls = []
        for mmpose_dir_i in mmpose_dir:
            mmpose_dir_i = os.path.join(mmpose_dir_i, name+'.pkl')
            if os.path.exists(mmpose_dir_i):
                with open(mmpose_dir_i, "rb") as f:
                    mmpose = pickle.load(f)
                    kpts_2d = mmpose['kpts_2d']
                    score_2d = mmpose['kpts_2d_score']
            else:
                kpts_2d = np.zeros([21, 2])
                score_2d = np.zeros([21])
            
            kpt2d_i_ls.append(kpts_2d)
            score2d_i_ls.append(score_2d)

        kpt2d_ls.append(np.stack(kpt2d_i_ls, axis=0))
        score2d_ls.append(np.stack(score2d_i_ls, axis=0))

    init_3d_ls = torch.from_numpy(np.stack(init_3d_ls, axis=0)).float().to(device)
    init_global_orient_ls = torch.cat(init_global_orient_ls, dim=0).float().to(device)
    init_hand_pose_ls = torch.cat(init_hand_pose_ls, dim=0).float().to(device)
    init_betas_ls = torch.cat(init_betas_ls, dim=0).float().to(device)
    init_transl_ls = torch.cat(init_transl_ls, dim=0).float().to(device)
    kpt2d_ls = torch.from_numpy(np.stack(kpt2d_ls, axis=0)).float().to(device)
    score2d_ls = torch.from_numpy(np.stack(score2d_ls, axis=0)).float().to(device)

    # init_3d_ls_mask = torch.all(torch.all(init_3d_ls != 0, dim=-1), dim=-1)
    # kpt2d_ls_mask = torch.all(torch.all(kpt2d_ls != 0, dim=-1), dim=-1)

    init_global_orient_ls = smooth_fill_zero(init_global_orient_ls)
    init_hand_pose_ls = smooth_fill_zero(init_hand_pose_ls)
    init_betas_ls = smooth_fill_zero(init_betas_ls)
    init_transl_ls = smooth_fill_zero(init_transl_ls)
    init_3d_ls = smooth_fill_zero(init_3d_ls)
    kpt2d_ls = smooth_fill_zero(kpt2d_ls)
    score2d_ls = smooth_fill_zero(score2d_ls)

    cam_K_ls = torch.from_numpy(cam_K_ls).float().to(device)
    cam_E_ls = torch.from_numpy(cam_E_ls).float().to(device)

    init_hand_pose_pca_ls = torch.einsum('bi,ij->bj', init_hand_pose_ls, pca_mat.T)
    init_hand_pose_pca_ls = torch.einsum('bj,jk->bk', init_hand_pose_pca_ls, torch.linalg.inv(pca_mat@pca_mat.T))

    with open(optimized_shape, "rb") as f:
        optimized_shape = pickle.load(f)
    optimized_shape = torch.from_numpy(optimized_shape).to(device)

    betas = optimized_shape.repeat(init_global_orient_ls.shape[0], 1)
    op_global_orient = init_global_orient_ls.requires_grad_(True)
    op_pose_pca = init_hand_pose_pca_ls.requires_grad_(True)
    op_transl = init_transl_ls.requires_grad_(True)

    optimizer = torch.optim.Adam(
        [
            {"params": op_global_orient, "lr": 0.01},
            {"params": op_pose_pca, "lr": 0.03},
            {"params": op_transl, "lr": 0.01},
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
        if 'Jun' in init_3d_p:
            # j[:, 4] = v[:, [724, 763]].mean(dim=1)
            j[:, 4] = (v[:, 724] * 2 + v[:, 763]) / 3

        error_kpt3d = torch.norm(j - init_3d_ls, dim=-1).mean()
        loss = error_kpt3d * 1

        aligned_j, _, _, _ = align_pt3d_set(j, init_3d_ls)
        error_kpt3d_aligned = torch.norm(aligned_j - init_3d_ls, dim=-1).mean()
        loss += error_kpt3d_aligned * 1

        # proj 2d
        j_cam_i = torch.einsum('cij, bkj->bcki', cam_E_ls[:, :3, :3], j) + cam_E_ls[:, :3, 3][None, :, None]
        j_cam_i_2d = torch.einsum('cij, bckj->bcki', cam_K_ls, j_cam_i)
        j_cam_i_2d = j_cam_i_2d / j_cam_i_2d[..., -1:]

        error_kpt2d = torch.norm(j_cam_i_2d[..., :2] - kpt2d_ls[..., :2], dim=-1)**2 * (score2d_ls**3)
        error_kpt2d = error_kpt2d.mean()
        loss += error_kpt2d * 3

        error_time = torch.norm(j[1:].clone().detach() - j[:-1], dim=-1).mean()
        loss += error_time * 1
    
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if i % 100 == 0 or i == op_step - 1:
            info = f"step [{i}/{op_step}] Loss: {loss.item():.2f} E_abs: {error_kpt3d.item():.2f} E_aligned: {error_kpt3d_aligned.item():.2f} E_2d: {error_kpt2d.item():.2f} E_time: {error_time.item():.2f}"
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
    for i, name in enumerate(name_ls):
        save_p = os.path.join(op_mano_dir, name+'.pkl')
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
    for i in range(47, 100):
        ext = f'.rgb.sync.undistort.split_{i}_*.WiLoR'
        main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/4-0_Jun"
        optimized_shape = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/0-1_optimized_hand_shape/JunZhou.pkl"

        detection_dir_ls = natsorted(glob.glob(os.path.join(main_dir, f"*/*{ext}")))
        print(i, len(detection_dir_ls))
        if len(detection_dir_ls) == 0:
            print(f"No detection dir found for {ext}")
            continue
        ext_sep = detection_dir_ls[0].split(".")
        trangl_dir = f"{main_dir}/0-0_tmp/hand/{ext_sep[-2]}.mmpose.triangl"
        init_mano_dir = f"{main_dir}/0-0_tmp/hand/{ext_sep[-2]}.mmpose.triangl.mano"
        op_mano_dir = f"{main_dir}/0-0_tmp/hand/{ext_sep[-2]}.2d3d.triangl.mano.optim"
        os.makedirs(trangl_dir, exist_ok=True)
        os.makedirs(init_mano_dir, exist_ok=True)
        os.makedirs(op_mano_dir, exist_ok=True)

        rgb_dir = [x.replace(".WiLoR", "") for x in detection_dir_ls]
        mmpose_dir = [x.replace(".WiLoR", ".mmpose") for x in detection_dir_ls]

        op_step = 2000
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
        for dir_p in rgb_dir:
            camera_name = dir_p.split('/')[-2]
            head = camera_name.split('_')[0]
            camera_id = camera_name.split('_')[-1]
            if head == 'k4a':
                if camera_id in AZURE_KINECT:
                    cam_K_ls.append(AZURE_KINECT[camera_id]["1080P"]["INTRINSIC"])
                else:
                    raise ValueError(f"Camera {camera_id} not found in AZURE_KINECT")
        cam_K_ls = np.array(cam_K_ls)

        optim_mano(rgb_dir, mmpose_dir, trangl_dir, init_mano_dir, optimized_shape, device, cam_E_ls, cam_K_ls)