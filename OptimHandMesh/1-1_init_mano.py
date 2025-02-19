import torch
import numpy as np
import os
import pickle
from natsort import natsorted
import roma
from manopth.manolayer import ManoLayer
import copy
import tqdm

from lib.mano_warper import MANO
from lib.viz_pcl import visualize_3d_data
from lib.avg_rot import average_quaternion_torch, average_quaternion_batch

mano = MANO(
    data_dir="./mano_data/",
    model_path="./mano_data/",
    gender="neutral",
    num_hand_joints=15,
    mean_params="./mano_data/mano_mean_params.npz",
    create_body_pose=False,
)

mano_layer = ManoLayer(
    center_idx=0,
    ncomps=45,
    side='right',
    mano_root="./mano_data/",
    use_pca=False,
    root_rot_mode='axisang',
    joint_rot_mode='axisang',
)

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
    aligned_src = (scale * src_pt3d) @ R.transpose(1, 2) + t  # (B, n, 3)

    return aligned_src, R, t.squeeze(1), scale.squeeze(-1).squeeze(-1)


def init_mano(detection_dir_ls, init_3d_dir, cam_K_ls, cam_E_ls):
    all_detection_p_ls = []
    for detection_dir_p in detection_dir_ls:
        detection_p_ls = os.listdir(detection_dir_p)
        for detection_p in detection_p_ls:
            if detection_p not in all_detection_p_ls:
                all_detection_p_ls.append(detection_p)
    all_detection_p_ls = natsorted(all_detection_p_ls)

    
    bar = tqdm.tqdm(all_detection_p_ls, desc="init_mano")
    i = 0
    for name in bar:
        init_pt3d_p = os.path.join(init_3d_dir, name)
        if os.path.exists(init_pt3d_p):
            with open(init_pt3d_p, "rb") as f:
                init_pt3d = pickle.load(f)
        else:
            continue

        init_pt3d = torch.from_numpy(init_pt3d).float()

        aligned_pd_joint_3d_ls = []
        align_error_ls = []
        pd_mano_global_orient_ls = []
        pd_mano_hand_pose_ls = []
        pd_mano_betas_ls = []
        for j in range(len(detection_dir_ls)):
            detection_p = all_detection_p_ls[j]
            detection_p = os.path.join(detection_dir_ls[j], detection_p)
            if not os.path.exists(detection_p):
                continue

            with open(detection_p, "rb") as f:
                detection = pickle.load(f)

            mano_global_orient = torch.from_numpy(detection['mano_global_orient']).float()[None, ...]
            mano_hand_pose = torch.from_numpy(detection['mano_hand_pose']).float()[None, ...]
            mano_betas = torch.from_numpy(detection['mano_betas']).float()[None, ...]

            mano_out = mano(
                global_orient=mano_global_orient,
                hand_pose=mano_hand_pose,
                betas=mano_betas,
            )

            pred_joint_3d = mano_out.joints
            pred_vert_3d = mano_out.vertices

            aligned_pred_joint_3d, R, t, s = align_pt3d_set(pred_joint_3d, init_pt3d[None])

            # aligned_pred_joint_3d = torch.einsum('b, bni -> bni', s, pred_joint_3d)
            # aligned_pred_joint_3d = torch.einsum('bni,bji -> bnj', aligned_pred_joint_3d, R)
            # aligned_pred_joint_3d = aligned_pred_joint_3d + t[:, None]

            mano_global_orient = torch.einsum('bij,bnjk -> bnik', R, mano_global_orient)

            align_error = torch.norm(aligned_pred_joint_3d - init_pt3d[None], dim=-1).mean()
            aligned_pd_joint_3d_ls.append(aligned_pred_joint_3d)
            align_error_ls.append(align_error)
            pd_mano_global_orient_ls.append(mano_global_orient)
            pd_mano_hand_pose_ls.append(mano_hand_pose)
            pd_mano_betas_ls.append(mano_betas)

            # visualize_3d_data([aligned_pred_joint_3d[0].cpu().numpy(), init_pt3d.cpu().numpy()], pcls_color=[[1, 0, 0], [0, 1, 0]], frames=[np.eye(4)], frames_color=[[1, 0, 0], [0, 1, 0]])

        pd_mano_global_orient = torch.cat(pd_mano_global_orient_ls, dim=0)
        pd_mano_hand_pose = torch.cat(pd_mano_hand_pose_ls, dim=0)
        pd_mano_betas = torch.cat(pd_mano_betas_ls, dim=0)
        align_error_ls = torch.tensor(align_error_ls)

        # region [average topk mano]
        less_than_thresh = align_error_ls < THRESH
        topk = min(TOPK, less_than_thresh.sum())
        topk = max(MIN_NUM, topk)
        
        topk_idx = torch.argsort(align_error_ls)[:topk]

        pd_mano_global_orient = pd_mano_global_orient[topk_idx, 0]
        pd_mano_hand_pose = pd_mano_hand_pose[topk_idx]
        pd_mano_betas = pd_mano_betas[topk_idx]

        pd_mano_global_orient_quat = roma.rotmat_to_unitquat(pd_mano_global_orient)
        avg_mano_global_orient_quat = average_quaternion_torch(pd_mano_global_orient_quat)
        avg_mano_global_orient = roma.unitquat_to_rotmat(avg_mano_global_orient_quat)[None, None]

        pd_mano_hand_pose_quat = roma.rotmat_to_unitquat(pd_mano_hand_pose).transpose(0, 1)
        avg_mano_hand_pose_quat = average_quaternion_batch(pd_mano_hand_pose_quat)
        avg_mano_hand_pose = roma.unitquat_to_rotmat(avg_mano_hand_pose_quat)[None]

        avg_mano_betas = pd_mano_betas.mean(dim=0)[None]
        # endregion [average topk mano]


        # region [r, t, s]
        mano_out = mano(
            betas=avg_mano_betas,
            global_orient=avg_mano_global_orient,
            hand_pose=avg_mano_hand_pose,
        )
        joint_3d = mano_out.joints

        # print(joint_3d.shape)
        # visualize_3d_data(
        #     pcls=[init_pt3d[1:].detach().cpu().numpy(), init_pt3d[:1].detach().cpu().numpy()],
        #     pcls_color=[[1, 0, 0], [0, 1, 0]],
        #     frames=[np.eye(4)],
        #     frames_color=[[1, 0, 0], [0, 1, 0]],
        # )
        # exit()
        aligned_joint_3d, R, t, s = align_pt3d_set(joint_3d, init_pt3d[None])
        error = torch.norm(aligned_joint_3d - init_pt3d[None], dim=-1).mean()

        global_orient = torch.einsum('bij,bnjk -> bnik', R, avg_mano_global_orient)
        transl = init_pt3d[None].mean(dim=1)
        # endregion [transl]


        avg_mano_hand_pose = roma.rotmat_to_rotvec(avg_mano_hand_pose)
        global_orient = roma.rotmat_to_rotvec(global_orient)

        th_pose_coeffs = torch.cat([global_orient, avg_mano_hand_pose], dim=-2).reshape(-1, 48)
        th_global_orient = th_pose_coeffs[:, :3]
        th_hand_pose = th_pose_coeffs[:, 3:]
        th_betas = avg_mano_betas
        transl = init_pt3d[None, 0] / 1000

        v, j = mano_layer(
            th_pose_coeffs=th_pose_coeffs,
            th_betas=th_betas,
            th_trans=transl,
        )
        transl2 = (init_pt3d[None, 0] - j[:, 0]) / 1000
        transl = transl + transl2


        # avg_mano_hand_pose = roma.rotmat_to_rotvec(avg_mano_hand_pose)
        # avg_mano_global_orient = roma.rotmat_to_rotvec(avg_mano_global_orient)
        # th_pose_coeffs = torch.cat([avg_mano_global_orient, avg_mano_hand_pose], dim=-2).reshape(-1, 48)
        # transl = torch.zeros(1, 1, 3)
        # v, j = mano_layer(
        #     th_pose_coeffs=th_pose_coeffs,
        #     th_betas=avg_mano_betas,
        #     th_trans=transl,
        # )

        save_dt = {
            "th_global_orient": th_global_orient,
            "th_hand_pose": th_hand_pose,
            "th_betas": th_betas,
            "transl": transl,
        }
        # print(os.path.join(save_dir, f"{name}"))
        with open(os.path.join(save_dir, f"{name}"), "wb") as f:
            pickle.dump(save_dt, f)
        
        bar.update(1)
        i += 1
        

if __name__ == "__main__":
    detection_dir_ls = [
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000050215012/2025-02-18_11-52-40.rgb_split_1.HandDetect",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000619514412/2025-02-18_11-52-40.rgb_split_1.HandDetect",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000623301312/2025-02-18_10-47-00.rgb_split_1.HandDetect",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000756301312/2025-02-18_10-47-00.rgb_split_1.HandDetect",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000757214012/2025-02-18_11-56-12.rgb_split_1.HandDetect",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/001512595012/2025-02-18_11-56-12.rgb_split_1.HandDetect",
    ]
    init_3d_dir = r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/trianglulation_pt3d"

    save_dir = r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/shape_init_registration"
    os.makedirs(save_dir, exist_ok=True)

    TOPK = 3
    THRESH = 3.5
    MIN_NUM = 2

    from lib.camera_info import AZURE_KINECT
    cam_K_ls = []
    for dir_p in detection_dir_ls:
        cam_name = dir_p.split("/")[-2]
        cam_K_ls.append(AZURE_KINECT[cam_name]["1080P"]["INTRINSIC"])
    cam_K_ls = np.array(cam_K_ls)


    from lib.camera_transf import CamTransfRt
    rotquat = np.array([
        [-0.0411, -0.4198, -0.3099,  0.8518],
        [ 0.0203, -0.3070, -0.1679,  0.9351],
        [-0.0314, -0.2741, -0.1811,  0.9437],
        [ 0.0505, -0.2824, -0.2179,  0.9331],
        [ 0.0083, -0.3815, -0.2758,  0.8824]
    ])
    trans = np.array([
        [ 348.5165, -112.9065,  211.7710],
        [ 418.9209,  -51.1630,  112.7252],
        [ 410.1252,  -80.4089,  150.6835],
        [ 364.1458,  -64.8224,   69.5887],
        [ 394.6428, -175.4034,  159.0797]
    ])
    cam_Rt = CamTransfRt(rotquat, trans)

    cam_E_ls = [np.eye(4)]
    for i in range(rotquat.shape[0]):
        cam_E_ls.append(cam_Rt.get_n2m_Rt(0, i+1))
    cam_E_ls = np.array(cam_E_ls)

    init_mano(detection_dir_ls, init_3d_dir, cam_K_ls, cam_E_ls)