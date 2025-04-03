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
        save_p = os.path.join(init_mano_dir, f"{name}")
        os.makedirs(os.path.dirname(save_p), exist_ok=True)
        with open(save_p, "wb") as f:
            pickle.dump(save_dt, f)
        
        bar.update(1)
        i += 1
        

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
        os.makedirs(os.path.dirname(trangl_dir), exist_ok=True)
        os.makedirs(os.path.dirname(init_mano_dir), exist_ok=True)
        os.makedirs(os.path.dirname(op_mano_dir), exist_ok=True)


        TOPK = 2
        THRESH = 3.5
        MIN_NUM = 2

        from lib.camera_info import AZURE_KINECT
        cam_K_ls = []
        for dir_p in detection_dir_ls:
            camera_name = dir_p.split('/')[-2]
            head = camera_name.split('_')[0]
            camera_id = camera_name.split('_')[-1]
            if head == 'k4a':
                if camera_id in AZURE_KINECT:
                    cam_K_ls.append(AZURE_KINECT[camera_id]["1080P"]["INTRINSIC"])
                else:
                    raise ValueError(f"Camera {camera_id} not found in AZURE_KINECT")
        cam_K_ls = np.array(cam_K_ls)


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

        init_mano(detection_dir_ls, trangl_dir, cam_K_ls, cam_E_ls)