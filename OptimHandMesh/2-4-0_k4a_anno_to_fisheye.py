import os
import glob
import natsort
import numpy as np
import json
import torch
from manopth.manolayer import ManoLayer
import pickle
import roma
import tqdm
from lib.avg_rot import average_quaternion_batch


mano_layer = ManoLayer(
    center_idx=0,
    ncomps=45,
    side='right',
    mano_root="./mano_data/",
    use_pca=False,
    root_rot_mode='axisang',
    joint_rot_mode='axisang',
)


def load_camera_data(camera_dir):
    camera_time_path = os.path.join(camera_dir, "timestamp.txt")
    camera_time_ls = np.loadtxt(camera_time_path)

    if 'fisheye' in camera_dir:
        camera_extrinsic_dir = os.path.join(camera_dir, "cam_extrinsic_2")
    else:
        camera_extrinsic_dir = os.path.join(camera_dir, "cam_extrinsic")

    rgb_dir = os.path.join(camera_dir, "rgb")
    rgb_name_ls = natsort.natsorted(glob.glob(os.path.join(rgb_dir, "*.jpg")))
    rgb_ls = []
    camera_extrinsic_ls = []
    for i, rgb_name in enumerate(rgb_name_ls):
        rgb_path = os.path.join(rgb_dir, rgb_name)
        rgb_ls.append(rgb_path)
        if 'fisheye' in camera_dir:
            camera_extrinsic_path = rgb_name.replace("rgb", "cam_extrinsic_2").replace(".jpg", ".txt")
        else:
            camera_extrinsic_path = rgb_name.replace("rgb", "cam_extrinsic").replace(".jpg", ".txt")
        # camera_extrinsic_path = os.path.join(camera_extrinsic_dir, camera_extrinsic_name)

        if 'fisheye' in camera_dir:
            time_offset_p = rgb_name.replace("rgb", "time_offset_2").replace(".jpg", ".txt")
            camera_time_ls[i] = camera_time_ls[i] + np.loadtxt(time_offset_p)

        if os.path.exists(camera_extrinsic_path):
            camera_extrinsic_ls.append(np.loadtxt(camera_extrinsic_path))
        else:
            camera_extrinsic_ls.append(np.eye(4))
    rgb_ls = np.array(rgb_ls)
    camera_extrinsic_ls = np.array(camera_extrinsic_ls)

    dt = {
        "timestamp_ls": camera_time_ls,
        "cam_extrinsic_ls": camera_extrinsic_ls,
        "rgb_ls": rgb_ls,
    }

    return dt


# def load_pose_data(camera_dir):
#     pose_hand_joint_dir = os.path.join(camera_dir, "pose_hand_joint")
#     pose_obj_dir = os.path.join(camera_dir, "pose_obj")
#     rgb_dir = os.path.join(camera_dir, "rgb")
#     rgb_name_ls = natsort.natsorted(glob.glob(os.path.join(rgb_dir, "*.jpg")))

#     pose_obj_ls = []
#     mano_pose_ls = []
#     mano_betas_ls = []
#     mano_transl_ls = []
#     mano_global_orient_ls = []
#     for rgb_name in rgb_name_ls:
#         # pose_obj_name = rgb_name.replace(".jpg", ".txt")
#         # pose_obj_path = os.path.join(pose_obj_dir, pose_obj_name)
#         pose_obj_path = rgb_name.replace("rgb", "pose_obj").replace(".jpg", ".txt")
#         if os.path.exists(pose_obj_path):
#             pose_obj_ls.append(np.loadtxt(pose_obj_path))
#         else:
#             pose_obj_ls.append(np.eye(4))

#         # pose_hand_joint_name = rgb_name.replace(".jpg", ".json")
#         # pose_hand_joint_path = os.path.join(pose_hand_joint_dir, pose_hand_joint_name)
#         pose_hand_joint_path = rgb_name.replace("rgb", "pose_hand_joint").replace(".jpg", ".json")
#         if os.path.exists(pose_hand_joint_path):
#             js_dt = json.load(open(pose_hand_joint_path))
#             mano_pose_ls.append(js_dt["pose"])
#             mano_betas_ls.append(js_dt["betas"])
#             mano_transl_ls.append(js_dt["transl"])
#             mano_global_orient_ls.append(js_dt["global_orient"])
#         else:
#             mano_pose_ls.append(np.zeros(45))
#             mano_betas_ls.append(np.zeros(10))
#             mano_transl_ls.append(np.zeros(3))
#             mano_global_orient_ls.append(np.zeros(3))

#     pose_obj_ls = np.array(pose_obj_ls)
#     mano_pose_ls = np.array(mano_pose_ls)
#     mano_betas_ls = np.array(mano_betas_ls)
#     mano_transl_ls = np.array(mano_transl_ls)
#     mano_global_orient_ls = np.array(mano_global_orient_ls)

#     dt = {
#         "pose_obj_ls": pose_obj_ls,
#         "mano_pose_ls": mano_pose_ls,
#         "mano_betas_ls": mano_betas_ls,
#         "mano_transl_ls": mano_transl_ls,
#         "mano_global_orient_ls": mano_global_orient_ls,
#     }

#     return dt



def load_pose_data(camera_dir):
    # pose_hand_joint_dir = os.path.join(camera_dir, "pose_hand_joint")
    # pose_obj_dir = os.path.join(camera_dir, "pose_obj")
    rgb_dir = os.path.join(camera_dir, "rgb")
    rgb_name_ls = natsort.natsorted(glob.glob(os.path.join(rgb_dir, "*.jpg")))

    pose_obj_ls = []
    mano_pose_ls = []
    mano_betas_ls = []
    mano_transl_ls = []
    mano_global_orient_ls = []
    gravity_ls = []
    for rgb_name in rgb_name_ls:
        # pose_obj_name = rgb_name.replace(".jpg", ".txt")
        # pose_obj_path = os.path.join(pose_obj_dir, pose_obj_name)
        # pose_obj_path = rgb_name.replace("rgb", "pose_obj").replace(".jpg", ".txt")
        # if os.path.exists(pose_obj_path):
        #     pose_obj_ls.append(np.loadtxt(pose_obj_path))
        # else:
        #     pose_obj_ls.append(np.eye(4))

        # pose_hand_joint_name = rgb_name.replace(".jpg", ".json")
        # pose_hand_joint_path = os.path.join(pose_hand_joint_dir, pose_hand_joint_name)
        # pose_hand_joint_path = rgb_name.replace("rgb", "pose_hand_joint").replace(".jpg", ".json")
        pose_joint_path = rgb_name.replace("rgb", "pose_HO").replace(".jpg", ".json")
        if os.path.exists(pose_joint_path):
            js_dt = json.load(open(pose_joint_path))
            mano_pose_ls.append(js_dt["mano_pose"])
            mano_betas_ls.append(js_dt["mano_betas"])
            mano_transl_ls.append(js_dt["mano_transl"])
            mano_global_orient_ls.append(js_dt["mano_global_orient"])
            pose_obj_ls.append(js_dt["obj_pose"])
            gravity_ls.append(js_dt["gravity"])
        else:
            mano_pose_ls.append(np.zeros(45))
            mano_betas_ls.append(np.zeros(10))
            mano_transl_ls.append(np.zeros(3))
            mano_global_orient_ls.append(np.zeros(3))
            pose_obj_ls.append(np.eye(4))
            gravity_ls.append(np.zeros(3))
    pose_obj_ls = np.array(pose_obj_ls)
    mano_pose_ls = np.array(mano_pose_ls)
    mano_betas_ls = np.array(mano_betas_ls)
    mano_transl_ls = np.array(mano_transl_ls)
    mano_global_orient_ls = np.array(mano_global_orient_ls)
    gravity_ls = np.array(gravity_ls)
    dt = {
        "pose_obj_ls": pose_obj_ls,
        "mano_pose_ls": mano_pose_ls,
        "mano_betas_ls": mano_betas_ls,
        "mano_transl_ls": mano_transl_ls,
        "mano_global_orient_ls": mano_global_orient_ls,
        "gravity_ls": gravity_ls,
    }

    return dt


def avg_data_n_times(x, n=2, is_rot=False):
    for _ in range(n):
        # x = avg_valid_data(x, mask=None, window_size=3, is_rot=is_rot)
        x = avg_data_1_time(x, window_size=3, is_rot=is_rot)
    return x

def avg_data_1_time(x, window_size=3, is_rot=False):
    idx_tensor = torch.arange(window_size//2, x.shape[0] - window_size//2, device=x.device)
    idx_tensor2 = torch.arange(-window_size//2, window_size//2+1, device=x.device)
    n = window_size//2
    if is_rot:
        before_x = x[:n]
        after_x = x[-n:]
        r = roma.rotvec_to_unitquat(x)
        idx_tensor = idx_tensor[:, None] + idx_tensor2[None, :]
        mid_r = r[idx_tensor]
        mid_r = average_quaternion_batch(mid_r)
        mid_r = roma.unitquat_to_rotvec(mid_r)
        new_r = torch.cat([before_x, mid_r, after_x], dim=0)
        return new_r
    else:
        before_x = x[:n]
        after_x = x[-n:]
        idx_tensor = idx_tensor[:, None] + idx_tensor2[None, :]
        mid_x = x[idx_tensor]
        mid_x = torch.mean(mid_x, dim=1)
        new_x = torch.cat([before_x, mid_x, after_x], dim=0)
        return new_x



def run(split_dir, base_camera="k4a_000050215012"):

    camera_name_ls = natsort.natsorted(os.listdir(split_dir))
    # camera_name_ls = [x for x in camera_name_ls if "pressure" not in x]
    camera_name_ls = [x for x in camera_name_ls if "fisheye" in x or base_camera in x]
    
    # load camera data
    camera_data_dt = {}
    for camera_name in camera_name_ls:
        camera_dir = os.path.join(split_dir, camera_name)
        dt = load_camera_data(camera_dir)
        
        if camera_name == base_camera:
            dt_pose = load_pose_data(camera_dir)
            dt.update(dt_pose)

        camera_data_dt[camera_name] = dt

    # abandon 1st frame
    second_frame_time = camera_data_dt[base_camera]["timestamp_ls"][1]
    for camera_name in camera_name_ls:
        camera_time_ls = camera_data_dt[camera_name]["timestamp_ls"]
        mask = camera_time_ls >= second_frame_time
        for k, v in camera_data_dt[camera_name].items():
            camera_data_dt[camera_name][k] = v[mask]

    # tranf anno
    base_timestamp = torch.from_numpy(camera_data_dt[base_camera]["timestamp_ls"]).float()
    base_gravity = torch.from_numpy(camera_data_dt[base_camera]["gravity_ls"]).float()
    base_obj_pose = torch.from_numpy(camera_data_dt[base_camera]["pose_obj_ls"]).float()
    base_obj_rotvec = roma.rotmat_to_rotvec(base_obj_pose[:, :3, :3])
    base_obj_transl = base_obj_pose[:, :3, 3]
    base_mano_pose = torch.from_numpy(camera_data_dt[base_camera]["mano_pose_ls"]).float()
    base_mano_transl = torch.from_numpy(camera_data_dt[base_camera]["mano_transl_ls"]).float()
    base_mano_global_orient = torch.from_numpy(camera_data_dt[base_camera]["mano_global_orient_ls"]).float()
    base_mano_betas = torch.from_numpy(camera_data_dt[base_camera]["mano_betas_ls"]).float()
    th_pose_coeffs = torch.cat([base_mano_global_orient, base_mano_pose], dim=1)
    base_mano_global_orient_mat = roma.rotvec_to_rotmat(base_mano_global_orient)
    base_v, base_j = mano_layer(
        th_pose_coeffs=th_pose_coeffs,
        th_betas=base_mano_betas,
        th_trans=base_mano_transl,
    )
    
    for camera_name, camera_dt in camera_data_dt.items():
        if 'k4a' in camera_name:
            # c_cam_extrinsic_ls = torch.from_numpy(camera_dt["cam_extrinsic_ls"]).float()
            # c_base_j = torch.einsum("fij,fkj->fki", c_cam_extrinsic_ls[:, :3, :3], base_j) + c_cam_extrinsic_ls[:, :3, 3][:, None, :]
            # c_obj_pose = torch.einsum("fij,fjk->fik", c_cam_extrinsic_ls, base_obj_pose)
            # c_mano_transl = c_base_j[:, 0] / 1000
            
            # c_mano_global_orient = torch.einsum("fij,fjk->fik", c_cam_extrinsic_ls[:, :3, :3], base_mano_global_orient_mat)
            # c_mano_global_orient = roma.rotmat_to_rotvec(c_mano_global_orient)

            # c_mano_coeffs = torch.cat([c_mano_global_orient, base_mano_pose], dim=1)
            # c_v, c_j = mano_layer(
            #     th_pose_coeffs=c_mano_coeffs,
            #     th_betas=base_mano_betas,
            #     th_trans=c_mano_transl,
            # )
            # c_offset = (c_base_j[:, 0] - c_j[:, 0]) / 1000

            # c_mano_transl = c_mano_transl + c_offset
            # c_v, c_j = mano_layer(
            #     th_pose_coeffs=c_mano_coeffs,
            #     th_betas=base_mano_betas,
            #     th_trans=c_mano_transl,
            # )


            # for i in tqdm.tqdm(range(len(c_obj_pose))):
            #     rgb_path = camera_data_dt[camera_name]["rgb_ls"][i]
            #     save_dt = {
            #         "obj_pose": c_obj_pose[i].numpy().tolist(),
            #         "mano_pose": c_mano_coeffs[i][3:].numpy().tolist(),
            #         "mano_transl": c_mano_transl[i].numpy().tolist(),
            #         "mano_betas": base_mano_betas[i].numpy().tolist(),
            #         "mano_global_orient": c_mano_coeffs[i][:3].numpy().tolist(),
            #     }
            #     save_path = rgb_path.replace("rgb", "annotation").replace(".jpg", ".json")
            #     # for k, v in save_dt.items():
            #     #     print(k, np.array(v).shape)
            #     # print(save_path)
            #     # exit()
            #     os.makedirs(os.path.dirname(save_path), exist_ok=True)
            #     json.dump(save_dt, open(save_path, "w"), indent=4)
            ...
        else:
            c_cam_extrinsic_ls = torch.from_numpy(camera_data_dt[camera_name]["cam_extrinsic_ls"]).float()
            c_timestamp = torch.from_numpy(camera_data_dt[camera_name]["timestamp_ls"]).float()
            c_diff_timestamp = c_timestamp[:, None] - base_timestamp[None]

            c_nn_idx = torch.argmin(torch.abs(c_diff_timestamp), dim=-1)
            c_nn2_idx = torch.argsort(torch.abs(c_diff_timestamp), dim=-1, descending=False)[:, :2]
            c_nn2_idx = torch.sort(c_nn2_idx, dim=-1)[0]
            idx_tensor = torch.arange(c_nn2_idx.shape[0])[:, None].repeat(1, 2)
            c_nn2_time_diff = c_diff_timestamp[idx_tensor, c_nn2_idx]

            weight_a = torch.abs(c_nn2_time_diff[:, 0]) / (torch.abs(c_nn2_time_diff[:, 0]) + torch.abs(c_nn2_time_diff[:, 1]) + 1e-8)
            weight_b = torch.abs(c_nn2_time_diff[:, 1]) / (torch.abs(c_nn2_time_diff[:, 0]) + torch.abs(c_nn2_time_diff[:, 1]) + 1e-8)
            vol = 30
            weight_a = (torch.clamp(weight_a, 0, 1) * vol).to(torch.int32)
            weight_b = vol - weight_a

            pos_mask = c_diff_timestamp >= 0
            c_diff_timestamp_pose = c_diff_timestamp.clone()
            c_diff_timestamp_pose[~pos_mask] = torch.inf
            c_prev_idx = torch.argmin(c_diff_timestamp_pose, dim=-1)

            c_diff_timestamp_neg = c_diff_timestamp.clone()
            c_diff_timestamp_neg[pos_mask] = -torch.inf
            c_next_idx = torch.argmax(c_diff_timestamp_neg, dim=-1)

            c_nearset_idx = torch.stack([c_prev_idx, c_next_idx], dim=-1)

            # c_weight = (c_timestamp - base_timestamp[c_nearset_idx[:, 0]])
            # c_weight = c_weight / (base_timestamp[c_nearset_idx[:, 1]] - base_timestamp[c_nearset_idx[:, 0]]+1e-8)
            # c_weight = 1 - c_weight
            # c_weight = torch.nan_to_num(c_weight, 1, 1, 1)
            # c_weight = torch.clamp(c_weight, 0, 1)

            # base_j_inter = base_j[c_nearset_idx[:, 0]] * c_weight[:, None, None] + base_j[c_nearset_idx[:, 1]] * (1 - c_weight[:, None, None])
            #
            # base_j_inter = base_j[c_nn_idx]
            def cat_nn2(x, nn2_idx, weight_a, weight_b):
                x_inter = []
                for i in range(nn2_idx.shape[0]):
                    i_x_1 = x[nn2_idx[i, 0]]
                    i_x_2 = x[nn2_idx[i, 1]]
                    i_weight_a = weight_a[i]
                    i_weight_b = weight_b[i]
                    i_x_1 = torch.repeat_interleave(i_x_1[None, :], i_weight_a, dim=0)
                    i_x_2 = torch.repeat_interleave(i_x_2[None, :], i_weight_b, dim=0)
                    i_x_inter = torch.cat([i_x_1, i_x_2], dim=0)
                    x_inter.append(i_x_inter)
                return torch.stack(x_inter, dim=0)

            base_j_inter = cat_nn2(base_j, c_nn2_idx, weight_a, weight_b)
            base_j_inter = base_j_inter.mean(dim=1)

            c_base_j = torch.einsum("fij,fkj->fki", c_cam_extrinsic_ls[:, :3, :3], base_j_inter) + c_cam_extrinsic_ls[:, :3, 3][:, None, :]
            c_base_j = avg_data_n_times(c_base_j, n=1, is_rot=False)
            
            # c_obj_pose_inter = base_obj_pose[c_nearset_idx[:, 0]] * c_weight[:, None] + base_obj_pose[c_nearset_idx[:, 1]] * (1 - c_weight[:, None])
            # c_mano_pose_inter = base_mano_pose[c_nearset_idx[:, 0]] * c_weight[:, None] + base_mano_pose[c_nearset_idx[:, 1]] * (1 - c_weight[:, None])
            # c_mano_transl_inter = base_mano_transl[c_nearset_idx[:, 0]] * c_weight[:, None] + base_mano_transl[c_nearset_idx[:, 1]] * (1 - c_weight[:, None])
            # c_mano_global_orient_inter = base_mano_global_orient[c_nearset_idx[:, 0]] * c_weight[:, None] + base_mano_global_orient[c_nearset_idx[:, 1]] * (1 - c_weight[:, None])
            # c_mano_global_orient_inter_mat = roma.rotvec_to_rotmat(c_mano_global_orient_inter)
            #
            c_mano_pose_inter = base_mano_pose[c_nn_idx]
            for i in range(15):
                i1 = i*3
                i2 = i*3+3
                c_mano_pose_inter[:, i1:i2] = avg_data_n_times(c_mano_pose_inter[:, i1:i2], n=1, is_rot=True)

            c_mano_transl_inter = base_mano_transl[c_nn_idx]
            c_mano_transl_inter = avg_data_n_times(c_mano_transl_inter, n=1, is_rot=False)
            c_mano_global_orient_inter = base_mano_global_orient[c_nn_idx]
            c_mano_global_orient_inter = avg_data_n_times(c_mano_global_orient_inter, n=1, is_rot=True)
            c_mano_global_orient_inter_mat = roma.rotvec_to_rotmat(c_mano_global_orient_inter)
            #
            # c_mano_pose_inter = cat_nn2(base_mano_pose, c_nn2_idx, weight_a, weight_b)
            # c_mano_pose_inter = c_mano_pose_inter.reshape(-1, vol, 15, 3).permute(0, 2, 1, 3).reshape(-1, vol, 3)
            # c_mano_pose_inter_q = roma.rotvec_to_unitquat(c_mano_pose_inter)
            # c_mano_pose_inter_q = average_quaternion_batch(c_mano_pose_inter_q)
            # c_mano_pose_inter = roma.unitquat_to_rotvec(c_mano_pose_inter_q)
            # c_mano_pose_inter = c_mano_pose_inter.reshape(-1, 15, 3).reshape(-1, 45)
            # c_mano_transl_inter = cat_nn2(base_mano_transl, c_nn2_idx, weight_a, weight_b)
            # c_mano_transl_inter = c_mano_transl_inter.mean(dim=1)
            # c_mano_global_orient_inter = cat_nn2(base_mano_global_orient, c_nn2_idx, weight_a, weight_b)
            # c_mano_global_orient_inter_q = roma.rotvec_to_unitquat(c_mano_global_orient_inter)
            # c_mano_global_orient_inter_q = average_quaternion_batch(c_mano_global_orient_inter_q)
            # c_mano_global_orient_inter = roma.unitquat_to_rotvec(c_mano_global_orient_inter_q)
            # c_mano_global_orient_inter_mat = roma.rotvec_to_rotmat(c_mano_global_orient_inter)

            # c_obj_rotvec_inter = base_obj_rotvec[c_nearset_idx[:, 0]] * c_weight[:, None] + base_obj_rotvec[c_nearset_idx[:, 1]] * (1 - c_weight[:, None])
            # c_obj_transl_inter = base_obj_transl[c_nearset_idx[:, 0]] * c_weight[:, None] + base_obj_transl[c_nearset_idx[:, 1]] * (1 - c_weight[:, None])
            c_gravity_inter = base_gravity[c_nn_idx]
            c_obj_rotvec_inter = base_obj_rotvec[c_nn_idx]
            c_obj_rotvec_inter = avg_data_n_times(c_obj_rotvec_inter, n=1, is_rot=True)
            c_obj_transl_inter = base_obj_transl[c_nn_idx]
            c_obj_transl_inter = avg_data_n_times(c_obj_transl_inter, n=1, is_rot=False)
            c_obj_pose_inter = roma.rotvec_to_rotmat(c_obj_rotvec_inter)
            c_obj_pose_inter = torch.cat([c_obj_pose_inter, c_obj_transl_inter[:, :, None]], dim=-1)
            fill_tensor = torch.zeros(c_obj_pose_inter.shape[0], 1, 4)
            fill_tensor[:, :, 3] = 1
            c_obj_pose_inter = torch.cat([c_obj_pose_inter, fill_tensor], dim=-2)
            c_obj_pose = torch.einsum("fij,fjk->fik", c_cam_extrinsic_ls, c_obj_pose_inter)

            c_gravity_inter = torch.einsum("fij,fj->fi", c_cam_extrinsic_ls[:, :3, :3], c_gravity_inter)
            c_gravity_inter = avg_data_n_times(c_gravity_inter, n=1, is_rot=False)
            c_gravity_inter = c_gravity_inter / torch.norm(c_gravity_inter, dim=-1, keepdim=True)

            c_mano_global_orient = torch.einsum("fij,fjk->fik", c_cam_extrinsic_ls[:, :3, :3], c_mano_global_orient_inter_mat)
            c_mano_global_orient = roma.rotmat_to_rotvec(c_mano_global_orient)
            c_mano_coeffs = torch.cat([c_mano_global_orient, c_mano_pose_inter], dim=1)

            mano_betas = base_mano_betas[[0]].clone().repeat(c_mano_coeffs.shape[0], 1)
            c_v, c_j = mano_layer(
                th_pose_coeffs=c_mano_coeffs,
                th_betas=mano_betas,
                th_trans=c_mano_transl_inter,
            )

            c_offset = (c_base_j[:, 0] - c_j[:, 0]) / 1000
            c_mano_transl = c_mano_transl_inter + c_offset
            # c_v, c_j = mano_layer(
            #     th_pose_coeffs=c_mano_coeffs,
            #     th_betas=mano_betas,
            #     th_trans=c_mano_transl,
            # )

            for i in tqdm.tqdm(range(len(c_obj_pose))):
                rgb_path = camera_data_dt[camera_name]["rgb_ls"][i]
                save_dt = {
                    "obj_pose": c_obj_pose[i].numpy().tolist(),
                    "mano_pose": c_mano_coeffs[i][3:].numpy().tolist(),
                    "mano_transl": c_mano_transl[i].numpy().tolist(),
                    "mano_betas": mano_betas[i].numpy().tolist(),
                    "mano_global_orient": c_mano_coeffs[i][:3].numpy().tolist(),
                    "gravity": c_gravity_inter[i].numpy().tolist(),
                }

                save_path = rgb_path.replace("rgb", "pose_HO").replace(".jpg", ".json")
                # for k, v in save_dt.items():
                #     print(k, np.array(v).shape)
                # print(save_path)
                # exit()
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                json.dump(save_dt, open(save_path, "w"), indent=4)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--split_dir", type=str, required=True)
    args = parser.parse_args()

    split_dir = args.split_dir
    run(split_dir)