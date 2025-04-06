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
import trimesh
import matplotlib.pyplot as plt
import av
from matplotlib import colormaps
np.set_printoptions(linewidth=1000)

from lib.mano_warper import MANO
from lib.viz_pcl import visualize_3d_data, visualize_mesh
from lib.avg_rot import average_quaternion_torch, average_quaternion_batch
from lib.render import RGBRenderer
from lib.camera_info import AZURE_KINECT
from lib_pressure.pressure import mano_to_pressure_anchor


color_cm = colormaps["Wistia"](np.linspace(0, 1, 100)) * 255
color_cm = color_cm[:, :3][:, ::-1].astype(np.uint8)


mano_layer = ManoLayer(
    center_idx=0,
    ncomps=45,
    side='right',
    mano_root="/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/4_MyProjects/HandPressure/HandForceCollection/OptimHandMesh/mano_data",
    use_pca=False,
    root_rot_mode='axisang',
    joint_rot_mode='axisang',
)
H_f = mano_layer.th_faces.clone().detach().cpu().numpy()


def viz_HOP_one(data):
    H_v, H_j, O_v, O_b, O_f, img_name, k4a_dir, cam_E_ls, cam_K_ls, P_normal_ls, save_dir = data
    img_merge_ls = []

    P_a = mano_to_pressure_anchor(H_v)
    P_a_ls = np.einsum("bij,vj->bvi", cam_E_ls[:, :3, :3], P_a) + cam_E_ls[:, :3, 3][:, None, :]
    H_v_i_ls = np.einsum("bij,vj->bvi", cam_E_ls[:, :3, :3], H_v) + cam_E_ls[:, :3, 3][:, None, :]
    O_v_i_ls = np.einsum("bij,vj->bvi", cam_E_ls[:, :3, :3], O_v) + cam_E_ls[:, :3, 3][:, None, :]
    for i in range(len(k4a_dir)):
        img_p = os.path.join(k4a_dir[i], img_name) + ".jpg"
        img = cv2.imread(img_p)

        render = RGBRenderer(
            resolution=(img.shape[1], img.shape[0]),
            intrinsic_matrix=cam_K_ls[i],
        )
        rendered_img, depth = render.get_rgb_img_for_meshes(
            vertices_ls=[H_v_i_ls[i], O_v_i_ls[i]],
            faces_ls=[H_f, O_f],
            color_ls=[np.array([0.2, 0.1, 0.9]), np.array([0.1, 0.9, 0.2])],
        )
        render.release()

        img_merge = img.copy()
        mask = depth > 0
        img_merge[mask] = img_merge[mask] * 0.5 + rendered_img[mask] * 0.5

        P_a_i = P_a_ls[i]
        P_a_i_proj = np.einsum("ij,vj->vi", cam_K_ls[i], P_a_i)
        P_a_i_proj = P_a_i_proj[:, :2] / P_a_i_proj[:, 2:3]
        P_a_i_proj = P_a_i_proj.astype(np.int32)
        for j, pt2d in enumerate(P_a_i_proj):
            w = P_normal_ls[j]

            dummy = np.zeros_like(img_merge)
            # dummy_color = color_cm[int(P_normal_ls[j] * 100)].astype(np.uint8)
            # dummy_color = color_cm[-1]
            dummy_color = (np.array([255, 0, 0]) * w + np.array([200, 200, 200]) * (1 - w)).astype(np.uint8)
            dummy = cv2.circle(dummy, tuple(pt2d), 10, dummy_color.tolist(), -1)
            circle_color = np.array([255, 255, 255]) * 0.5
            img_merge = cv2.circle(img_merge, tuple(pt2d), 10, circle_color.astype(np.uint8).tolist(), 1)
            mask = dummy[:, :, 0] > 0
            img_merge[mask] = ((img_merge[mask] * 0.3) + (dummy[mask] * 0.7)).astype(np.uint8)

        img_merge_ls.append(img_merge)

    img_merge = np.concatenate(img_merge_ls, axis=1)
    img_split = np.split(img_merge, 2, axis=1)
    img_split = np.concatenate(img_split, axis=0)
    cv2.imwrite(os.path.join(save_dir, f"{img_name}.jpg"), img_split)


def imgdir_to_mp4(img_dir, save_p):
    img_ls = natsorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    if len(img_ls) == 0:
        print(f"No images found in {img_dir}")
        return

    for i, img_p in enumerate(img_ls):
        img = cv2.imread(img_p)

        if i == 0:
            height, width = img.shape[:2]
            container = av.open(save_p, mode='w')
            stream = container.add_stream('mpeg4', rate=30)
            stream.width = width
            stream.height = height
            stream.pix_fmt = 'yuv420p'

        frame = av.VideoFrame.from_ndarray(img, format="bgr24")
        packet = stream.encode(frame)
        container.mux(packet)

    for frame in stream.encode():
        container.mux(frame)
    container.close()

    os.system(f"rm -rf {img_dir}")
    print(f"Saved video to {save_p}")

def viz_HOP(H_mano_dir, O_pose_dir, obj_mesh_init, k4a_dir, cam_E_ls, cam_K_ls, P_dir, save_dir):
    O_v_init = np.array(obj_mesh_init.vertices) * 1000
    O_f = np.array(obj_mesh_init.faces)
    obj_mesh_min_max = np.array([
        O_v_init.min(axis=0),
        O_v_init.max(axis=0),
    ])
    O_b_init_link_ls = [[] for i in range(4)]
    for i in range(2):
        for j in range(2):
            for k in range(2):
                O_b_init_link_ls[0].append([obj_mesh_min_max[i, 0], obj_mesh_min_max[j, 1], obj_mesh_min_max[k, 2]])
                O_b_init_link_ls[1].append([obj_mesh_min_max[1-i, 0], obj_mesh_min_max[j, 1], obj_mesh_min_max[k, 2]])
                O_b_init_link_ls[2].append([obj_mesh_min_max[i, 0], obj_mesh_min_max[1-j, 1], obj_mesh_min_max[k, 2]])
                O_b_init_link_ls[3].append([obj_mesh_min_max[i, 0], obj_mesh_min_max[j, 1], obj_mesh_min_max[1-k, 2]])
    O_b_init_link_ls = np.array(O_b_init_link_ls)

    img_name_ls = natsorted(glob.glob(os.path.join(k4a_dir[0], "*.jpg")))
    P_data = np.loadtxt(P_dir)

    H_mano_betas_ls = []
    H_mano_pose_ls = []
    H_mano_global_orient_ls = []
    H_mano_transl_ls = []
    O_pose_ls = []
    valid_img_name_ls = []
    P_ls = []
    for i, img_name in enumerate(img_name_ls):
        name = os.path.splitext(os.path.basename(img_name))[0]

        H_mano_p = os.path.join(H_mano_dir, f"{name}.pkl")
        O_pose_p = os.path.join(O_pose_dir, f"{name}.txt")

        if not os.path.exists(H_mano_p):
            print(f"No H_mano_p found for {img_name}")
            continue

        if not os.path.exists(O_pose_p):
            print(f"No O_pose_p found for {img_name}")
            continue

        with open(H_mano_p, "rb") as f:
            H_mano = pickle.load(f)
            
        H_mano_betas_ls.append(torch.from_numpy(H_mano["betas"]).float().to(device))
        H_mano_pose_ls.append(torch.from_numpy(H_mano["pose"]).float().to(device))
        H_mano_global_orient_ls.append(torch.from_numpy(H_mano["global_orient"]).float().to(device))
        H_mano_transl_ls.append(torch.from_numpy(H_mano["transl"]).float().to(device))

        O_pose = np.loadtxt(O_pose_p)
        O_pose_ls.append(O_pose)
        valid_img_name_ls.append(name)
        P_ls.append(P_data[i])

    if len(valid_img_name_ls) != 0:
        H_mano_betas = torch.stack(H_mano_betas_ls, dim=0).to(device)
        H_mano_pose = torch.stack(H_mano_pose_ls, dim=0).to(device)
        H_mano_global_orient = torch.stack(H_mano_global_orient_ls, dim=0).to(device)
        H_mano_transl = torch.stack(H_mano_transl_ls, dim=0).to(device)

        H_v, H_j = mano_layer(
            th_pose_coeffs=torch.cat([H_mano_global_orient, H_mano_pose], dim=-1),
            th_betas=H_mano_betas,
            th_trans=H_mano_transl,
        )
        H_v = H_v.clone().detach().cpu().numpy()
        H_j = H_j.clone().detach().cpu().numpy()

        O_pose = np.array(O_pose_ls)
        O_v = np.einsum("bij,vj->bvi", O_pose[:, :3, :3], O_v_init) + O_pose[:, :3, 3][:, None, :]
        O_b = np.einsum("bij,lvj->blvi", O_pose[:, :3, :3], O_b_init_link_ls) + O_pose[:, :3, 3][:, None, None, :]

        O_f_ls = [O_f] * len(valid_img_name_ls)
        k4a_dir_ls = [k4a_dir] * len(valid_img_name_ls)
        cam_E_ls_ls = [cam_E_ls] * len(valid_img_name_ls)
        cam_K_ls_ls = [cam_K_ls] * len(valid_img_name_ls)
        save_dir_ls = [save_dir] * len(valid_img_name_ls)

        P_normal_ls = np.array(P_ls)

        P_val = P_normal_ls[P_normal_ls!=0]
        P_val_sorted = np.sort(P_val)
        P_valid = P_val_sorted[int(0.2*len(P_val_sorted)):int(0.8*len(P_val_sorted))]
        P_mean_val = P_valid.mean()
        
        P_normal_ls = P_normal_ls / (P_mean_val*2 + 1e-6)
        P_normal_ls = np.clip(P_normal_ls, 0, 1)
        # P_normal_ls = P_normal_ls ** (0.5)

    # for i in range(len(valid_img_name_ls)):
    #     viz_HOP_one(
    #         (H_v[i], H_j[i], O_v[i], O_b[i], O_f_ls[i], valid_img_name_ls[i], k4a_dir_ls[i], cam_E_ls_ls[i], cam_K_ls_ls[i], P_normal_ls[i], save_dir_ls[i])
    #     )
        with mp.Pool(mp.cpu_count()) as pool:
            pool.map(viz_HOP_one, zip(H_v, H_j, O_v, O_b, O_f_ls, valid_img_name_ls, k4a_dir_ls, cam_E_ls_ls, cam_K_ls_ls, P_normal_ls, save_dir_ls))

    p = mp.Process(target=imgdir_to_mp4, args=(save_dir, save_dir + ".mp4"))
    p.start()
    p.join()

    return p



if __name__ == "__main__":
    mp_ls = []
    for i in range(0, 63):
        ext = f'.rgb.sync.undistort.split_{i}_*'
        main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/4-0_Jun"
        k4a_dir = natsorted(glob.glob(os.path.join(main_dir, f"k4a_*/*{ext}")))
        k4a_dir = [x for x in k4a_dir if x.split('.')[-1].startswith("split")]
        print(i, len(k4a_dir))
        if len(k4a_dir) != 6:
            print(f"len(k4a_dir) != 6 for {ext}")
            continue

        ext = os.path.split(k4a_dir[0])[-1]
        split_ext = "split" + ext.split("split")[-1]
        H_mano_dir = f"{main_dir}/0-0_tmp/hand/{split_ext}.2d3d.triangl.mano.optim"
        O_pose_dir = k4a_dir[0] + ".obj_pose_op"
        P_dir = os.path.join(main_dir, "pressure", "pressure_sync.denoise." + split_ext) + '.reorder.denoise.txt'

        save_dir = f"{main_dir}/0-0_tmp/HOP_viz/{split_ext}"
        os.makedirs(save_dir, exist_ok=True)

        obj_name_ = ext.split('_')
        if "split" in obj_name_[-3]:
            obj_name = obj_name_[-1]
        elif "split" in obj_name_[-4]:
            obj_name = obj_name_[-2] + "_" + obj_name_[-1]
        else:
            raise ValueError(f"Invalid obj name: {obj_name_}")
        
        obj_mesh_init_path = f"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/XElement_3D_Scanner/{obj_name}_align.obj"
        obj_mesh_init = trimesh.load(obj_mesh_init_path)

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
        for dir_p in k4a_dir:
            camera_name = dir_p.split('/')[-2]
            head = camera_name.split('_')[0]
            camera_id = camera_name.split('_')[-1]
            if head == 'k4a':
                if camera_id in AZURE_KINECT:
                    cam_K_ls.append(AZURE_KINECT[camera_id]["1080P"]["INTRINSIC"])
                else:
                    raise ValueError(f"Camera {camera_id} not found in AZURE_KINECT")
        cam_K_ls = np.array(cam_K_ls)
        
        p = viz_HOP(H_mano_dir, O_pose_dir, obj_mesh_init, k4a_dir, cam_E_ls, cam_K_ls, P_dir, save_dir)
        mp_ls.append(p)

    for p in mp_ls:
        p.join()
