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


from lib.mano_warper import MANO
from lib.viz_pcl import visualize_3d_data, visualize_mesh
from lib.avg_rot import average_quaternion_torch, average_quaternion_batch
from lib.render import RGBRenderer
from lib.camera_info import AZURE_KINECT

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


def viz_one(data):
    pt3d_p, img_n, vi, ji = data
    with open(pt3d_p, "rb") as f:
        pt3d = pickle.load(f)

    img_ls = []
    for j in range(len(img_dir_ls)):
        img_p = os.path.join(img_dir_ls[j], img_n).replace(".pkl", ".jpg")
        print(img_p)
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
        rendered_img, depth = render.get_rgb_img(vij, H_f)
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
    save_p = os.path.join(viz_check_dir, img_n.replace(".pkl", f".jpg"))
    img = cv2.resize(img, (img.shape[1]//2, img.shape[0]//2))
    cv2.imwrite(save_p, img)


def viz_mano(mano_params_path, init_pt3d_dir, img_dir_ls, cam_E_ls, cam_K_ls):
    img_n_ls = natsorted(os.listdir(init_pt3d_dir))
    pt3d_p_ls = []
    betas_ls = []
    pose_ls = []
    global_orient_ls = []
    transl_ls = []
    for i in range(len(img_n_ls)):
        pt3d_p = os.path.join(init_pt3d_dir, img_n_ls[i])
        pt3d_p_ls.append(pt3d_p)

        op_mano_p = os.path.join(mano_params_path, img_n_ls[i])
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
    with mp.Pool(mp.cpu_count()) as pool:
        pool.map(viz_one, zip(pt3d_p_ls, img_n_ls, v, j))


def viz_HO_mesh_one(data):
    H_v, O_v, O_b, O_f, img_name, k4a_dir, cam_E_ls, cam_K_ls, save_dir = data
    img_merge_ls = []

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

def viz_HO_meshes(H_mano_dir, O_pose_dir, obj_mesh_init, k4a_dir, cam_E_ls, cam_K_ls, save_dir):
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

    
    H_mano_betas_ls = []
    H_mano_pose_ls = []
    H_mano_global_orient_ls = []
    H_mano_transl_ls = []
    O_pose_ls = []
    valid_img_name_ls = []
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
            
        H_mano_betas_ls.append(H_mano["th_betas"])
        H_mano_pose_ls.append(H_mano["th_hand_pose"])
        H_mano_global_orient_ls.append(H_mano["th_global_orient"])
        H_mano_transl_ls.append(H_mano["transl"])

        O_pose = np.loadtxt(O_pose_p)
        O_pose_ls.append(O_pose)
        valid_img_name_ls.append(name)


    print(len(valid_img_name_ls))
    if len(valid_img_name_ls) != 0:
        H_mano_betas = torch.cat(H_mano_betas_ls, dim=0).to(device)
        H_mano_pose = torch.cat(H_mano_pose_ls, dim=0).to(device)
        H_mano_global_orient = torch.cat(H_mano_global_orient_ls, dim=0).to(device)
        H_mano_transl = torch.cat(H_mano_transl_ls, dim=0).to(device)

        H_v, H_j = mano_layer(
            th_pose_coeffs=torch.cat([H_mano_global_orient, H_mano_pose], dim=-1),
            th_betas=H_mano_betas,
            th_trans=H_mano_transl,
        )
        H_v = H_v.clone().detach().cpu().numpy()
        H_j = H_j.clone().detach().cpu().numpy()

        O_pose = np.array(O_pose_ls)
        print(O_pose.shape, O_v_init.shape)
        O_v = np.einsum("bij,vj->bvi", O_pose[:, :3, :3], O_v_init) + O_pose[:, :3, 3][:, None, :]
        O_b = np.einsum("bij,lvj->blvi", O_pose[:, :3, :3], O_b_init_link_ls) + O_pose[:, :3, 3][:, None, None, :]

        O_f_ls = [O_f] * len(valid_img_name_ls)
        k4a_dir_ls = [k4a_dir] * len(valid_img_name_ls)
        cam_E_ls_ls = [cam_E_ls] * len(valid_img_name_ls)
        cam_K_ls_ls = [cam_K_ls] * len(valid_img_name_ls)
        save_dir_ls = [save_dir] * len(valid_img_name_ls)

        with mp.Pool(mp.cpu_count()) as pool:
            pool.map(viz_HO_mesh_one, zip(H_v, O_v, O_b, O_f_ls, valid_img_name_ls, k4a_dir_ls, cam_E_ls_ls, cam_K_ls_ls, save_dir_ls))


    p = mp.Process(target=imgdir_to_mp4, args=(save_dir, save_dir + ".mp4"))
    p.start()

    return p



if __name__ == "__main__":
    mp_ls = []
    for i in range(19, 100):
        ext = f'.rgb.sync.undistort.split_{i}_*'
        main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/4-0_Jun"
        k4a_dir = natsorted(glob.glob(os.path.join(main_dir, f"k4a_*/*{ext}")))
        k4a_dir = [x for x in k4a_dir if x.split('.')[-1].startswith("split")]
        print(i, len(k4a_dir))
        if len(k4a_dir) != 6:
            print(f"len(k4a_dir) != 6 for {ext}")
            continue

        ext = os.path.split(k4a_dir[0])[-1]
        mano_ext = "split" + ext.split("split")[-1]
        H_mano_dir = f"{main_dir}/0-0_tmp/hand/{mano_ext}.WiLoR.triangl.mano"
        O_pose_dir = k4a_dir[0] + ".obj_pose_op"

        save_dir = f"{main_dir}/0-0_tmp/HO_meshes/{mano_ext}"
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
        
        p = viz_HO_meshes(H_mano_dir, O_pose_dir, obj_mesh_init, k4a_dir, cam_E_ls, cam_K_ls, save_dir)
        mp_ls.append(p)

    for p in mp_ls:
        p.join()
