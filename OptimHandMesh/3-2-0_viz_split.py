import os
import glob
import natsort
import numpy as np
import trimesh
import json
import torch
import cv2
from manopth.manolayer import ManoLayer
from lib.render import RGBRenderer
from lib.camera_info import FISHEYE, AZURE_KINECT, REALSENSE, SMART_PHONE
from lib_pressure.pressure2 import viz_pressure_distribution
from lib.viz_img import get_color_ls
from lib.video import imgdir_to_video
import multiprocessing as mp
from zj_utils.L2_pcl.fps import fps_downsample
from zj_utils.L2_pcl.nn import nn_search
from zj_utils.L5_viz.contact_render import ContactRenderer


mano_layer = ManoLayer(
    center_idx=0,
    ncomps=45,
    side='right',
    mano_root="./mano_data/",
    use_pca=False,
    root_rot_mode='axisang',
    joint_rot_mode='axisang',
)
face = mano_layer.th_faces.clone().numpy()

fisheye_dist_coeffs = FISHEYE["INSTA360"]["DISTORTION"]


def calc_pressure_color(pressure, n_color=None):
    pressure = pressure.copy()
    pressure_max = pressure.max()
    pressure = pressure**0.5
    # max_val = np.sort(pressure[pressure>0])[int(len(pressure[pressure>0]) * 0.999)]
    max_val = pressure.max()
    pressure = np.clip(pressure, 0, max_val)
    pressure = pressure.astype(np.int32)

    if n_color is None:
        n_color = int(max_val) + 1

    color_ls = get_color_ls(n_color, colormap="jet")[::-1] * 255
    color_ls = color_ls.astype(np.uint8)

    pressure_color = color_ls[pressure]

    color_bar = color_ls[::-1][:, None].repeat(int(n_color * 0.1), 1)
    color_bar = cv2.resize(color_bar, (10, 300))
    color_bar = np.concatenate([np.ones((300, 10, 3)) * 255, color_bar], axis=1)
    color_bar_bg = np.ones((300, 50, 3)) * 255
    color_bar_bg = cv2.putText(color_bar_bg, f"{int(pressure_max)}", (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0),
                               1)
    color_bar_bg = cv2.putText(color_bar_bg, f"0", (4, 299), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
    color_bar = np.concatenate([color_bar, color_bar_bg], axis=1)

    return pressure_color, color_bar

def get_camera_K(cam_name):

    head, camera_id = cam_name.split("_")
    if head == 'k4a':
        if camera_id in AZURE_KINECT:
            cam_K = AZURE_KINECT[camera_id]["1080P"]["INTRINSIC"]
    elif head == 'realsense':
        if camera_id in REALSENSE:
            cam_K = REALSENSE[camera_id]["1080P"]["INTRINSIC"]

    elif head == 'smartphone':
        if camera_id in SMART_PHONE:
            cam_K = SMART_PHONE[camera_id]["1080P"]["INTRINSIC"]
    elif head == 'fisheye':
        cam_K = FISHEYE["INSTA360"]["INTRINSIC"]
    else:
        raise ValueError(f"Camera {cam_name} not found in AZURE_KINECT, REALSENSE, or SMART_PHONE")

    return cam_K


def load_camera_data(camera_path):
    camera_name = camera_path.split("/")[-1]
    cam_K = get_camera_K(camera_name)

    rgb_p_ls = natsort.natsorted(glob.glob(os.path.join(camera_path, "rgb", "*.jpg")))
    timestamp_ls = np.loadtxt(os.path.join(camera_path, "timestamp.txt"))

    is_k4a = "k4a" in camera_path

    obj_pose_ls = []
    mano_pose_ls = []
    mano_transl_ls = []
    mano_betas_ls = []
    mano_global_orient_ls = []
    mask_ls = []
    for i, rgb_p in enumerate(rgb_p_ls):
        if not is_k4a:
            time_offset_p = rgb_p.replace("rgb", "time_offset_2").replace(".jpg", ".txt")
            time_offset = np.loadtxt(time_offset_p)
            timestamp_ls[i] += time_offset
            pose_HO_p = rgb_p.replace("rgb", "pose_HO").replace(".jpg", ".json")
        else:
            pose_HO_p = rgb_p.replace("rgb", "pose_HO").replace(".jpg", ".json")

        if os.path.exists(pose_HO_p):
            pose_HO = json.load(open(pose_HO_p, "r"))
            obj_pose_ls.append(pose_HO["obj_pose"])
            mano_pose_ls.append(pose_HO["mano_pose"])
            mano_transl_ls.append(pose_HO["mano_transl"])
            mano_betas_ls.append(pose_HO["mano_betas"])
            mano_global_orient_ls.append(pose_HO["mano_global_orient"])
            mask_ls.append(True)
        else:
            mask_ls.append(False)

    mask_ls = np.array(mask_ls)
    rgb_p_ls = np.array(rgb_p_ls)[mask_ls]
    timestamp_ls = np.array(timestamp_ls)[mask_ls]
    obj_pose_ls = np.array(obj_pose_ls)
    mano_pose_ls = np.array(mano_pose_ls)
    mano_transl_ls = np.array(mano_transl_ls)
    mano_betas_ls = np.array(mano_betas_ls)
    mano_global_orient_ls = np.array(mano_global_orient_ls)


    return {
        "rgb_p_ls": rgb_p_ls,
        "timestamp_ls": timestamp_ls,
        "obj_pose_ls": obj_pose_ls,
        "mano_pose_ls": mano_pose_ls,
        "mano_transl_ls": mano_transl_ls,
        "mano_betas_ls": mano_betas_ls,
        "mano_global_orient_ls": mano_global_orient_ls,
        "cam_K": cam_K,
    }



def compute_affine_matrix_from_RST(rotate_deg=0, scale=1.0, translate=(0, 0), order=["rotate", "scale", "translate"]):
    """
    Compute affine transform matrix from rotation (deg), scale, and translation (x, y)
    with arbitrary order of execution.
    
    Parameters
    ----------
    rotate_deg : float
        Rotation angle in degrees (counter-clockwise).
    scale : float or tuple of float
        Uniform or (sx, sy) scale factors.
    translate : tuple of float
        Translation in x and y directions.
    order : list of str
        The order of transformation. Possible values: 'rotate', 'scale', 'translate'.
    
    Returns
    -------
    affine_matrix : ndarray of shape (3, 3)
        Affine transformation matrix in homogeneous coordinates.
    """
    if isinstance(scale, (int, float)) or scale.ndim==0:
        sx = sy = scale
    else:
        sx, sy = scale

    # Rotation matrix (counter-clockwise)
    theta = np.radians(rotate_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    R = np.array([[cos_t, -sin_t, 0],
                  [sin_t,  cos_t, 0],
                  [0,      0,     1]])

    # Scaling matrix
    S = np.array([[sx, 0,  0],
                  [0, sy,  0],
                  [0,  0,  1]])

    # Translation matrix
    tx, ty = translate
    T = np.array([[1, 0, tx],
                  [0, 1, ty],
                  [0, 0, 1]])

    # Compose in given order
    M = np.eye(3)
    for op in order:
        if op == "rotate":
            M = R @ M
        elif op == "scale":
            M = S @ M
        elif op == "translate":
            M = T @ M
        else:
            raise ValueError(f"Unknown operation '{op}' in order list.")

    return M


def inverse_affine_matrix(A: np.ndarray) -> np.ndarray:
    """
    Compute the inverse of a 3x3 affine transformation matrix.
    A: (3, 3) numpy array
    """
    assert A.shape == (3, 3)
    M = A[:2, :2]
    t = A[:2, 2:]
    
    M_inv = np.linalg.inv(M)
    t_inv = -M_inv @ t

    B = np.eye(3)
    B[:2, :2] = M_inv
    B[:2, 2:] = t_inv
    return B



def viz_one_frame(args):
    t, camera_data_dt_ls, obj_vert_ori, obj_face, pressure_time_ls, pressure_color, pcl_ds = args
    viz_img_ls = []

    affine = compute_affine_matrix_from_RST(scale=0.5, order=["scale"])
    affine_inv = inverse_affine_matrix(affine)

    for camera_data_dt in camera_data_dt_ls:
        camera_name = camera_data_dt["rgb_p_ls"][0].split("/")[-3]

        ts = camera_data_dt["timestamp_ls"]
        idx = np.argmin(np.abs(ts - t))
        nn_ts = ts[idx]
        rgb_p = camera_data_dt["rgb_p_ls"][idx]
        obj_pose = camera_data_dt["obj_pose_ls"][idx]
        # mano_pose = torch.from_numpy(camera_data_dt["mano_pose_ls"][idx]).float()[None]
        # mano_transl = torch.from_numpy(camera_data_dt["mano_transl_ls"][idx]).float()[None]
        # mano_betas = torch.from_numpy(camera_data_dt["mano_betas_ls"][idx]).float()[None]
        # mano_global_orient = torch.from_numpy(camera_data_dt["mano_global_orient_ls"][idx]).float()[None]

        # mano_coeffs = torch.cat([mano_global_orient, mano_pose], dim=-1)
        # hand_verts, _ = mano_layer(
        #     mano_coeffs,
        #     mano_betas,
        #     mano_transl,
        # )
        t_hand_verts = camera_data_dt["hand_verts"][idx]
        t_obj_vert = np.einsum("ij,kj->ki", obj_pose[:3, :3], obj_vert_ori) + obj_pose[:3, 3][None]
        t_pcl_ds = np.einsum("ij,kj->ki", obj_pose[:3, :3], pcl_ds) + obj_pose[:3, 3][None]

        h2o_dist, h2o_idx = nn_search(t_hand_verts, t_pcl_ds)
        contact_mask = h2o_dist < 10
        contact_img = ContactRenderer().render_palmar_with_contact(contact_mask)

        blur_rgb_p = rgb_p.replace("rgb", "blurred_rgb")
        if os.path.exists(blur_rgb_p):
            rgb = cv2.imread(blur_rgb_p)
        else:
            rgb = np.zeros((1080, 1920, 3), dtype=np.uint8)

        render_K = affine @ camera_data_dt["cam_K"]
        render = RGBRenderer(
            resolution=(rgb.shape[1]//2, rgb.shape[0]//2),
            intrinsic_matrix=render_K,
        )

        if 'fisheye' not in camera_name:
            render_img, render_depth = render.get_rgb_img_for_meshes(
                vertices_ls=[t_hand_verts, t_obj_vert],
                faces_ls=[face, obj_face],
                color_ls=[np.array([0.2, 0.1, 0.9]), np.array([0.1, 0.9, 0.2])],
            )
        else:
            render_img, render_depth = render.get_rgb_img_for_meshes_with_fisheye(
                vertices_ls=[t_hand_verts, t_obj_vert],
                faces_ls=[face, obj_face],
                color_ls=[np.array([0.2, 0.1, 0.9]), np.array([0.1, 0.9, 0.2])],
                dist_coeffs=fisheye_dist_coeffs,
            )
        render.release()

        render_depth = cv2.warpAffine(render_depth, affine_inv[:2], (rgb.shape[1], rgb.shape[0]))
        render_img = cv2.warpAffine(render_img, affine_inv[:2], (rgb.shape[1], rgb.shape[0]))
        render_mask = render_depth > 0
        rgb[render_mask] = render_img[render_mask]

        if 'smartphone' in camera_name:
            rgb = cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE)

        rgb = cv2.putText(rgb, f"{nn_ts:.4f}", (rgb.shape[1]-400, rgb.shape[0]-100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 8)
        viz_img_ls.append(rgb)

    pressure_idx = np.argmin(np.abs(pressure_time_ls - t))
    t_pressure_color = pressure_color[pressure_idx]
    distrib_img = viz_pressure_distribution(t_pressure_color)
    distrib_img = cv2.resize(distrib_img, (597, 840), interpolation=cv2.INTER_CUBIC)
    contact_img = cv2.resize(contact_img, (840, 840), interpolation=cv2.INTER_CUBIC)

    k4a_cat_img = []
    k4a_cat_img1 = np.concatenate(viz_img_ls[1:4], axis=1)
    k4a_cat_img2 = np.concatenate(viz_img_ls[4:7], axis=1)
    k4a_cat_img = np.concatenate([k4a_cat_img1, k4a_cat_img2], axis=0)
    smartphone_cat_img = np.concatenate(viz_img_ls[-2:], axis=1)
    smartphone_cat_img = cv2.resize(smartphone_cat_img, (1920, 1707), interpolation=cv2.INTER_CUBIC)
    realsense_img = viz_img_ls[7]
    fisheye_img = viz_img_ls[0]
    fisheye_img = cv2.resize(fisheye_img, (1920, 1920), interpolation=cv2.INTER_CUBIC)

    all_img = np.zeros([4080, 5760, 3], dtype=np.uint8)
    all_img[:2160, :] = k4a_cat_img
    all_img[2160:2160+1707:, :1920, :] = smartphone_cat_img
    all_img[2160:2160+1080, 1920:1920*2, :] = realsense_img
    all_img[2160:2160+1920:, 1920*2:1920*3, :] = fisheye_img
    all_img[2160+1080:, 1920:1920+597, :] = distrib_img
    all_img[2160+1080:, 1920+597:1920+597+840, :] = contact_img
    # all_img = cv2.resize(all_img, (all_img.shape[1]//2, all_img.shape[0]//2), interpolation=cv2.INTER_CUBIC)

    save_p = os.path.join(split_dir.replace("1-0_split", "1-1_split_viz"), "final", f"{t:.6f}.jpg")
    os.makedirs(os.path.dirname(save_p), exist_ok=True)
    cv2.imwrite(save_p, all_img)


def viz_split(split_dir, obj_path):
    obj_pcd = trimesh.load(obj_path)
    obj_vert_ori = obj_pcd.vertices * 1000
    obj_face = obj_pcd.faces
    obj_pcd_ds = fps_downsample(obj_vert_ori, 2048)

    camera_path_ls = natsort.natsorted(glob.glob(os.path.join(split_dir, "*")))
    camera_path_ls = [x for x in camera_path_ls if "pressure" not in x]

    camera_data_dt_ls = []
    for i in range(len(camera_path_ls)):
        camera_name = camera_path_ls[i]
        camera_data_dt = load_camera_data(camera_name)
        camera_data_dt_ls.append(camera_data_dt)

    pressure_ls = np.loadtxt(os.path.join(split_dir, "pressure", "pressure.txt"))
    pressure_time_ls = np.loadtxt(os.path.join(split_dir, "pressure", "timestamp.txt"))
    pressure_color, color_bar = calc_pressure_color(pressure_ls)

    
    # for t in camera_data_dt_ls[1]["timestamp_ls"]:
    #     viz_one_frame((t, camera_data_dt_ls, obj_vert_ori, obj_face, pressure_time_ls, pressure_color))

    # mano_pose = torch.from_numpy(camera_data_dt["mano_pose_ls"][idx]).float()[None]
    # mano_transl = torch.from_numpy(camera_data_dt["mano_transl_ls"][idx]).float()[None]
    # mano_betas = torch.from_numpy(camera_data_dt["mano_betas_ls"][idx]).float()[None]
    # mano_global_orient = torch.from_numpy(camera_data_dt["mano_global_orient_ls"][idx]).float()[None]

    for camera_data_dt in camera_data_dt_ls:
        mano_pose = torch.from_numpy(camera_data_dt["mano_pose_ls"]).float()
        mano_transl = torch.from_numpy(camera_data_dt["mano_transl_ls"]).float()
        mano_betas = torch.from_numpy(camera_data_dt["mano_betas_ls"]).float()
        mano_global_orient = torch.from_numpy(camera_data_dt["mano_global_orient_ls"]).float()
        mano_coeffs = torch.cat([mano_global_orient, mano_pose], dim=-1)

        hand_verts, _ = mano_layer(
            mano_coeffs,
            mano_betas,
            mano_transl,
        )
        hand_verts = hand_verts.numpy()
        camera_data_dt["hand_verts"] = hand_verts

    mp_t = camera_data_dt_ls[1]["timestamp_ls"]
    mp_camera_data_dt_ls = [camera_data_dt_ls] * len(mp_t)
    mp_obj_vert_ori = [obj_vert_ori] * len(mp_t)
    mp_obj_face = [obj_face] * len(mp_t)
    mp_pressure_time_ls = [pressure_time_ls] * len(mp_t)
    mp_pressure_color = [pressure_color] * len(mp_t)
    mp_pcl_ds = [obj_pcd_ds] * len(mp_t)

    # viz_one_frame(
    #     (0, camera_data_dt_ls, obj_vert_ori, obj_face, pressure_time_ls, pressure_color, obj_pcd_ds)
    # )
    # exit()

    with mp.Pool(8) as pool:
        pool.map(viz_one_frame, zip(
            mp_t,
            mp_camera_data_dt_ls,
            mp_obj_vert_ori,
            mp_obj_face,
            mp_pressure_time_ls,
            mp_pressure_color,
            mp_pcl_ds,
        ))


    img_dir = os.path.join(split_dir.replace("1-0_split", "1-1_split_viz"), "final")
    video_save_dir = os.path.join(split_dir.replace("1-0_split", "1-1_split_viz"), "final.mp4")
    imgdir_to_video(img_dir, video_save_dir)
    os.system(f"rm -rf {img_dir}")



if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--split_dir", type=str, required=True)
    args = parser.parse_args()

    split_dir = args.split_dir
    obj_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/XElement_3D_Scanner"
    obj_name = split_dir.split("/")[-1]
    obj_name = obj_name.split("_")
    if len(obj_name) == 3:
        obj_name = obj_name[-1]
    else:
        obj_name = obj_name[-2] + '_' + obj_name[-1]
    obj_path = os.path.join(obj_dir, obj_name + "_align.obj")

    viz_split(split_dir, obj_path)