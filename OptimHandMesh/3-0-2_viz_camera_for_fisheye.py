import os
import glob
import natsort
import cv2
import numpy as np
import threading
import time
import json
import trimesh
import torch
import multiprocessing as mp
import matplotlib.pyplot as plt

from manopth.manolayer import ManoLayer
from lib.viz_img import get_color_ls, draw_kpt2d
from lib_pressure.pressure2 import batch_vert_to_pressure_anchor, viz_pressure_distribution
from lib.camera_info import FISHEYE, AZURE_KINECT, REALSENSE, SMART_PHONE
from lib.render import RGBRenderer
from lib.video import imgdir_to_video
from lib.fisheye_utils import fisheye_project_points_np

mano_layer = ManoLayer(
    center_idx=0,
    ncomps=45,
    side='right',
    mano_root="./mano_data/",
    use_pca=False,
    root_rot_mode='axisang',
    joint_rot_mode='axisang',
)


def render_one_frame(args, ):
    i, rgb_p, cam_K, dist_coeffs, hand_verts, \
        hand_face, obj_vert, obj_face, \
        hand_anchors_2d, anchor_color_ls, color_bar, timestamp = args

    img = cv2.imread(rgb_p) // 2
    render = RGBRenderer(
        resolution=(img.shape[1], img.shape[0]),
        intrinsic_matrix=cam_K,
    )
    # render_img, render_depth = render.get_rgb_img_for_meshes(
    #     vertices_ls=[hand_verts, obj_vert],
    #     faces_ls=[hand_face, obj_face],
    #     color_ls=[np.array([0.2, 0.1, 0.9]), np.array([0.1, 0.9, 0.2])],
    # )

    render_img, render_depth = render.get_rgb_img_for_meshes_with_fisheye(
        vertices_ls=[hand_verts, obj_vert],
        faces_ls=[hand_face, obj_face],
        color_ls=[np.array([0.2, 0.1, 0.9]), np.array([0.1, 0.9, 0.2])],
        dist_coeffs=dist_coeffs,
    )
    render.release()

    render_mask = render_depth > 0
    img[render_mask] = render_img[render_mask]
    # for j in range(hand_anchors_2d.shape[0]):
    #     img = cv2.circle(img, (hand_anchors_2d[j, 0], hand_anchors_2d[j, 1]), 4, [125, 125, 125], 1)
    #     img = cv2.circle(img, (hand_anchors_2d[j, 0], hand_anchors_2d[j, 1]), 3, anchor_color_ls[j].tolist(), -1)

    distrib_img = viz_pressure_distribution(anchor_color_ls)
    distrib_img = cv2.resize(distrib_img, (distrib_img.shape[1] // 4, distrib_img.shape[0] // 4))
    h, w = distrib_img.shape[:2]

    scale = h / color_bar.shape[0]
    w_scale = int(color_bar.shape[1] * scale)
    color_bar = cv2.resize(color_bar, (w_scale, h))
    distrib_img = np.concatenate([distrib_img, color_bar], axis=1)

    img[-distrib_img.shape[0]:, -distrib_img.shape[1]:] = distrib_img

    img = img.copy()
    cv2.putText(img, f"{timestamp}", (100, img.shape[0] - 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2)

    # joint_2d = fisheye_project_points_np(hand_verts, cam_K, dist_coeffs)
    # img = draw_kpt2d(img, joint_2d,color=(0, 0, 255), size=5)

    # obj_2d = fisheye_project_points_np(obj_vert, cam_K, dist_coeffs)
    # img = draw_kpt2d(img, obj_2d[::4], color=(0, 255, 0), size=1)

    save_p = rgb_p.replace("1-0_split", "1-1_split_viz").replace("rgb", "all")
    os.makedirs(os.path.dirname(save_p), exist_ok=True)
    cv2.imwrite(save_p, img)
    print(i, end='\r')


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
        if camera_id in FISHEYE:
            cam_K = FISHEYE[camera_id]["INTRINSIC"]
            dist_coeffs = FISHEYE[camera_id]["DISTORTION"]
    else:
        raise ValueError(f"Camera {cam_name} not found in AZURE_KINECT, REALSENSE, or SMART_PHONE")

    return cam_K, dist_coeffs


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

    # cv2.imwrite("tmp.jpg", color_ls)
    # exit()
    return pressure_color, color_bar


def main(cam_dir, obj_path):
    all_rgb_p_ls = natsort.natsorted(glob.glob(os.path.join(cam_dir, "rgb", "*.jpg")))

    annotation_dir = os.path.join(cam_dir, "pose_HO")
    annotation_p_ls = natsort.natsorted(glob.glob(os.path.join(annotation_dir, "*.json")))

    timestamp_p = os.path.join(cam_dir, "timestamp.txt")
    timestamp = np.loadtxt(timestamp_p)
    pressure_p = os.path.join(os.path.dirname(cam_dir), "pressure", "pressure.txt")
    pressure = np.loadtxt(pressure_p)
    pressure_t = os.path.join(os.path.dirname(cam_dir), "pressure", "timestamp.txt")
    pressure_t = np.loadtxt(pressure_t)
    nearset_idx = np.argmin(np.abs(timestamp[:, None] - pressure_t[None]), axis=-1)
    pressure = pressure[nearset_idx]
    # anchor_color_ls, color_bar = calc_pressure_color(pressure, n_color=None)

    cam_K, dist_coeffs = get_camera_K(os.path.basename(cam_dir))

    rgb_p_ls = []
    obj_pose_ls = []
    mano_global_orient_ls = []
    mano_pose_ls = []
    mano_transl_ls = []
    mano_betas_ls = []

    pressure_nn_ls = []
    timestamp_nn_ls = []
    for annotation_p in annotation_p_ls:
        rgb_p = annotation_p.replace("pose_HO", "rgb").replace(".json", ".jpg")
        rgb_idx = all_rgb_p_ls.index(rgb_p)
        pressure_nn_ls.append(pressure[rgb_idx])
        timestamp_nn_ls.append(timestamp[rgb_idx])
        rgb_p_ls.append(rgb_p)
        anno_dt = json.load(open(annotation_p, "r"))

        # pose_obj_path = annotation_p.replace("annotation", "pose_obj_global").replace(".json", ".txt")
        # obj_pose = np.loadtxt(pose_obj_path)
        # obj_pose_ls.append(obj_pose)

        obj_pose_ls.append(anno_dt["obj_pose"])
        mano_global_orient_ls.append(anno_dt["mano_global_orient"])
        mano_pose_ls.append(anno_dt["mano_pose"])
        mano_transl_ls.append(anno_dt["mano_transl"])
        mano_betas_ls.append(anno_dt["mano_betas"])

    rgb_p_ls = np.array(rgb_p_ls)
    obj_pose_ls = np.array(obj_pose_ls)
    mano_global_orient_ls = np.array(mano_global_orient_ls)
    mano_pose_ls = np.array(mano_pose_ls)
    mano_transl_ls = np.array(mano_transl_ls)
    mano_betas_ls = np.array(mano_betas_ls)
    pressure_nn_ls = np.array(pressure_nn_ls)
    timestamp_nn_ls = np.array(timestamp_nn_ls)

    print(pressure_nn_ls.shape)
    anchor_color_ls, color_bar = calc_pressure_color(pressure_nn_ls, n_color=None)

    obj_pcd = trimesh.load(obj_path)
    obj_vert_ori = obj_pcd.vertices * 1000
    obj_face = obj_pcd.faces

    mano_global_orient_ls_pth = torch.from_numpy(mano_global_orient_ls).float()
    mano_pose_ls_pth = torch.from_numpy(mano_pose_ls).float()
    mano_transl_ls_pth = torch.from_numpy(mano_transl_ls).float()
    mano_betas_ls_pth = torch.from_numpy(mano_betas_ls).float()

    mano_coeffs = torch.cat([mano_global_orient_ls_pth, mano_pose_ls_pth], dim=-1)

    hand_verts, _ = mano_layer(
        mano_coeffs,
        mano_betas_ls_pth,
        mano_transl_ls_pth,
    )
    hand_verts = hand_verts.numpy()
    hand_face = mano_layer.th_faces.clone().numpy()
    hand_face = hand_face[None].repeat(hand_verts.shape[0], axis=0)
    hand_anchors, _ = batch_vert_to_pressure_anchor(hand_verts)
    hand_anchors_2d = np.einsum("ij,fnj->fni", cam_K, hand_anchors)
    hand_anchors_2d = hand_anchors_2d[:, :, :2] / hand_anchors_2d[:, :, 2:3]
    hand_anchors_2d = hand_anchors_2d.astype(np.int32)

    obj_vert = np.einsum("fij,kj->fki", obj_pose_ls[:, :3, :3], obj_vert_ori) + obj_pose_ls[:, :3, 3][:, None, :]
    obj_face = obj_face[None].repeat(obj_vert.shape[0], axis=0)

    cam_K = cam_K[None].repeat(hand_anchors_2d.shape[0], axis=0)
    dist_coeffs = dist_coeffs[None].repeat(hand_anchors_2d.shape[0], axis=0)

    idx_ls = np.arange(hand_anchors_2d.shape[0])
    # for i in idx_ls:
    #     # if i != 700:
    #     if i != 0:
    #         continue
    #     print(i)
    #     render_one_frame((
    #         i,
    #         rgb_p_ls[i],
    #         cam_K[i],
    #         dist_coeffs[i],
    #         hand_verts[i],
    #         hand_face[i],
    #         obj_vert[i],
    #         obj_face[i],
    #         hand_anchors_2d[i],
    #         anchor_color_ls[i],
    #         color_bar,
    #         timestamp_nn_ls[i],
    #     ))

    # exit()

    with mp.Pool(mp.cpu_count()) as pool:
        pool.map(
            render_one_frame,
            zip(
                idx_ls,
                rgb_p_ls,
                cam_K,
                dist_coeffs,
                hand_verts,
                hand_face,
                obj_vert,
                obj_face,
                hand_anchors_2d,
                anchor_color_ls,
                [color_bar] * len(idx_ls),
                timestamp_nn_ls,
            ))

    img_dir = os.path.dirname(rgb_p_ls[0]).replace("1-0_split", "1-1_split_viz").replace("rgb", "all")
    video_save_dir = os.path.join(cam_dir, "all_viz.mp4").replace("1-0_split", "1-1_split_viz")
    imgdir_to_video(img_dir, video_save_dir)
    os.system(f"rm -rf {img_dir}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cam_dir", type=str, default="")
    args = parser.parse_args()

    cam_dir = args.cam_dir
    obj_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/XElement_3D_Scanner"
    obj_name = cam_dir.split("/")[-2]
    obj_name = obj_name.split("_")
    if len(obj_name) == 3:
        obj_name = obj_name[-1]
    else:
        obj_name = obj_name[-2] + '_' + obj_name[-1]
    obj_path = os.path.join(obj_dir, obj_name + "_align.obj")

    main(cam_dir, obj_path)
