import os
import glob
import natsort
import numpy as np
import trimesh
import json
import torch
import cv2
import shutil
import tqdm
from manopth.manolayer import ManoLayer
from lib.render import RGBRenderer
from lib.camera_info import FISHEYE, AZURE_KINECT, REALSENSE, SMART_PHONE
from lib_pressure.pressure2 import viz_pressure_distribution
from lib.viz_img import get_color_ls
from lib.video import imgdir_to_video
import multiprocessing as mp
from compact_json import Formatter, EolStyle
from copy import deepcopy
from typing import List, Tuple


def format_and_save_json(dict_data, file_path, num_inline=3):
    formatter = Formatter()
    formatter.indent_spaces = 4
    formatter.max_inline_complexity = num_inline  
    formatter.json_eol_style = EolStyle.LF 
    formatted_json = formatter.serialize(dict_data)

    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(formatted_json)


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
    gravity_ls = []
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
            if "gravity" not in pose_HO.keys():
                print(pose_HO_p)
                mask_ls.append(False)
                continue
            obj_pose_ls.append(pose_HO["obj_pose"])
            mano_pose_ls.append(pose_HO["mano_pose"])
            mano_transl_ls.append(pose_HO["mano_transl"])
            mano_betas_ls.append(pose_HO["mano_betas"])
            mano_global_orient_ls.append(pose_HO["mano_global_orient"])
            gravity_ls.append(pose_HO["gravity"])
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
    gravity_ls = np.array(gravity_ls)

    return {
        "rgb_p_ls": rgb_p_ls,
        "timestamp_ls": timestamp_ls,
        "obj_pose_ls": obj_pose_ls,
        "mano_pose_ls": mano_pose_ls,
        "mano_transl_ls": mano_transl_ls,
        "mano_betas_ls": mano_betas_ls,
        "mano_global_orient_ls": mano_global_orient_ls,
        "gravity_ls": gravity_ls,
        "cam_K": cam_K,
    }


def viz_one_frame(args, ):
    t, camera_data_dt_ls, obj_vert_ori, obj_face, pressure_time_ls, pressure_color = args
    print(t)
    viz_img_ls = []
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

        rgb = cv2.imread(rgb_p)

        render = RGBRenderer(
            resolution=(rgb.shape[1], rgb.shape[0]),
            intrinsic_matrix=camera_data_dt["cam_K"],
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
    all_img[2160+1080:, 2581:2581+597, :] = distrib_img

    save_p = os.path.join(split_dir.replace("1-0_split", "1-1_split_viz"), "final", f"{t:.6f}.jpg")
    os.makedirs(os.path.dirname(save_p), exist_ok=True)
    cv2.imwrite(save_p, all_img)


def format_numpy(numpy_array, float_num=6):
    if numpy_array.ndim == 1:
        return [float(f"{x:.{float_num}f}") for x in numpy_array]
    else:
        return [format_numpy(x, float_num) for x in numpy_array]

def seal_split(split_dir, cam_keep_time_ls, dst_dir):
    camera_path_ls = natsort.natsorted(glob.glob(os.path.join(split_dir, "*")))
    camera_path_ls = [x for x in camera_path_ls if "pressure" not in x]

    camera_data_dt_dt = {}
    for i in range(len(camera_path_ls)):
        camera_name = camera_path_ls[i]
        camera_data_dt = load_camera_data(camera_name)
        camera_name = camera_name.split("/")[-1]
        camera_data_dt_dt[camera_name] = camera_data_dt

    pressure_ls = np.loadtxt(os.path.join(split_dir, "pressure", "pressure.txt"))
    pressure_time_ls = np.loadtxt(os.path.join(split_dir, "pressure", "timestamp.txt"))

    for camera_name in camera_data_dt_dt:
        camera_data_dt = camera_data_dt_dt[camera_name]
        keep_time_durtion = cam_keep_time_ls[camera_name]

        mask = np.zeros(len(camera_data_dt["timestamp_ls"]), dtype=np.bool_)
        for i_keep_time in keep_time_durtion:
            i_mask1 = camera_data_dt["timestamp_ls"] >= i_keep_time[0]
            i_mask_2 =  camera_data_dt["timestamp_ls"] <= i_keep_time[1]
            i_mask = i_mask1 & i_mask_2
            mask = mask | i_mask

        for i in tqdm.tqdm(range(len(camera_data_dt["timestamp_ls"]))):
            if mask[i]:
                rgb_p = camera_data_dt_dt[camera_name]["rgb_p_ls"][i]
                rgb_p = rgb_p.replace("rgb", "blurred_rgb")
                depth_p = rgb_p.replace("blurred_rgb", "depth").replace(".jpg", ".png")
                timestamp = camera_data_dt_dt[camera_name]["timestamp_ls"][i]
                obj_pose = camera_data_dt_dt[camera_name]["obj_pose_ls"][i]
                mano_pose = camera_data_dt_dt[camera_name]["mano_pose_ls"][i]
                mano_transl = camera_data_dt_dt[camera_name]["mano_transl_ls"][i]
                mano_betas = camera_data_dt_dt[camera_name]["mano_betas_ls"][i]
                mano_global_orient = camera_data_dt_dt[camera_name]["mano_global_orient_ls"][i]
                gravity = camera_data_dt_dt[camera_name]["gravity_ls"][i]
                cam_K = camera_data_dt_dt[camera_name]["cam_K"]
                
                pressure_idx = np.argmin(np.abs(pressure_time_ls - timestamp))
                pressure = pressure_ls[pressure_idx]

                save_dt = {
                    "timestamp": float(f"{timestamp:.6f}"),
                    "intrinsic": format_numpy(cam_K),
                    "object_pose": format_numpy(obj_pose),
                    "mano_pose": format_numpy(mano_pose),
                    "mano_transl": format_numpy(mano_transl),
                    "mano_betas": format_numpy(mano_betas),
                    "mano_global_orient": format_numpy(mano_global_orient),
                    "gravity": format_numpy(gravity),
                    "pressure": format_numpy(pressure),
                }

                annotation_save_p = rgb_p.replace("blurred_rgb", "annotation").replace(".jpg", ".json")
                root_dir = os.path.dirname(split_dir)
                annotation_save_n = annotation_save_p.split("/")
                x = annotation_save_n[-4].split("_")
                if len(x) == 3:
                    annotation_save_n[-4] = x[2]
                else:
                    annotation_save_n[-4] = x[2] + "_" + x[3]
                annotation_save_p = "/" + os.path.join(*annotation_save_n)
                
                annotation_save_p = annotation_save_p.replace(root_dir, dst_dir)

                dst_rgb_p = rgb_p.replace(root_dir, dst_dir)
                dst_rgb_n = dst_rgb_p.split("/")
                dst_rgb_n = dst_rgb_n[:-4] + [annotation_save_n[-4]] + dst_rgb_n[-3:]
                dst_rgb_p = "/" + os.path.join(*dst_rgb_n)
                dst_rgb_p = dst_rgb_p.replace("blurred_rgb", "rgb")

                dst_depth_p = dst_rgb_p.replace("rgb", "depth").replace(".jpg", ".png")

                os.makedirs(os.path.dirname(annotation_save_p), exist_ok=True)
                os.makedirs(os.path.dirname(dst_rgb_p), exist_ok=True)

                format_and_save_json(save_dt, annotation_save_p)
                shutil.copy(rgb_p, dst_rgb_p)

                if os.path.exists(depth_p):
                    os.makedirs(os.path.dirname(dst_depth_p), exist_ok=True)
                    shutil.copy(depth_p, dst_depth_p)



def subtract_intervals(keep: List[Tuple[float, float]], remove: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    # 首先将 remove 区间排序
    remove.sort()
    
    result = []
    for start, end in keep:
        temp = [(start, end)]
        for r_start, r_end in remove:
            new_temp = []
            for k_start, k_end in temp:
                # 三种情况：无交集、完全包含、部分交集
                if r_end <= k_start or r_start >= k_end:
                    # 无交集
                    new_temp.append((k_start, k_end))
                else:
                    # 有交集
                    if r_start > k_start:
                        new_temp.append((k_start, min(r_start, k_end)))
                    if r_end < k_end:
                        new_temp.append((max(r_end, k_start), k_end))
            temp = new_temp
        result.extend(temp)
    
    # 可选：将结果排序并合并重叠区间（如果可能）
    result.sort()
    merged = []
    for interval in result:
        if not merged or merged[-1][1] < interval[0]:
            merged.append(interval)
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], interval[1]))
    
    return merged




if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--split_dir", type=str, required=True)
    parser.add_argument("--keep_time_ls", type=str, required=True)
    parser.add_argument("--remove_time_dt", type=str, required=True)
    parser.add_argument("--dst_dir", type=str, required=True)
    args = parser.parse_args()

    keep_time_ls = eval(args.keep_time_ls)
    remove_time_dt = eval(args.remove_time_dt)

    cam_keep_time_ls = {
        "fisheye_INSTA360": [],
        "k4a_000050215012": [],
        "k4a_000619514412": [],
        "k4a_000623301312": [],
        "k4a_000756301312": [],
        "k4a_000757214012": [],
        "k4a_001512595012": [],
        "realsense_817412070379": [],
        "smartphone_MI14PRO": [],
        "smartphone_REDMI40S": [],
    }
    for k, v in cam_keep_time_ls.items():
        cam_keep_time_ls[k] = keep_time_ls
        if k in remove_time_dt:
            if len(remove_time_dt[k]) == 0:
                continue
            k_keep_time = subtract_intervals(keep_time_ls, remove_time_dt[k])
            cam_keep_time_ls[k] = k_keep_time

    for k, v in cam_keep_time_ls.items():
        print(k, v)

    split_dir = args.split_dir
    dst_dir = args.dst_dir
    seal_split(split_dir, cam_keep_time_ls, dst_dir)