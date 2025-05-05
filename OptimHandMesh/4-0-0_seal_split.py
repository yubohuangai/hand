import os
import glob
import natsort
import numpy as np
import json


def seal_split(split_dir, camera_ls, time_ls):
    pressure_p = os.path.join(split_dir, "pressure", "pressure_fixed.txt")
    pressure_time_p = os.path.join(split_dir, "pressure", "timestamp.txt")
    pressure = np.loadtxt(pressure_p)
    pressure_time = np.loadtxt(pressure_time_p)

    for camera in camera_ls:
        rgb_p_ls = natsort.natsorted(glob.glob(os.path.join(split_dir, camera, "rgb", "*.jpg")))
        timestamp_p = os.path.join(split_dir, camera, "timestamp.txt")
        timestamp = np.loadtxt(timestamp_p)

        time_mask = np.zeros(timestamp.shape[0], dtype=np.bool_)
        for t in time_ls:
            mask = np.logical_and(timestamp >= t[0], timestamp <= t[1])
            time_mask = np.logical_or(time_mask, mask)

        for i, rgb_p in enumerate(rgb_p_ls):
            i_time_mask = time_mask[i]

            # check if camera extrinsic path exists
            extrinsic_p = rgb_p.replace("rgb", "cam_extrinsic").replace(".jpg", ".txt")
            if not os.path.exists(extrinsic_p):
                i_extr_mask = False
            else:
                i_extr_mask = True

            # check if annotation path exists
            anno_p = rgb_p.replace("rgb", "pose_HO_wo_rt").replace(".jpg", ".json")
            if not os.path.exists(anno_p):
                i_anno_mask = False
            else:
                i_anno_mask = True

            # if all conditions are met, copy rgb, timestamp, extrinsic, annotation, pressure and depth (if exists)

            if i_time_mask and i_extr_mask and i_anno_mask:

                dst_rgb_p = rgb_p.replace("1-0_split", "2-0_seal")
                os.makedirs(os.path.dirname(dst_rgb_p), exist_ok=True)
                os.system(f"cp {rgb_p} {dst_rgb_p}")

                i_time = timestamp[i]

                i_nearest_pressure_time = np.argmin(np.abs(pressure_time - i_time))
                i_nearest_pressure = pressure[i_nearest_pressure_time].astype(np.int32)

                extrinsic = np.loadtxt(extrinsic_p)

                anno = json.load(open(anno_p))
                anno["timestamp"] = i_time
                anno["cam_extrinsic"] = extrinsic.tolist()
                anno["pressure"] = i_nearest_pressure.tolist()

                dst_anno_p = anno_p.replace("1-0_split", "2-0_seal").replace("pose_HO_wo_rt", "annotation")
                os.makedirs(os.path.dirname(dst_anno_p), exist_ok=True)
                json.dump(anno, open(dst_anno_p, "w"), indent=4)

                depth_p = rgb_p.replace("rgb", "depth").replace(".jpg", ".png")
                if os.path.exists(depth_p):
                    dst_depth_p = depth_p.replace("1-0_split", "2-0_seal")
                    os.makedirs(os.path.dirname(dst_depth_p), exist_ok=True)
                    os.system(f"cp {depth_p} {dst_depth_p}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--split_dir", type=str, default="")
    parser.add_argument("--camera_ls", type=str, default="[]")
    parser.add_argument("--time_ls", type=str, default="[]")
    args = parser.parse_args()

    split_dir = args.split_dir
    camera_ls = eval(args.camera_ls)
    camera_ls = camera_ls + [
        "k4a_000050215012",
        "k4a_000619514412",
        "k4a_000623301312",
        "k4a_000756301312",
        "k4a_000757214012",
        "k4a_001512595012",
    ]
    time_ls = np.array(eval(args.time_ls))
    if time_ls.ndim == 1:
        time_ls = time_ls.reshape(1, -1)

    seal_split(split_dir, camera_ls, time_ls)
