import os
import glob
import natsort
import numpy as np
import trimesh

def viz_split(split_dir, obj_path):
    obj_pcd = trimesh.load(obj_path)
    camera_name_ls = natsort.natsorted(os.listdir(split_dir))
    camera_name_ls = [x for x in camera_name_ls if "pressure" not in x]

    for i in range(len(camera_name_ls)):
        ...





if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--split_dir", type=str, required=True)
    parser.add_argument("--obj_path", type=str, required=True)
    args = parser.parse_args()

    split_dir = args.split_dir
    print(split_dir)
