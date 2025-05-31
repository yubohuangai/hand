import os
import glob
import natsort
import cv2
import numpy as np
import shutil


def draw_grid_with_coordinates_using_cv2(img):
    height, width = img.shape[:2]
    for i in range(0, height, 100):
        cv2.line(img, (0, i), (width, i), (0, 0, 255), 1)
    for i in range(0, width, 100):
        cv2.line(img, (i, 0), (i, height), (0, 0, 255), 1)

    for i in range(0, height, 100):
        for j in range(0, width, 100):
            cv2.putText(img, f"{j}", (j, i), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)
            cv2.putText(img, f"{i}", (j, i + 25), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)

    return img


def get_idx_frames(img_dir_ls, save_dir='./', idx=0):
    img_dir_ls = natsort.natsorted(glob.glob(os.path.join(img_dir_ls, '*')))
    img_dir_ls = [x for x in img_dir_ls if os.path.isdir(x)]

    img_cat_ls = []
    for img_dir in img_dir_ls:
        if 'fisheye' in img_dir or 'pressure' in img_dir:
            continue
        img_dir = os.path.join(img_dir, 'rgb')
        img_p = natsort.natsorted(glob.glob(os.path.join(img_dir, '*.jpg')))[idx]
        dst_p = img_p.replace(main_dir, dst_dir)
        os.makedirs(os.path.dirname(dst_p), exist_ok=True)
        shutil.copy(img_p, dst_p)


if __name__ == "__main__":
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Alex/Alex_grasp"
    dst_dir = "./tmp_1st_frames"

    os.system(f"rm -rf {dst_dir}")

    split_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, '1-0_split', '*')))
    for i, split_dir in enumerate(split_dir_ls):
        print(split_dir)
        get_idx_frames(split_dir, idx=0)
