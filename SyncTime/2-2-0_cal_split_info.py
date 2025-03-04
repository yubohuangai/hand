import os
import glob
import natsort
import numpy as np
from collections import OrderedDict
import shutil
from natsort import natsorted


from lib_timesync.qrcode_dict import QRCODE_DICT


def get_split_info(qrcode_ls, check_frames=10, iterval_frames=30):
    split_info = []
    for i, t in enumerate(qrcode_ls):
        if i < check_frames or i > len(qrcode_ls) - check_frames:
            continue

        if t in QRCODE_DICT:
            before_ls = qrcode_ls[i-check_frames:i]
            after_ls = qrcode_ls[i+1:i+check_frames*2+1]
            if np.all(before_ls == t) and np.all(after_ls != t):
                flag = True
            else:
                flag = False

            if flag:
                split_info.append([i, QRCODE_DICT[t]])

    split_info.insert(2, [1000, 'sync_camera1'])
    split_info.pop(-1)
    split_info.pop(-1)
    split_info.append([5166, 'split_1'])
    split_info.append([6743, 'split_2'])
    split_info.append([9312, 'sync_camera2'])

    split_frame_ls = []
    for i in range(len(split_info)):
        if split_info[i][1] == "stop":
            continue

        split_i_start = split_info[i][0] + iterval_frames

        if i == len(split_info) - 1:
            split_i_end = len(qrcode_ls)
        else:
            split_i_end = split_info[i+1][0] - iterval_frames
        assert split_i_start < split_i_end
        split_frame_ls.append([split_info[i][1], split_i_start, split_i_end])

    return split_frame_ls


def split_imgdir(img_dir_ls, imgdir, split_name, split_start, split_end, is_rm_origin=True):
    split_img_dir = imgdir + f'.{split_name}'

    shutil.rmtree(split_img_dir, ignore_errors=True)
    os.makedirs(split_img_dir, exist_ok=True)
    
    print(os.path.join(imgdir, img_dir), os.path.join(split_img_dir, img_dir))
    # for img_dir in img_dir_ls[split_start:split_end]:
    #     shutil.move(os.path.join(imgdir, img_dir), os.path.join(split_img_dir, img_dir))

    # if is_rm_origin:
    #     shutil.rmtree(imgdir)


def split(split_info, img_dir):
    img_dir_ls = natsort.natsorted(glob.glob(os.path.join(img_dir, 'k4a_*')))
    for info in split_info:
        split_name = info[0]
        split_i_start = info[1]
        split_i_end = info[2]

        split_imgdir(img_dir_ls, img_dir, split_name, split_i_start, split_i_end)


if __name__ == "__main__":
    img_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/HOI-P/k4a_000050215012/2025-02-28_13-41-44.rgb.sync.undistort"
    root_dir = os.path.dirname(os.path.dirname(img_dir))
    qrcode_dir = f"{img_dir}.qrcode"
    

    with open(qrcode_dir, "r") as f:
        qrcode_ls = f.readlines()
    qrcode_ls = [l.strip() for l in qrcode_ls]
    qrcode_ls = np.array(qrcode_ls)




    split_frame_ls = get_split_info(qrcode_ls)
    print(split_frame_ls)
    # split(split_frame_ls, root_dir)
