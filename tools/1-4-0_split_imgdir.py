import os
import shutil
from tqdm import tqdm
from natsort import natsorted
import glob
import natsort
import multiprocessing as mp


def split_imgdir(imgdir, split_dt, is_rm_origin=True):
    for split_dt_name, split_id in split_dt.items():
        if split_id is None:
            continue

        split_start, split_end = split_id
        split_img_dir = imgdir + f'.{split_dt_name}'
        if os.path.exists(split_img_dir):
            os.system(f'rm -rf {split_img_dir}')
        os.makedirs(split_img_dir, exist_ok=True)
        for i in range(split_start, split_end+1):
            if os.path.exists(os.path.join(imgdir, f"{i:06d}.png")):
                name = f"{i:06d}.png"
            elif os.path.exists(os.path.join(imgdir, f"{i:06d}.jpg")):
                name = f"{i:06d}.jpg"
            else:
                continue
            src_p = os.path.join(imgdir, name)
            dst_p = os.path.join(split_img_dir, name)
            # shutil.move(src_p, dst_p)
            shutil.copy(src_p, dst_p)

    if is_rm_origin:
        shutil.rmtree(imgdir)


if __name__ == "__main__":
    ext = '.depth_aligned.sync.undistort'
    # ext = '.rgb.sync.undistort'
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-4-1_all_device_2"
    img_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"*/*{ext}")))
    if ext == '.rgb.sync.undistort':
        fisheye_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"fisheye*/*.rgb.sync")))[0]
        img_dir_ls.append(fisheye_dir_ls)
        realsense_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"realsense*/*.rgb.sync")))[0]
        img_dir_ls.append(realsense_dir_ls)
        smartphone_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"smartphone*/*.rgb.sync")))[0]
        img_dir_ls.append(smartphone_dir_ls)

    print(img_dir_ls)

    if len(img_dir_ls) == 0:
        raise ValueError(f'No image found in {main_dir}')

    split_dt = {
        'split_0_cheezit': [3403, 5007],
        'split_1_drill': [5325, 7578],
        'split_2_bottle': [8277, 9722],
        'split_3_keyboard': [10017, 10809],
    }
    is_rm_origin = False


    split_dt_ls = [split_dt] * len(img_dir_ls)
    is_rm_origin_ls = [is_rm_origin] * len(img_dir_ls)

    with mp.Pool(processes=len(img_dir_ls)) as pool:
        pool.starmap(split_imgdir, zip(img_dir_ls, split_dt_ls, is_rm_origin_ls))

    # split_imgdir(img_dir_ls[0], split_dt, is_rm_origin)