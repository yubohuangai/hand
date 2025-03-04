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
        os.makedirs(split_img_dir, exist_ok=True)
        for i in range(split_start, split_end+1):
            name = f"{i:06d}.png"
            src_p = os.path.join(imgdir, name)
            if not os.path.exists(src_p):
                continue
            dst_p = os.path.join(split_img_dir, name)
            shutil.move(src_p, dst_p)

    if is_rm_origin:
        shutil.rmtree(imgdir)


if __name__ == "__main__":
    ext = '.depth_aligned.sync.undistort'
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/HOI-P"
    img_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"*/*{ext}")))
    
    if len(img_dir_ls) == 0:
        raise ValueError(f'No image found in {main_dir}')

    split_dt = {
        'split_0_sync_pressure': [2887, 3231],
        'split_1_cheezit': [5357, 6735],
        'split_2_drill': [6736, 8398],
    }
    is_rm_origin = True


    split_dt_ls = [split_dt] * len(img_dir_ls)
    is_rm_origin_ls = [is_rm_origin] * len(img_dir_ls)

    with mp.Pool(processes=len(img_dir_ls)) as pool:
        pool.starmap(split_imgdir, zip(img_dir_ls, split_dt_ls, is_rm_origin_ls))

    # split_imgdir(img_dir_ls[0], split_dt, is_rm_origin)