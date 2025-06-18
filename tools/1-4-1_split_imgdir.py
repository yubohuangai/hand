import os
import shutil
from tqdm import tqdm
from natsort import natsorted
import glob
import natsort
import multiprocessing as mp
import numpy as np


def split_imgdir(imgdir, split_dt, main_timestamp, cam_timestamp, is_rm_origin=True):
    for split_dt_name, split_id in split_dt.items():
        print(split_dt_name, imgdir)
        if split_id is None:
            continue

        split_start, split_end = split_id
        sep = imgdir.split('/')

        if '.rgb' in imgdir:
            mod = 'rgb'
        elif '.depth' in imgdir:
            mod = 'depth'
        else:
            raise ValueError(f'Unknown image type: {imgdir}')

        split_img_dir = '/' + os.path.join(*sep[:-2], '1-0_split', f'{split_dt_name}', sep[-2], mod)

        if os.path.exists(split_img_dir):
            os.system(f'rm -rf {split_img_dir}')
        os.makedirs(split_img_dir, exist_ok=True)

        split_start_ts = main_timestamp[split_start]
        split_end_ts = main_timestamp[split_end]

        mask = (cam_timestamp >= split_start_ts) & (cam_timestamp <= split_end_ts)

        img_ls = glob.glob(os.path.join(imgdir, '*.png')) + glob.glob(os.path.join(imgdir, '*.jpg'))
        img_ls = natsort.natsorted(img_ls)
        for i, m in enumerate(mask):
            if m:
                src_p = img_ls[i]
                name = os.path.basename(src_p)
                dst_p = os.path.join(split_img_dir, name)
                shutil.copy(src_p, dst_p)

        split_timestamp = cam_timestamp[mask]
        np.savetxt(os.path.join(os.path.dirname(split_img_dir), 'timestamp.txt'), split_timestamp, fmt='%.3f')

    if is_rm_origin:
        shutil.rmtree(imgdir)


if __name__ == "__main__":
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-1_subject_3/Arden/Arden"
    k4a_for_timestamp = "k4a_000050215012"

    os.system(f"rm -rf /home/jzhou32/Data/1-0_split")
    os.system(f"mkdir -p /home/jzhou32/Data/1-0_split")
    os.system(f'ln -s /home/jzhou32/Data/1-0_split {main_dir}')

    k4a_img_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"k4a*/*.rgb.sync.undistort")))
    k4a_depth_img_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"k4a*/*.depth_aligned.sync.undistort")))
    fisheye_img_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"fisheye*/*.rgb")))
    realsense_img_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"realsense*/*.rgb")))
    realsense_depth_img_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"realsense*/*.depth")))
    smartphone_img_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"smartphone*/*.rgb.undistort")))
    img_dir_ls = k4a_img_dir_ls + k4a_depth_img_dir_ls + fisheye_img_dir_ls + realsense_img_dir_ls + realsense_depth_img_dir_ls + smartphone_img_dir_ls

    for img_dir in img_dir_ls:
        print(img_dir)
    print('total: ', len(img_dir_ls))

    if len(img_dir_ls) == 0:
        raise ValueError(f'No image found in {main_dir}')

    split_dt = {  
        'split_0_cylinder_1': [5077, 7505], # dove
        'split_1_cylinder_3': [7719, 9535 ], # salt
        'split_2_cylinder_4': [9799, 11774], # hot chocolate
        'split_3_juice': [20559, 21585],
        'split_4_tenderflake': [14465, 16533],
        'split_5_mustard': [12453, 14146], # 
        'split_6_shampool': [16885, 19372],
        "split_7_tablesalt": [25563, 27731], # 22821
        "split_8_cheezit": [28142, 30503], 
        "split_9_drill": [33905, 35444],
        "split_10_hungryjack": [31132,33464], #[33098, 33464]
        "split_11_tide": [35912, 37785],
    }
    for k, v in split_dt.items():  ##########
        split_dt[k] = [v[0], v[1]]
    is_rm_origin = False

    split_dt_ls = [split_dt] * len(img_dir_ls)
    is_rm_origin_ls = [is_rm_origin] * len(img_dir_ls)

    main_timestamp_path = os.path.join(main_dir, k4a_for_timestamp, '*.timestamp.sync.revised')
    main_timestamp_ls = glob.glob(main_timestamp_path)[0]
    main_timestamp = np.loadtxt(main_timestamp_ls)
    main_timestamp_ls = [main_timestamp] * len(img_dir_ls)

    cam_timestamp_ls = []
    for img_dir in img_dir_ls:
        if 'k4a' in img_dir:
            cam_timestamp_ls.append(main_timestamp)
        elif 'fisheye' in img_dir:
            tsp = img_dir.replace(".rgb", ".timestamp.revised")
            ts = np.loadtxt(tsp)
            cam_timestamp_ls.append(ts)
        elif 'realsense' in img_dir:
            tsp = img_dir.replace(".rgb", ".timestamp.revised").replace(".depth", ".timestamp.revised")
            ts = np.loadtxt(tsp)
            cam_timestamp_ls.append(ts)
        elif 'smartphone' in img_dir:
            tsp = img_dir.replace(".rgb.undistort", ".timestamp.revised")
            ts = np.loadtxt(tsp)
            cam_timestamp_ls.append(ts)

    with mp.Pool(processes=len(img_dir_ls)) as pool:
        pool.starmap(split_imgdir, zip(img_dir_ls, split_dt_ls, main_timestamp_ls, cam_timestamp_ls, is_rm_origin_ls))

    # split_imgdir(img_dir_ls[0], split_dt, main_timestamp, cam_timestamp_ls[0], is_rm_origin)
