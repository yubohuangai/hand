import os
import shutil
from tqdm import tqdm
from natsort import natsorted
import multiprocessing as mp


def split_imgdir(imgdir, split_id_ls, is_rm_origin=True):
    img_dir_ls = natsorted(os.listdir(imgdir))
    for i, split_id in enumerate(split_id_ls):
        split_img_dir = imgdir + f'_split_{i}'

        shutil.rmtree(split_img_dir, ignore_errors=True)
        os.makedirs(split_img_dir, exist_ok=True)
        
        for img_dir in img_dir_ls[split_id[0]:split_id[1]]:
            shutil.move(os.path.join(imgdir, img_dir), os.path.join(split_img_dir, img_dir))

    if is_rm_origin:
        shutil.rmtree(imgdir)


if __name__ == "__main__":
    imgdir_ls = [
        r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000050215012/2025-02-15_10-18-14.png",
        r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000619514412/2025-02-15_10-18-14.png",
        r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000623301312/2025-02-15_09-12-37.png",
        r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000756301312/2025-02-15_09-12-37.png",
        r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000757214012/2025-02-15_10-21-47.png",
        r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/001512595012/2025-02-15_10-21-47.png",
    ]
    # imgdir_ls = [
    #     r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000050215012/2025-02-15_10-18-14.depth",
    #     r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000619514412/2025-02-15_10-18-14.depth",
    #     r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000623301312/2025-02-15_09-12-37.depth",
    #     r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000756301312/2025-02-15_09-12-37.depth",
    #     r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000757214012/2025-02-15_10-21-47.depth",
    #     r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/001512595012/2025-02-15_10-21-47.depth",
    # ]

    split_id_ls = [
        [750, 5000],
        [5541, 6260],
    ]
    is_rm_origin = True


    split_id_ls = [split_id_ls] * len(imgdir_ls)
    is_rm_origin = [is_rm_origin] * len(imgdir_ls)

    with mp.Pool(processes=len(imgdir_ls)) as pool:
        pool.starmap(split_imgdir, zip(imgdir_ls, split_id_ls, is_rm_origin))
