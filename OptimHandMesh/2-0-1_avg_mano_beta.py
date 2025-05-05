import json
import os
import glob
import numpy as np
import argparse
from natsort import natsorted
import tqdm

def avg_mano_beta(wilor_dir_ls):
    betas_ls = []
    for wilor_p in tqdm.tqdm(wilor_dir_ls):
        mmpose_p = wilor_p.replace("wilor2", "mmpose")

        wilor_data = json.load(open(wilor_p))
        mmpose_data = json.load(open(mmpose_p))

        score = np.array(mmpose_data["scores"])
        betas = np.array(wilor_data["mano_betas"])
        valid_mask = score > 0.4

        if valid_mask.sum() > 15:
            betas_ls.append(betas)

    betas_ls = np.array(betas_ls)
    avg_betas = betas_ls.mean(axis=0)
    print("mean betas: ", avg_betas)
    print("std betas: ", betas_ls.std(axis=0))
    print(betas_ls.shape)

    save_p = os.path.join(main_dir, "2-1_global_data", "mano_betas.txt")
    os.makedirs(os.path.dirname(save_p), exist_ok=True)
    np.savetxt(save_p, avg_betas)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--main_dir", type=str, default="")
    args = parser.parse_args()

    main_dir = args.main_dir
    wilor_dir_ls =glob.glob(os.path.join(main_dir, "1-0_split", "*", "*", "wilor2", "*.json"))

    print(len(wilor_dir_ls))
    avg_mano_beta(wilor_dir_ls)


    
    

    