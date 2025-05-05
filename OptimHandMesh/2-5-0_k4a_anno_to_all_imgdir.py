import os
import json
import glob
import natsort



if __name__ == "__main__":
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Alex/Alex_grasp"
    split_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, "1-0_split", "*")))

    for split_dir in split_dir_ls:
        cmd = f"python 2-4-0_k4a_anno_to_all.py --split_dir {split_dir}"
        os.system(cmd)
        exit()
        
        