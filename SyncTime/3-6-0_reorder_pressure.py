import numpy as np
import os
import glob
from natsort import natsorted

reorder_idx = [
    36, 35, 30, 29, 33, 34, 27, 28, 31, 32, 26, 25,
    12, 11, 10, 9, 8, 7, 6, 5, 
    24, 22, 20, 18, 23, 21, 19, 17
]
reorder_idx = np.array(reorder_idx) - 1

if __name__ == "__main__":
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/4-0_Jun"

    ext = "pressure_sync.denoise.split_*.txt"
    pressure_ls = natsorted(glob.glob(os.path.join(main_dir, "pressure", ext)))
    pressure_ls = [x for x in pressure_ls if x.split(".")[-2].startswith("split")]

    for pressure_path in pressure_ls:
        pressure = np.loadtxt(pressure_path)
        
        pressure_reorder = pressure[:, reorder_idx]

        save_path = pressure_path.replace(".txt", ".reorder.txt")
        np.savetxt(save_path, pressure_reorder, fmt="%d")