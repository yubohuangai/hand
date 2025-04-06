import numpy as np
import os
import glob
from natsort import natsorted
np.set_printoptions(linewidth=1000)


def denoise_start_end(pressure):
    start_vals = pressure[0]
    
    for j in range(pressure.shape[1]):
        if start_vals[j] != 0:
            mask_j = np.zeros(pressure.shape[0], dtype=np.bool)
            for i in range(pressure.shape[0]):
                if pressure[i, j] == start_vals[j]:
                    mask_j[i] = True
                else:
                    break
            pressure[mask_j, j] = 0
    
    end_vals = pressure[-1]
    for j in range(pressure.shape[1]):
        if end_vals[j] != 0:
            mask_j = np.zeros(pressure.shape[0], dtype=np.bool)
            i_ls = list(range(pressure.shape[0]))
            i_ls.reverse()
            for i in i_ls:
                if pressure[i, j] == end_vals[j]:
                    mask_j[i] = True
                else:
                    break
            pressure[mask_j, j] = 0

    return pressure

if __name__ == "__main__":
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/4-0_Jun"

    ext = "pressure_sync.denoise.split_*.reorder.txt"
    pressure_ls = natsorted(glob.glob(os.path.join(main_dir, "pressure", ext)))

    for pressure_path in pressure_ls:
        pressure = np.loadtxt(pressure_path)
        pressure_denoise = denoise_start_end(pressure)
        save_path = pressure_path.replace(".txt", ".denoise.txt")
        np.savetxt(save_path, pressure_denoise, fmt="%d")