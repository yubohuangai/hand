import numpy as np
import os
import glob
from natsort import natsorted

reorder_idx = [
    36, 35, 30, 29, 33, 34, 27, 28, 31, 32, 26, 25, 12, 11, 10, 9, 8, 7, 6, 5, 24, 22, 20, 18, 23, 21, 19, 17
]
reorder_idx = np.array(reorder_idx) - 1

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--main_dir",
                        type=str,
                        default="/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/subject_10/yi")
    args = parser.parse_args()

    main_dir = args.main_dir

    ext = "pressure.improved.cat.scaled.revised.denoise"
    # pressure_ls = natsorted(glob.glob(os.path.join(main_dir, "pressure", ext)))
    # pressure_ls = [x for x in pressure_ls if x.split(".")[-2].startswith("split")]

    # for pressure_path in pressure_ls:
    #     pressure = np.loadtxt(pressure_path)

    #     pressure_reorder = pressure[:, reorder_idx]

    #     save_path = pressure_path.replace(".txt", ".reorder.txt")
    #     np.savetxt(save_path, pressure_reorder, fmt="%d")

    pressure_path = os.path.join(main_dir, "pressure", ext)
    pressure_t_p_data = np.loadtxt(pressure_path)
    pressure_data = pressure_t_p_data[:, 1:]
    pressure_data = pressure_data[:, reorder_idx]
    # pressure_t_p_data[:, 1:] = pressure_data

    new_pressure_t_p_data = np.concatenate([pressure_t_p_data[:, :1], pressure_data], axis=1)
    print(new_pressure_t_p_data.shape)
    save_path = pressure_path.replace(".denoise", ".denoise.reorder")
    np.savetxt(save_path, new_pressure_t_p_data, fmt="%.3f")
