import os
import glob
from natsort import natsorted
import numpy as np

scale_factor_1_ls = [
    1000, # 1
    0, # 2
    0, # 3
    0, # 4
    650, # 5
    700, # 6
    1050, # 7
    780, # 8
    680, # 9
    625, # 10
    420, # 11
    1000, # 12
]

scale_factor_2_ls = [
    0, # 1
    0, # 2
    0, # 3
    0, # 4
    700, # 5
    1450, # 6
    950, # 7
    1120, # 8
    1050, # 9
    650, # 10
    900, # 11
    950, # 12
]

scale_factor_3_ls = [
    850, # 1
    1000, # 2
    710, # 3
    780, # 4
    550, # 5
    600, # 6
    800, # 7
    1200, # 8
    1000, # 9
    1000, # 10
    1100, # 11
    1100, # 12
]

scale_factor_ls = scale_factor_1_ls + scale_factor_2_ls + scale_factor_3_ls

def scale_pressure(pressure_cat):
    for i in range(pressure_cat.shape[1]):
        if i == 0:
            continue
        if scale_factor_ls[i-1] != 0:
            factor = scale_factor_1_ls[0] / scale_factor_ls[i-1]
            pressure_cat[:, i] = pressure_cat[:, i] * factor

    return pressure_cat


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--main_dir", type=str, default="/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-1_subject_3/Arden/Arden")
    args = parser.parse_args()

    main_dir = args.main_dir

    pressure_dir = os.path.join(main_dir, "pressure")
    pressure_cat_path = os.path.join(pressure_dir, "pressure.improved.cat")
    pressure_cat = np.loadtxt(pressure_cat_path)

    pressure_cat_scaled = scale_pressure(pressure_cat)
    np.savetxt(os.path.join(pressure_dir, "pressure.improved.cat.scaled"), pressure_cat_scaled, fmt="%.3f")
