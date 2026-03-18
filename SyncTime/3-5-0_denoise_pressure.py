import pandas as pd
import numpy as np
import os


def fill_abnormal_zeros(data, min_normal_duration=3):
    s = pd.Series(data)

    # 标记连续0的区间
    is_zero = (s == 0)
    zero_blocks = (is_zero.diff() != 0).cumsum()

    # 计算每个连续0区间的长度
    zero_lengths = s.groupby(zero_blocks).transform('size') * is_zero

    # 标记异常0（短于阈值）
    abnormal_zeros = (zero_lengths > 0) & (zero_lengths < min_normal_duration)
    s_clean = s.mask(abnormal_zeros, np.nan)

    # 线性插值 + 边缘填充
    s_filled = s_clean.interpolate(method='linear').fillna(method='ffill').fillna(method='bfill')

    # 持续小于2的0，设置为0
    s_filled = s_filled.mask(s_filled < 2, 0)

    # 大于5000的值，设置为0
    s_filled = s_filled.mask(s_filled > 5000, 0)
    return np.array(s_filled.tolist())


# 示例测试
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--main_dir",
                        type=str,
                        default="/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/subject_10/yi")
    args = parser.parse_args()

    main_dir = args.main_dir

    # main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Jun"
    pressure_path = os.path.join(main_dir, "pressure/pressure.improved.cat.scaled.revised")
    save_path = pressure_path.replace(".improved.cat.scaled.revised", ".improved.cat.scaled.revised.denoise")
    pressure_t_p_data = np.loadtxt(pressure_path)
    pressure_data = pressure_t_p_data[:, 1:]
    pressure_time_ls = pressure_t_p_data[:, 0]

    for i in range(pressure_data.shape[1]):
        pressure_data[:, i] = fill_abnormal_zeros(pressure_data[:, i], 5)

    pressure_t_p_data[:, 1:] = pressure_data
    np.savetxt(save_path, pressure_t_p_data, fmt='%.3f')
    # complex_data = [
    #     0, 0, 0,          # 正常0（持续3）
    #     2, 0, 0,           # 异常0（持续2）
    #     5, 0, 0, 0, 0,    # 正常0（持续4）
    #     8, 0,              # 异常0（持续1）
    #     9
    # ]

    # print("原始数据:", complex_data)
    # print("处理后:", fill_abnormal_zeros(complex_data, 3))
