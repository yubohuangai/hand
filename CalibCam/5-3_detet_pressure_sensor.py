import os
import numpy as np
import matplotlib.pyplot as plt
import pickle
import tqdm


def detect_pressure_sensor(pressure_dir, save_dir, pressure_ind=0):
    with open(pressure_dir, "r") as f:
        pressure_data_ls = f.readlines()
    
    time_ls, pressure_ls = [], []
    for i, line in enumerate(pressure_data_ls):
        pressure_data = eval(line)
        time = int(pressure_data[0])
        pressure = int(pressure_data[pressure_ind+1])
        time_ls.append(time)
        pressure_ls.append(pressure)

    plt.plot(time_ls, pressure_ls)
    plt.show()

    save_data = {
        "time_ls": time_ls,
        "pressure_ls": pressure_ls
    }
    with open(save_dir, "wb") as f:
        pickle.dump(save_data, f)


if __name__ == "__main__":
    pressure_dir = r"C:\JunZhou\project\data\device_pressure_4\calib_pressure_2\pressure_2\2025-02-07_17-43-15.txt"

    save_dir = r"C:\JunZhou\project\data\device_pressure_4\calib_pressure_2\pressure_2\2025-02-07_17-43-15.pkl"

    os.makedirs(os.path.dirname(save_dir), exist_ok=True)
    detect_pressure_sensor(pressure_dir, save_dir, pressure_ind=0)



