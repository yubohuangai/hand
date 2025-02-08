import cv2
import numpy as np
import os
import natsort
import pickle
import tqdm
import matplotlib.pyplot as plt

from lib.camera_info import AZURE_KINECT


def detect_LED_pulse(rgb_dir, save_dir):
    rgb_files = natsort.natsorted(os.listdir(rgb_dir))

    init_red_mean_ls, init_red_std_ls = [], []
    for i in range(30):
        i += 30
        rgb_path = os.path.join(rgb_dir, rgb_files[i])
        img = cv2.imread(rgb_path)

        red_red_i = np.mean(img[:, :, 2])
        red_std_i = np.std(img[:, :, 2])
        init_red_mean_ls.append(red_red_i)
        init_red_std_ls.append(red_std_i)

    init_red_mean = np.array(init_red_mean_ls).mean()
    init_red_std = np.array(init_red_std_ls).std()


    print(f"init_red_mean: {init_red_mean:.2f}, init_red_std: {init_red_std:.2f}")

    rel_red_ls = []
    for i, rgb_file in tqdm.tqdm(enumerate(rgb_files)):
        rgb_path = os.path.join(rgb_dir, rgb_file)
        img = cv2.imread(rgb_path)
        red_red_i = np.mean(img[:, :, 2])

        rel_red_i = (red_red_i - init_red_mean) / init_red_std
        rel_red_ls.append(rel_red_i)

    plt.plot(rel_red_ls)
    plt.show()

    with open(save_dir, "wb") as f:
        pickle.dump(rel_red_ls, f)


if __name__ == "__main__":

    rgb_dir = r"C:\JunZhou\project\data\device_k4a_0\calib_pressure_2\000050215012\cropped_led"
    save_dir = r"C:\JunZhou\project\data\device_k4a_0\calib_pressure_2\000050215012\cropped_led_pulse.pkl"

    os.makedirs(os.path.dirname(save_dir), exist_ok=True)
    detect_LED_pulse(rgb_dir, save_dir)

