import cv2
import numpy as np
import os
import natsort
import pickle
import tqdm
import matplotlib.pyplot as plt
import glob
from brokenaxes import brokenaxes
from lib.camera_info import AZURE_KINECT


def detect_LED_pulse(rgb_dir, save_dir, timestamp_ls):
    rgb_files = natsort.natsorted(os.listdir(rgb_dir))

    # init_red_mean_ls, init_red_std_ls = [], []
    # for i in range(30):
    #     i += 30
    #     rgb_path = os.path.join(rgb_dir, rgb_files[i])
    #     img = cv2.imread(rgb_path)

    #     red_red_i = np.mean(img[:, :, 2])
    #     red_std_i = np.std(img[:, :, 2])
    #     init_red_mean_ls.append(red_red_i)
    #     init_red_std_ls.append(red_std_i)

    # init_red_mean = np.array(init_red_mean_ls).mean()
    # init_red_std = np.array(init_red_std_ls).std()

    # print(f"init_red_mean: {init_red_mean:.2f}, init_red_std: {init_red_std:.2f}")

    red_ls = []
    for i, rgb_file in tqdm.tqdm(enumerate(rgb_files)):
        rgb_path = os.path.join(rgb_dir, rgb_file)
        img = cv2.imread(rgb_path)

        idx = int(os.path.basename(rgb_path).split(".")[0])
        red_i = np.mean(img[:, :, 2])

        red_ls.append([idx, red_i])

    red_ls = np.array(red_ls)
    time_ls = timestamp_ls[red_ls[:, 0].astype(np.int32)]

    idx = np.arange(len(time_ls))
    nearset_idx = np.arange(-30, 31, 1)[None]
    nearset_idx = idx[:, None] + nearset_idx
    nearset_idx = np.clip(nearset_idx, 0, len(time_ls) - 1)

    nearset_red_ls = red_ls[nearset_idx, 1]
    nearset_mean_red = np.mean(nearset_red_ls, axis=1)
    nearset_std_red = np.std(nearset_red_ls, axis=1)

    red_ls[:, 1] = (red_ls[:, 1] - nearset_mean_red) / nearset_std_red

    red_ls[:, 0] = time_ls
    # plt.plot(time_ls, red_ls[:, 1])

    mid_point = (time_ls[0] + time_ls[-1]) / 2
    first_perid = mid_point - time_ls
    first_perid = time_ls[first_perid > 0][-1]
    second_perid = time_ls - mid_point
    second_perid = time_ls[second_perid > 0][0]

    bax = brokenaxes(xlims=((time_ls[0], first_perid), (second_perid, time_ls[-1])))
    bax.plot(time_ls, red_ls[:, 1])
    plt.show()
    plt.savefig('tmp.jpg')

    with open(save_dir, "wb") as f:
        pickle.dump(red_ls, f)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--main_dir",
        type=str,
        default="/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-1_subject_3/Arden/Arden")
    args = parser.parse_args()

    cam_name = "k4a_000619514412"
    # main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Jun"
    main_dir = args.main_dir
    cropped_led_dir = glob.glob(os.path.join(main_dir, f"{cam_name}/*.cropped_led"))[0]
    cam_name = "k4a_000050215012"
    timestamp_dir = glob.glob(os.path.join(main_dir, f"{cam_name}/*.timestamp.sync.revised"))[0]
    timestamp_ls = np.loadtxt(timestamp_dir)

    save_dir = cropped_led_dir + "_pulse.pkl"

    os.makedirs(os.path.dirname(save_dir), exist_ok=True)
    detect_LED_pulse(cropped_led_dir, save_dir, timestamp_ls)
