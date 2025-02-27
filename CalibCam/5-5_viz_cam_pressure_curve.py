import pickle
import numpy as np
import matplotlib.pyplot as plt


if __name__ == "__main__":
    cam_data_dir = r"C:\JunZhou\project\data\device_k4a_0\calib_pressure_2\000050215012\cropped_led_pulse.pkl"
    pressure_data_dir = r"C:\JunZhou\project\data\device_pressure_4\calib_pressure_2\pressure_2\2025-02-07_17-43-15.pkl"
    save_dir = r"C:\JunZhou\project\data\device_k4a_0\calib_pressure_2\000050215012\cam_pressure_rectify_params.pkl"

    with open(cam_data_dir, "rb") as f:
        cam_data = pickle.load(f)
    rel_red_ls = np.array(cam_data)
    cam_time_ls = np.arange(len(rel_red_ls)) * 1 / 30 * 1000

    with open(pressure_data_dir, "rb") as f:
        save_data = pickle.load(f)
        pressure_time_ls = np.array(save_data["time_ls"])
        pressure_ls = np.array(save_data["pressure_ls"])

    with open(save_dir, "rb") as f:
        rectify_params = pickle.load(f)

    aligned_led_off_time_ls = cam_time_ls.copy()
    aligned_led_off_time_ls = aligned_led_off_time_ls * rectify_params[0] + rectify_params[1]

    plt.plot(pressure_time_ls, pressure_ls, label="pressure")
    plt.plot(aligned_led_off_time_ls, rel_red_ls, label="aligned_led_off")
    plt.legend()
    plt.show()








