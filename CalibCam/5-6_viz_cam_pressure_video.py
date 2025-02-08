import cv2
import numpy as np
import os
import pickle
from tqdm import tqdm
from natsort import natsorted
import matplotlib.pyplot as plt
import av


colorbar = plt.cm.get_cmap("jet")
colorbar = colorbar(np.linspace(0, 1, 256))
colorbar = (colorbar[:, :3] * 255).astype(np.uint8)


def viz_dir_pressure():
    aligned_pressure_time_ls = time_ls.copy()
    aligned_pressure_time_ls = (aligned_pressure_time_ls - rectify_params[1]) / rectify_params[0]

    rgb_files = natsorted(os.listdir(rgb_dir))

    for i, rgb_file in tqdm(enumerate(rgb_files)):
        rgb_file_path = os.path.join(rgb_dir, rgb_file)
        rgb_img = cv2.imread(rgb_file_path)
        rgb_time = i * 1 / 30 * 1000


        pressure_idx = np.argmin(np.abs(aligned_pressure_time_ls - rgb_time))
        pressure_time = aligned_pressure_time_ls[pressure_idx]
        pressure = pressure_ls[pressure_idx]

        pressure_color = 255 - int(min(pressure / 300, 1) * 255)
        pressure_color = colorbar[pressure_color].tolist()
        text_pressure = f"{pressure:.2f}"
        cv2.putText(rgb_img, text_pressure, (1000, 500), cv2.FONT_HERSHEY_SIMPLEX, 1, pressure_color, 2)
        
        if i == 0:
            output_container = av.open(output_path, mode="w")
            output_stream = output_container.add_stream("h264", rate=30)
            output_stream.width = rgb_img.shape[1]
            output_stream.height = rgb_img.shape[0]
            output_stream.pix_fmt = "yuv420p"
            output_stream.options = {"crf": "16"}

        frame = av.VideoFrame.from_ndarray(rgb_img, format="bgr24")
        for packet in output_stream.encode(frame):
            output_container.mux(packet)


    for packet in output_stream.encode(frame):
        output_container.mux(packet)

    output_container.close()




if __name__ == "__main__":


    rgb_dir = r"C:\JunZhou\project\data\device_k4a_0\calib_pressure_2\000050215012\2025-02-07_17-43-15.png"
    pressure_dir = r"C:\JunZhou\project\data\device_pressure_4\calib_pressure_2\pressure_2\2025-02-07_17-43-15.pkl"
    rectify_params_dir = r"C:\JunZhou\project\data\device_k4a_0\calib_pressure_2\000050215012\cam_pressure_rectify_params.pkl"
    output_path = r"C:\JunZhou\project\data\device_k4a_0\calib_pressure_2\000050215012\pressure_viz_video2.mp4"

    with open(pressure_dir, "rb") as f:
        save_data = pickle.load(f)
        time_ls = np.array(save_data["time_ls"])
        pressure_ls = np.array(save_data["pressure_ls"])

    with open(rectify_params_dir, "rb") as f:
        rectify_params = pickle.load(f)
        
    viz_dir_pressure()
    






