import os
import glob
import cv2
import natsort
import numpy as np
import time


right_hand_landmarks = {
    "T4": (280, 330),      # 1 - 拇指根部 (MCP)
    "T3": (270, 295),       # 2 - 拇指第一节 (IP)
    "T2": (290, 295),      # 3 - 拇指第二节 (DIP)
    "T1": (280, 280),      # 4 - 拇指指尖 (Tip)
    
    "I4": (330, 310),      # 5 - 食指根部 (MCP)
    "I3": (330, 260),      # 6 - 食指第一节 (PIP)
    "I2": (330, 220),      # 7 - 食指第二节 (DIP)
    "I1": (330, 200),      # 8 - 食指指尖 (Tip)
    
    "M4": (360, 310),     # 9 - 中指根部 (MCP)
    "M3": (360, 260),     # 10 - 中指第一节 (PIP)
    "M2": (360, 220),     # 11 - 中指第二节 (DIP)
    "M1": (360, 200),     # 12 - 中指指尖 (Tip)
    
    "R4": (390, 310),       # 13 - 无名指根部 (MCP)
    "R3": (390, 260),       # 14 - 无名指第一节 (PIP)
    "R2": (390, 220),       # 15 - 无名指第二节 (DIP)
    "R1": (390, 200),       # 16 - 无名指指尖 (Tip)
    
    "P4": (420, 310),      # 17 - 小指根部 (MCP)
    "P3": (420, 270),      # 18 - 小指第一节 (PIP)
    "P2": (420, 230),      # 19 - 小指第二节 (DIP)
    "P1": (420, 210),       # 20 - 小指指尖 (Tip)

    "PL5": (415, 360),      # 21 - 手掌
    "PL6": (385, 360),      # 22 - 手掌
    "PL7": (365, 360),      # 23 - 手掌
    "PL8": (335, 360),      # 24 - 手掌

    "PL1": (410, 390),      # 25 - 手掌
    "PL2": (385, 390),      # 26 - 手掌
    "PL3": (365, 390),      # 27 - 手掌
    "PL4": (340, 390),      # 28 - 手掌
}

for k, v in right_hand_landmarks.items():
    right_hand_landmarks[k] = (v[0] - 250, v[1] - 170 + 300)

PRESSURE_IDX = {
    "T1": 25,
    "T2": 26,
    "T3": 32,
    "T4": 31,

    "I1": 9,
    "I2": 10,
    "I3": 11,
    "I4": 12,

    "M1": 5,
    "M2": 6,
    "M3": 7,
    "M4": 8,

    "R1": 18,
    "R2": 20,
    "R3": 22,
    "R4": 24,

    "P1": 17,
    "P2": 19,
    "P3": 21,
    "P4": 23,

    'PL1': 36,
    'PL2': 35,
    'PL3': 30,
    'PL4': 29,

    "PL5": 33,
    "PL6": 34,
    "PL7": 27,
    "PL8": 28,
}

for k, v in PRESSURE_IDX.items():
    PRESSURE_IDX[k] = v - 1


def normalize_pressure(pressure):
    pressure = (pressure - pressure.min(0)) / (pressure.max(0) * 0.1+ 1e-6)
    return pressure


def run(pressure_path, imgdir_path, save_dir):
    pressure_data = np.loadtxt(pressure_path)
    pressure_data = normalize_pressure(pressure_data)
    
    img_ls = glob.glob(os.path.join(imgdir_path, "*.jpg"))
    img_ls = natsort.natsorted(img_ls)

    for i, (img_p, pressure_data) in enumerate(zip(img_ls, pressure_data)):
        img = cv2.imread(img_p)
        for k, v in right_hand_landmarks.items():
            pressure = pressure_data[PRESSURE_IDX[k]]
            v = (v[0] * 2, v[1] * 2)
            color1 = np.array([255, 255, 255])
            color2 = np.array([0, 0, 255])

            a = np.clip(pressure, 0, 1)
            b = 1 - a

            color = color1 * b + color2 * a
            color = np.clip(color, 0, 255)
            color = color.astype(np.uint8)
            
            cv2.circle(img, (int(v[0]), int(v[1])), 10, color.tolist(), -1)

        print(pressure_data)
        save_p = os.path.join(save_dir, os.path.basename(img_p))
        os.makedirs(os.path.dirname(save_p), exist_ok=True)
        cv2.imwrite(save_p, img)


def show_keypoints():
    img = np.zeros((500, 500, 3), dtype=np.uint8)
    for k, v in right_hand_landmarks.items():
        cv2.circle(img, v, 5, (0, 0, 255), -1)
        # cv2.putText(img, k, v, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    cv2.imwrite("keypoints.jpg", img)


if __name__ == "__main__":
    pressure_path = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-4-1_all_device_2/pressure_sync.denoise.split_3_keyboard.txt"
    imgdir_path = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-4-1_all_device_2/k4a_000050215012/2025-03-18_17-31-12.rgb.sync.undistort.split_3_keyboard"
    save_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-4-1_all_device_2/0-0_tmp/pressure/viz/split_3_keyboard"
    run(pressure_path, imgdir_path, save_dir)
    # show_keypoints()