import cv2
import os

rgb_dir = "../../data/rs_calibration/rgb"
rgb_files = os.listdir(rgb_dir)
rgb_files.sort()

for rgb_file in rgb_files:
    rgb_path = os.path.join(rgb_dir, rgb_file)
    rgb = cv2.imread(rgb_path)
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    cv2.imwrite(rgb_path, rgb)
