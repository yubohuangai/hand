from lib.viz_img import colorize_depth

import cv2



path = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/HandObject/000050215012/2025-02-21_17-06-34.depth_aligned.sync.undistort.split_0/001400.png"

img = cv2.imread(path, -1)

img = colorize_depth(img, depth_min=400, depth_max=900)

cv2.imwrite('tmp.jpg', img)