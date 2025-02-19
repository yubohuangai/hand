import cv2
import numpy as np


path = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000050215012/2025-02-18_11-52-40.depth_origin_split_1/sync_005258.png"
# path = "tmp1.png"

img = cv2.imread(path, -1)

img = img.astype(np.float32)
img = img ** ( 1/ 5)
img = img / img.max() * 255
img = img.astype(np.uint8)

cv2.imwrite('tmp.png', img)
