import numpy as np
import cv2
import cv2.aruco as aruco
from lib.aruco_utils import *


img = cv2.imread("./markers.jpg")
# img = cv2.flip(img, 1)
# img = cv2.flip(img, 0)

corners, ids, rejectedImgPoints = detect_markers(img)
img = draw_markers(img, corners, ids)

cv2.imshow("img", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
