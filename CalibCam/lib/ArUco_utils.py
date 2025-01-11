import cv2
import cv2.aruco as aruco
import numpy as np

PREDEFINED_DICT = aruco.getPredefinedDictionary(aruco.DICT_6X6_250)

def gen_markers(size, num_markers):
    img_ls = []
    for i in range(num_markers):
        marker = np.zeros((size, size), dtype=np.uint8)
        marker = aruco.generateImageMarker(PREDEFINED_DICT, i, size)
        marker = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
        img_ls.append(marker)
    return img_ls

def detect_markers(img):
    parameters = aruco.DetectorParameters()
    corners, ids, rejectedImgPoints = aruco.ArucoDetector(PREDEFINED_DICT, parameters).detectMarkers(img)
    return corners, ids, rejectedImgPoints

def draw_markers(img, corners, ids, color=(0, 0, 255)):
    return aruco.drawDetectedMarkers(img, corners, ids, color)



if __name__ == "__main__":
    img_ls = gen_markers(200, 10)
    img = img_ls[0]
    img = cv2.copyMakeBorder(img, 50, 50, 50, 50, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.imshow("img", img)
    cv2.waitKey(0)

    corners, ids, rejectedImgPoints = detect_markers(img)

    print(corners)
    print(ids)
    print(rejectedImgPoints)
    img = draw_markers(img, corners, ids)
    cv2.imshow("img", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()



