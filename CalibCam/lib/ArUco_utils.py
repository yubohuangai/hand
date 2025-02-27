import cv2
import cv2.aruco as aruco
import numpy as np

PREDEFINED_DICT_6X6_250 = aruco.getPredefinedDictionary(aruco.DICT_6X6_250)
PREDEFINED_DICT_5X5_100 = aruco.getPredefinedDictionary(aruco.DICT_5X5_100)
PREDEFINED_DICT_4X4_50 = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)

def gen_markers(size, num_markers, dict_type=PREDEFINED_DICT_6X6_250):
    img_ls = []
    for i in range(num_markers):
        marker = np.zeros((size, size), dtype=np.uint8)
        marker = aruco.generateImageMarker(dict_type, i, size)
        marker = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
        img_ls.append(marker)
    return img_ls

def detect_markers(img, dict_type=PREDEFINED_DICT_6X6_250):
    parameters = aruco.DetectorParameters()
    corners, ids, rejectedImgPoints = aruco.ArucoDetector(dict_type, parameters).detectMarkers(img)
    return corners, ids, rejectedImgPoints

def estimate_aruco_pose(img, cam_K, cam_dist, physics_size, board=None, dict_type=PREDEFINED_DICT_6X6_250):
    parameters = aruco.DetectorParameters()
    a = aruco.ArucoDetector(dict_type, parameters)

    corners, ids, rejectedImgPoints = a.detectMarkers(img)

    # for corner in corners:
    #     for i, c in enumerate(corner[0]):
    #         img = cv2.circle(img, (int(c[0]), int(c[1])), 10, (0, 0, 255), -1)
    # img = draw_markers(img, corners, ids)
    # cv2.imshow("img", img)
    # cv2.waitKey(0)
    # exit()
    
    rvecs, tvecs, obj_pts = cv2.aruco.estimatePoseSingleMarkers(corners, physics_size, cam_K, cam_dist)

    if board is not None: # TODO
        board = aruco.Board(dict_type, aruco.Board.getPredefinedLayout(aruco.Board.DICT_6X6_250), 1)
        retval, rvec, tvec = cv2.aruco.estimatePoseBoard(corners, ids, board, cam_K, cam_dist, rvecs, tvecs)
    return rvecs, tvecs, ids, corners, obj_pts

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



