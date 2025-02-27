import cv2
import cv2.aruco as aruco
import numpy as np
from scipy.spatial.transform import Rotation as R

PREDEFINED_DICT = aruco.getPredefinedDictionary(aruco.DICT_6X6_250)


class ChArUcoBoard:
    def __init__(self, size, square_size, marker_size, image_size=(640, 480)):
        self.board = aruco.CharucoBoard(size, square_size, marker_size, PREDEFINED_DICT)
        self.image_size = image_size

        charuco_params = aruco.CharucoParameters()
        detector_params = aruco.DetectorParameters()
        refine_params = aruco.RefineParameters()
        self.detector = aruco.CharucoDetector(self.board, charuco_params, detector_params, refine_params)

    def generate_image(self):
        img = np.ones((self.image_size[1], self.image_size[0]), dtype=np.uint8) * 255
        img = self.board.generateImage(self.image_size, marginSize=10, img=img)
        return img
    
    def detect_markers(self, img):
        ch_corners, ch_ids, mk_corners, mk_ids = self.detector.detectBoard(img)
        
        if ch_corners is None:
            return None, None, None
        else:
            ch_3D_points, ch_2D_points = self.board.matchImagePoints(ch_corners, ch_ids)
        
            if len(ch_3D_points) == 0 or len(ch_2D_points) == 0:
                return None, None, None
            else:
                return ch_ids, ch_3D_points, ch_2D_points
    
    def draw_markers(self, img, ch_ids, ch_2D_points):
        img = cv2.aruco.drawDetectedCornersCharuco(img, ch_2D_points, ch_ids, cornerColor=(0, 0, 255))
        return img
    
    def calibrate_camera(self, ch_3D_points_ls, ch_2D_points_ls):
        rep_error, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(ch_3D_points_ls, ch_2D_points_ls, self.image_size, None, None)

        r_mats = [R.from_rotvec(rvec[:, 0]).as_matrix() for rvec in rvecs]
        r_mats = np.array(r_mats)
        trans = np.array(tvecs)
        rt_mats_ch2cam = np.concatenate([r_mats, trans], axis=-1) # [N, 3, 4]
        return rep_error, camera_matrix, dist_coeffs, rt_mats_ch2cam
    
    




if __name__ == "__main__":
    board = ChArUcoBoard((5, 7), 40*5, 28*5, (210*5, 297*5))
    img = board.generate_image()
    cv2.imwrite("../charuco_9x6.png", img)
    # cv2.imshow("img", img[::2, ::2])
    # cv2.waitKey(0)
    cv2.destroyAllWindows()

    ch_3D_points_ls = []
    ch_2D_points_ls = []
    ch_ids, ch_3D_points, ch_2D_points = board.detect_markers(img)
    print(ch_3D_points.squeeze())

    ch_3D_points_ls.append(ch_3D_points)
    ch_2D_points_ls.append(ch_2D_points)

    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    board.draw_markers(img, ch_ids, ch_2D_points)
    # cv2.imshow("img", img[::2, ::2])
    # cv2.waitKey(0)
    cv2.destroyAllWindows()
    board.calibrate_camera(ch_3D_points_ls, ch_2D_points_ls)

    """
    tensor([[ 0.3114, -0.2473, -0.0994,  0.9112],
            [-0.2908, -0.4846, -0.1564,  0.8117],
            [ 0.2416,  0.0176, -0.0039,  0.9716],
            [-0.1644, -0.6754, -0.1717,  0.6994],
            [ 0.2856,  0.2507,  0.0988,  0.9190]], requires_grad=True)
    tensor([[ 246.7614,  169.1684,  269.0829],
            [ 612.7037, -281.3824,  373.7259],
            [ -26.5135,  226.7919,  299.3629],
            [ 795.0771, -338.1583,  523.4328],
            [-213.5227,  145.0266,  293.8064]], requires_grad=True)
    """