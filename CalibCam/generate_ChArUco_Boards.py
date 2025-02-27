import cv2
from lib.ChArUco_utils import ChArUcoBoard


if __name__ == "__main__":
    board = ChArUcoBoard((6, 9), 800, 560, (480*10, 720*10))
    img = board.generate_image()
    img = cv2.copyMakeBorder(img, 61*10, 60*10, 57*10, 57*10, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    print(img.shape)
    cv2.imwrite("charuco_board_6x9.png", img)
    cv2.imshow("board", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # 594毫米 × 841毫米/
    # 420毫米 × 594毫米

    board = ChArUcoBoard((4, 6), 800, 560, (320*10, 480*10))
    img = board.generate_image()
    img = cv2.copyMakeBorder(img, 57*10, 57*10, 50*10, 50*10,  cv2.BORDER_CONSTANT, value=(255, 255, 255))
    print(img.shape)
    cv2.imwrite("charuco_board_4x6.png", img)
    cv2.imshow("board", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
