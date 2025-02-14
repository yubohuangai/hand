import numpy as np
import cv2


def viz_depth(img, max_depth=2000):
    """
    Visualize a depth image.
    """
    img_viz = np.zeros((img.shape[0], img.shape[1], 3), dtype=np.uint8)
    img_viz[:, :, 0] = img % 256
    img_viz[:, :, 1] = (img // 256) % 256
    img_viz[:, :, 2] = (img // 256 // 256) % 256
    return img_viz


if __name__ == "__main__":
    import cv2
    img = cv2.imread("sync_000000_.png", -1)
    img = viz_depth(img)
    cv2.imshow("depth", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()