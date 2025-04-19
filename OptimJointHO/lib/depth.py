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


def undistort_img(
    img,
    intrinsic,
    distortion,
    is_depth=True,
):
    h, w = img.shape[:2]
    map1, map2 = cv2.initUndistortRectifyMap(intrinsic, distortion, None, intrinsic, (w, h),cv2.CV_32FC1)

    if is_depth:
        img = cv2.remap(img, map1, map2, cv2.INTER_NEAREST)
    else:
        img = cv2.remap(img, map1, map2, cv2.INTER_LINEAR)
    return img


if __name__ == "__main__":
    import cv2
    img = cv2.imread("sync_000000_.png", -1)
    img = viz_depth(img)
    cv2.imshow("depth", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()