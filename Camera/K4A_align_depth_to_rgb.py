import os
from tqdm import tqdm
import cv2
import numpy as np
import av
import pyk4a
from pyk4a import Config, PyK4A
from pyk4a.transformation import depth_image_to_color_camera

k4a = PyK4A(
    Config(
        color_resolution=pyk4a.ColorResolution.RES_1080P,
        depth_mode=pyk4a.DepthMode.NFOV_UNBINNED,
        camera_fps=pyk4a.FPS.FPS_30
    )
)

k4a.start()

calibration = k4a.calibration


def depth8x3_to_depth16(input_img):
    input_img = input_img.astype(np.uint16)
    output = np.zeros((input_img.shape[0], input_img.shape[1]), dtype=np.uint16)
    output = input_img[:, :, 0] + input_img[:, :, 1] * 256
    return output


def depth16_to_depth8x3(input_img):
    input_img = input_img.astype(np.uint16)
    output = np.zeros((input_img.shape[0], input_img.shape[1], 3), dtype=np.uint8)
    output[:, :, 0] = input_img % 256
    output[:, :, 1] = input_img // 256
    return output

def depth_to_fake_rgb(depth_img, max_depth=1000):
    depth_img = depth_img.astype(np.uint16)
    output = np.zeros((depth_img.shape[0], depth_img.shape[1], 3))
    depth_img[depth_img > max_depth] = max_depth
    depth_img[depth_img == 0] = max_depth
    output[:, :, 0] = (1 - depth_img / max_depth) * 255
    output = np.astype(output, np.uint8)
    return output


def align_depth_to_rgb(depth_img):
    aligned_depth = depth_image_to_color_camera(depth_img, calibration, True)
    return aligned_depth


def run_dir(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    for file in tqdm(os.listdir(input_dir)):
        depth_img = cv2.imread(os.path.join(input_dir, file), cv2.IMREAD_UNCHANGED)
        depth_img = depth8x3_to_depth16(depth_img)
        aligned_depth = align_depth_to_rgb(depth_img)
        # aligned_depth = depth16_to_depth8x3(aligned_depth)
        cv2.imwrite(os.path.join(output_dir, file), aligned_depth)


def check_aligned(depth_dir, rgb_video):
    src_container = av.open(rgb_video)
    rgb_stream = src_container.streams.video[0]

    i = 0
    for frame in src_container.decode(rgb_stream):

        rgb = frame.to_image()
        rgb = np.array(rgb)
        cv2.imwrite(os.path.join("./data/color", f"{i:06d}.png"), rgb)

        depth = cv2.imread(os.path.join(depth_dir, f"{i:06d}.png"), cv2.IMREAD_UNCHANGED)
        # depth = depth8x3_to_depth16(depth)
        depth = depth_to_fake_rgb(depth)

        img_show = rgb * 0.3 + depth * 0.7
        img_show = np.astype(img_show, np.uint8)

        cv2.imshow("img", img_show[::2, ::2, ::-1])
        cv2.waitKey(1)
        i += 1


if __name__ == "__main__":
    # run_dir("./data/output_depth", "./data/aligned_depth")

    check_aligned("./data/aligned_depth", "./data/output_compressed_rgb.mp4")
