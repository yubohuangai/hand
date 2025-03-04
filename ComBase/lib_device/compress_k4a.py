import av
import cv2
import numpy as np
import os
import tqdm
import time
import pyk4a
from pyk4a import PyK4APlayback
from pyk4a.transformation import depth_image_to_color_camera

from .redis_helper import RedisHelper
from .camera_depth_rec import DEPTH_RECTIFY


is_rectify = False


def rectify_depth(depth, rectify_params):
    XX, YY = np.meshgrid(np.arange(depth.shape[1]), np.arange(depth.shape[0]))
    _depth = depth.astype(np.float32)
    _depth =    rectify_params[0] * _depth**2 +\
                rectify_params[1] * _depth + \
                rectify_params[2] * XX**2 + \
                rectify_params[3] * YY**2 + \
                rectify_params[4] * XX + \
                rectify_params[5] * YY + \
                rectify_params[6] + _depth
    _depth = np.clip(_depth, 0, 2**16 - 1).astype(np.uint16)
    return _depth


def compress_rgb(video_path, output_path, redis_helper: RedisHelper, camera_id, interval=30):
    src_container = av.open(video_path)
    rgb_stream = src_container.streams.video[0]

    bar = tqdm.tqdm(total=rgb_stream.frames, desc=f"Compress RGB: {output_path}")
    for frame in src_container.decode(rgb_stream):
        new_frame = frame
        
        if bar.n == 0:
            output_container = av.open(output_path, mode="w")
            output_rgb_stream = output_container.add_stream("h264", rate=rgb_stream.average_rate)
            output_rgb_stream.width = rgb_stream.width
            output_rgb_stream.height = rgb_stream.height
            output_rgb_stream.pix_fmt = "yuv420p"
            output_rgb_stream.options = {"crf": "16"}

        if bar.n % interval == 0:
            img = frame.to_image()
            img = np.array(img)
            img = img[::2, ::2, :]
            redis_helper.en_queue(f'{camera_id}_k4a_pv_rgb', img)

        for packet in output_rgb_stream.encode(new_frame):
            output_container.mux(packet)
        bar.update(1)

    for packet in output_rgb_stream.encode(new_frame):
        output_container.mux(packet)

    output_container.close()    
    src_container.close()


def compress_depth_aligned(video_path, output_dir, do_rectify_depth=False):
    src_container = av.open(video_path)
    depth_stream = src_container.streams.video[1]

    k4a = PyK4APlayback(video_path)
    k4a.open()
    calibration = k4a.calibration
    serial_id = os.path.split(os.path.split(video_path)[0])[-1].split("_")[-1]
    rectify_params = DEPTH_RECTIFY[serial_id]["DEPTH_RECTIFY"][:, 0]

    bar = tqdm.tqdm(total=depth_stream.frames, desc=f"Compress Aligned Depth: {output_dir}")
    while True:
        try:
            capture = k4a.get_next_capture()
            depth = capture.depth
            if depth is not None:
                if do_rectify_depth:
                    depth = rectify_depth(depth, rectify_params)
                depth = depth_image_to_color_camera(depth, calibration, True)
                depth = depth.astype(np.uint16)
                if bar.n == 0:
                    os.makedirs(output_dir, exist_ok=True)
                cv2.imwrite(f"{output_dir}/{bar.n:06d}.png", depth)
                bar.update(1)
        except EOFError:
            break

    k4a.close()
    del k4a
    time.sleep(2)


def compress_depth_origin(video_path, output_dir, do_rectify_depth=False):
    src_container = av.open(video_path)
    depth_stream = src_container.streams.video[1]

    k4a = PyK4APlayback(video_path)
    k4a.open()
    calibration = k4a.calibration
    serial_id = os.path.split(os.path.split(video_path)[0])[-1].split("_")[-1]
    rectify_params = DEPTH_RECTIFY[serial_id]["DEPTH_RECTIFY"][:, 0]

    bar = tqdm.tqdm(total=depth_stream.frames, desc=f"Compress Origin Depth: {output_dir}")
    while True:
        try:
            capture = k4a.get_next_capture()
            depth = capture.depth
            if depth is not None:
                # depth = depth_image_to_color_camera(depth, calibration, True)
                if do_rectify_depth:
                    depth = rectify_depth(depth, rectify_params)
                depth = depth.astype(np.uint16)
                if bar.n == 0:
                    os.makedirs(output_dir, exist_ok=True)
                cv2.imwrite(f"{output_dir}/{bar.n:06d}.png", depth)
                bar.update(1)
        except EOFError:
            break

    k4a.close()
    del k4a
    time.sleep(2)


def compress_ir(video_path, output_dir):
    src_container = av.open(video_path)
    ir_stream = src_container.streams.video[2]

    bar = tqdm.tqdm(total=ir_stream.frames, desc=f"Compress IR: {output_dir}")
    for frame in src_container.decode(ir_stream):
        img = frame.to_ndarray()
        img = img.astype(np.uint16)

        # fake_img = np.zeros((img.shape[0], img.shape[1], 3), dtype=np.uint8)
        # fake_img[:, :, 0] = img % 256
        # fake_img[:, :, 1] = img // 256

        if bar.n == 0:
            os.makedirs(output_dir, exist_ok=True)
        cv2.imwrite(f"{output_dir}/{bar.n:06d}.png", img)
        bar.update(1)
    
    src_container.close()


# def compress_ir(video_path, output_dir):
#     src_container = av.open(video_path)
#     ir_stream = src_container.streams.video[2]

#     k4a = PyK4APlayback(video_path)
#     k4a.open()

#     bar = tqdm.tqdm(total=ir_stream.frames, desc=f"Compress ir: {output_dir}")
#     while True:
#         try:
#             capture = k4a.get_next_capture()
#             ir = capture.ir
#             if ir is not None:
#                 # depth = depth_image_to_color_camera(depth, calibration, True)
#                 ir = ir.astype(np.uint16)
#                 if bar.n == 0:
#                     os.makedirs(output_dir, exist_ok=True)
#                 cv2.imwrite(f"{output_dir}/{bar.n:06d}.png", ir)
#                 bar.update(1)
#         except EOFError:
#             break

#     k4a.close()
#     del k4a
#     time.sleep(2)



if __name__ == "__main__":
    video_path = "./data/output.mkv"
    output_path = "./data/output_compressed_rgb.mp4"
    compress_rgb(video_path, output_path)

    output_dir = "./data/output_compressed_depth"
    compress_depth_origin(video_path, output_dir)
    compress_depth_aligned(video_path, output_dir)
