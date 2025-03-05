import pyrealsense2 as rs
import numpy as np
import cv2
import tqdm
import av
import os
import numpy as np
import threading
import shutil

from .redis_helper import RedisHelper


def depth2channel3(depth_image):
    img = np.zeros((depth_image.shape[0], depth_image.shape[1], 3), dtype=np.uint8)
    img[:, :, 0] = (depth_image % 256).astype(np.uint8)
    img[:, :, 1] = (depth_image // 256).astype(np.uint8)
    return img


def compress_rs(bag_path, output_dir="", redis_helper: RedisHelper=None, camera_id=0, interval=30):
    config = rs.config()
    config.enable_device_from_file(bag_path, repeat_playback=False)
    pipeline = rs.pipeline()

    device = pipeline.start(config).get_device()
    playback = device.as_playback()
    playback.set_real_time(False)

    align = rs.align(rs.stream.color)

    file_name = os.path.splitext(os.path.basename(bag_path))[0]
    depth_dir = os.path.join(output_dir, file_name+".depth")
    rgb_path = os.path.join(output_dir, file_name+".mp4")
    if output_dir != "":
        os.makedirs(depth_dir, exist_ok=True)

    valid_mask = False
    init_flag = True
    output_container = None
    i, j = 0, 0
    timestamp_ls = []
    tx_last = 0

    while True:
        # 等待一对新帧: 一个深度帧和一个颜色帧
        try:
            frames = pipeline.wait_for_frames()
        except:
            break

        aligned_frames = align.process(frames)
        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()

        if not color_frame or not depth_frame:
            continue

        # 将帧转换为numpy数组
        color_image = np.asanyarray(color_frame.get_data())
        depth_image = np.asanyarray(depth_frame.get_data())
        depth_image = depth_image.astype(np.uint16)
        # depth_image = depth2channel3(depth_image)

        if redis_helper is not None:
            if i % interval == 0:
                redis_helper.en_queue(f'{camera_id}_rs_pv_rgb', color_image[::2, ::2, ::-1])

        tx = frames.timestamp
        if np.abs((tx - tx_last) - 1/30*1000) < 10:
            valid_mask = True
            if init_flag:
                t0 = frames.timestamp

        if valid_mask:
            ts = tx - t0
            print(f"Compressing Realsense Video: {j} frames", end='\r')

            if output_dir == "":
                cv2.imshow('RGB', color_image[::2, ::2])
                cv2.imshow('Depth', depth2channel3(depth_image)[::2, ::2])
                if cv2.waitKey(1) & 0xFF == ord('q') or cv2.waitKey(1) & 0xFF == 27:
                    break
            else:
                if init_flag:
                    init_flag = False
                    rgb_path = rgb_path.replace('\\', '/')
                    output_container = av.open(rgb_path, mode='w')
                    output_rgb_stream = output_container.add_stream('h264', rate=30)
                    output_rgb_stream.width = color_image.shape[1]
                    output_rgb_stream.height = color_image.shape[0]
                    output_rgb_stream.pix_fmt = 'yuv420p'
                    output_rgb_stream.bit_rate = 86000000
                    output_rgb_stream.options = {'crf': '4'}
                
                frame = av.VideoFrame.from_ndarray(color_image, format='bgr24')
                # frame.pts = ts
                timestamp_ls.append(ts)
                for packet in output_rgb_stream.encode(frame):
                    output_container.mux(packet)
                
                save_path = os.path.join(depth_dir,f'{j:06d}.png')

                cv2.imwrite(save_path, depth_image)
                j += 1
        
        tx_last = tx
        
                
        i += 1
    
    if output_container is not None:
        for packet in output_rgb_stream.encode(frame):
            output_container.mux(packet)

    print(f"Compressing Realsense Video: {j} frames")

    pipeline.stop()
    # cv2.destroyAllWindows()
    if output_container:
        output_container.close()

    zip_file_name = depth_dir + '.zip'
    zip_dir = depth_dir
    thread_i = threading.Thread(target=shutil.make_archive, args=(zip_file_name, 'zip', zip_dir))
    thread_i.start()
    thread_i.join()

    with open(os.path.join(output_dir, file_name+".txt"), 'w') as f:
        for ts in timestamp_ls:
            f.write(f"{ts}\n")


if __name__ == '__main__':
    compress_rs(r'./my_video.bag', r'./tmp_output2', redis_helper=None, camera_id=0, interval=30)