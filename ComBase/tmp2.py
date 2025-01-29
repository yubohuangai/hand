import pyrealsense2 as rs
import numpy as np
import cv2

def compress_rs(bag_path, output_dir):
    config = rs.config()
    config.enable_device_from_file(bag_path)
    pipeline = rs.pipeline()
    profile = pipeline.start(config)
    align = rs.align(rs.stream.color)

    # 获取播放器对象，以便我们可以控制播放
    # playback = profile.get_device().as_playback()
    # playback.set_real_time(False)  # 如果想要非实时播放，可以设置为True

    valid_mask = False
    i = 0
    try:
        while True:
            # 等待一对新帧: 一个深度帧和一个颜色帧
            frames = pipeline.wait_for_frames()

            aligned_frames = align.process(frames)
            color_frame = aligned_frames.get_color_frame()
            depth_frame = aligned_frames.get_depth_frame()

            if not depth_frame or not color_frame:
                continue

            # 将帧转换为numpy数组
            color_image = np.asanyarray(color_frame.get_data())
            depth_image = np.asanyarray(depth_frame.get_data())

            # 显示RGB图像
            cv2.imshow('RGB', color_image[::2, ::2])
            # 深度图可能需要进行一些处理（例如归一化）以便于可视化
            depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)
            cv2.imshow('Depth', depth_colormap[::2, ::2])

            # 打印时间戳

            
            if i == 0:
                t0 = frames.timestamp
            tx = frames.timestamp
            
            if tx != t0:
                valid_mask = True

            if valid_mask and tx - t0 == 0:
                break
            i += 1
            

            # 退出条件
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    compress_rs('my_video.bag', 'output')
