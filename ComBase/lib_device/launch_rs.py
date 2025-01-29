import pyrealsense2 as rs
import numpy as np
import cv2

class RealSenseRecorder:
    def __init__(self, depth_resolution=(1280, 720), color_resolution=(1920, 1080), fps=30):
        self.depth_width, self.depth_height = depth_resolution
        self.color_width, self.color_height = color_resolution
        self.fps = fps
        self.pipeline = None
        self.is_recording = False

    def record(self, output_file='output.bag'):
        if self.is_recording:
            print("RealSense is already recording.")
            return

        # 配置RealSense管道
        self.pipeline = rs.pipeline()
        config = rs.config()

        # 设置需要的流类型
        config.enable_stream(rs.stream.depth, self.depth_width, self.depth_height, 
                           rs.format.z16, self.fps)
        config.enable_stream(rs.stream.color, self.color_width, self.color_height, 
                           rs.format.bgr8, self.fps)

        # 设置输出文件
        config.enable_record_to_file(output_file)

        # 开始串流
        self.pipeline.start(config)
        self.is_recording = True
        print(f"RealSense is recording to {output_file}")

        try:
            while self.is_recording:
                # 等待一对新帧
                frames = self.pipeline.wait_for_frames()
        except KeyboardInterrupt:
            self.stop()

    def stop(self):
        if not self.is_recording:
            print("RealSense is not recording.")
            return

        self.is_recording = False
        if self.pipeline:
            self.pipeline.stop()
            print("RealSense recording is stopped")

if __name__ == '__main__':      
    # 使用示例:
    recorder = RealSenseRecorder(
        depth_resolution=(1280, 720), 
        color_resolution=(1920, 1080), 
        fps=30
    )
    recorder.record('my_video.bag')  # 开始录制