import pyrealsense2 as rs
import cv2
import av
import os
import numpy as np
import threading
import time


class QueueHelper:
    def __init__(self):
        self.queue = []

    def en_queue(self, item):
        self.queue.append(item)

    def de_queue(self):
        if len(self.queue) == 0:
            return None
        else:
            return self.queue.pop(0)
    
    def len(self):
        return len(self.queue)
    

def depth2channel3(depth_image):
    img = np.zeros((depth_image.shape[0], depth_image.shape[1], 3), dtype=np.uint8)
    img[:, :, 0] = (depth_image % 256).astype(np.uint8)
    img[:, :, 1] = (depth_image // 256).astype(np.uint8)
    return img

def save_img(img, path, name):
    img_ = depth2channel3(img)
    cv2.imwrite(os.path.join(path, name), img)


class RS_recorder:
    def __init__(self, rgb_resolution, depth_resolution, fps, output_dir):
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.config.enable_stream(rs.stream.color, rgb_resolution[0], rgb_resolution[1], rs.format.rgb8, fps)
        self.config.enable_stream(rs.stream.depth, depth_resolution[0], depth_resolution[1], rs.format.z16, fps)
        self.align = rs.align(rs.stream.color)
        self.pipeline.start(self.config)

        self.output_dir = output_dir
        self.fps = fps
        self.rgb_resolution = rgb_resolution
        self.depth_resolution = depth_resolution

        self.rgb_queue = QueueHelper()
        self.depth_queue = QueueHelper()
        self.is_record = False

    def record2queue(self):
        i = 0
        while self.is_record:
            frames = self.pipeline.wait_for_frames()
            aligned_frames = self.align.process(frames)
            color_frame = aligned_frames.get_color_frame()
            depth_frame = aligned_frames.get_depth_frame()

            color_timestamp = color_frame.get_timestamp()
            depth_timestamp = depth_frame.get_timestamp()
            if i == 0:
                initial_color_timestamp = color_timestamp
                initial_depth_timestamp = depth_timestamp
            color_timestamp = color_timestamp - initial_color_timestamp
            depth_timestamp = depth_timestamp - initial_depth_timestamp

            color_image = np.asanyarray(color_frame.get_data()).copy()
            depth_image = np.asanyarray(depth_frame.get_data()).copy()
            self.rgb_queue.en_queue((color_image, color_timestamp))
            self.depth_queue.en_queue((depth_image, depth_timestamp))
            i += 1

    def save_data(self, output_dir):
        i = 0
        while True:
            if self.rgb_queue.len() > 0:
                color_image, color_timestamp = self.rgb_queue.de_queue()
                depth_image, depth_timestamp = self.depth_queue.de_queue()

                if i == 0:
                    if not os.path.exists(self.output_dir):
                        os.makedirs(self.output_dir)
                    self.rgb_writer = av.open(os.path.join(self.output_dir, "rgb.mp4"), mode="w")
                    self.rgb_stream = self.rgb_writer.add_stream("h264", rate=self.fps)
                    self.rgb_stream.width = self.rgb_resolution[0]
                    self.rgb_stream.height = self.rgb_resolution[1]
                    self.rgb_stream.pix_fmt = "yuv420p"
                    self.rgb_stream.options = {"crf": "16"}

                    self.depth_writer = lambda img, name: save_img(img, path=os.path.join(self.output_dir, 'depth'), name=name)

                frame = av.VideoFrame.from_ndarray(color_image, format="rgb24")
                for packet in self.rgb_stream.encode(frame):
                    self.rgb_writer.mux(packet)
                self.depth_writer(depth_image, f"{i}.png")
                i += 1

            
            if not self.is_record and self.rgb_queue.len() == 0:
                cur_time = time.time()
                if cur_time - self.stop_time > 1:
                    break
        
        for packet in self.rgb_stream.encode(frame):
            self.rgb_writer.mux(packet)
        self.rgb_writer.close()

    
    def stop(self):
        self.is_record = False
        self.stop_time = time.time()

    def run(self):
        self.is_record = True
        self.record_thread = threading.Thread(target=self.record2queue)
        self.record_thread.start()
        time.sleep(1)
        self.save_thread = threading.Thread(target=self.save_data, args=("",))
        self.save_thread.start()


if __name__ == "__main__":
    recorder = RS_recorder((1920, 1080), (1280, 720), 30, "./tmp_output")
    recorder.run()

