import os
import tqdm
import av
from av.video.frame import VideoFrame
from pathlib import Path
import numpy as np
import cv2
from natsort import natsorted
import glob

class VideoReader:
    def __init__(self, video_path: str):
        self.video_path = video_path
        self.container = av.open(video_path)
        self.stream = self.container.streams.video[0]
        self.n = 0

    def read_frame(self):
        frame = next(self.container.decode(self.stream))
        self.n += 1
        return frame
    
    def read_np(self):
        frame = self.read_frame()
        img = frame.to_ndarray(format='bgr24')
        return img
    
    def __del__(self):
        if self.container:
            self.container.close()

class VideoWriter:
    def __init__(self, output_path: str, fps: int):
        self.output_path = output_path
        self.fps = fps
        self.n = 0
        self.container = None
        self.stream = None
        self.frame = None

    def write_np(self, img):
        if self.n == 0:
            os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
            h, w = img.shape[:2]
            self.container = av.open(self.output_path, mode='w')
            self.stream = self.container.add_stream('h264', rate=self.fps)
            self.stream.pix_fmt = 'yuv420p'
            self.stream.options = {'crf': '16'}
            self.stream.width = w
            self.stream.height = h
        
        frame = av.VideoFrame.from_ndarray(img, format='bgr24')
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self.n += 1

    def write_frame(self, frame: VideoFrame):
        if self.n == 0:
            self.container = av.open(self.output_path, mode='w')
            self.stream = self.container.add_stream('h264', rate=self.fps)
            self.stream.pix_fmt = 'yuv420p'
            self.stream.options = {'crf': '16'}
            self.stream.width = frame.width
            self.stream.height = frame.height

        for packet in self.stream.encode(frame):
            self.container.mux(packet)

        self.frame = frame
        self.n += 1

    def __del__(self):
        if self.container:
            for packet in self.stream.encode(self.frame):
                self.container.mux(packet)
            self.container.close()


class ImgDirReader:
    def __init__(self, img_dir: str):
        self.img_dir = img_dir
        self.img_ls = natsorted(glob.glob(os.path.join(img_dir, '*.png')))
        if len(self.img_ls) == 0:
            self.img_ls = natsorted(glob.glob(os.path.join(img_dir, '*.jpg')))
        self.n = 0

    def read_np(self):
        img = cv2.imread(self.img_ls[self.n], -1)
        self.n += 1
        return img
    
    def __len__(self):
        return len(self.img_ls)
    
    def __getitem__(self, idx):
        return self.read_np()
