import os
import numpy as np
import cv2
import av
import natsort
import glob
import tqdm

def load_1st_frame(video_path):
    ext = os.path.splitext(video_path)[1]
    if ext in ['.mp4', '.avi', '.mkv']:
        container = av.open(video_path)
        for frame in container.decode(video=0):
            image_i = frame.to_ndarray(format='rgb24')
            container.close()
            return image_i
    elif os.path.isdir(video_path):
        img_ls = natsort.natsorted(glob.glob(os.path.join(video_path, '*.png')))
        image_i = cv2.imread(img_ls[0])
        image_i = cv2.cvtColor(image_i, cv2.COLOR_BGR2RGB)
        return image_i
    
class VideoReader:
    def __init__(self, video_path):
        ext = os.path.splitext(video_path)[1]
        if ext in ['.mp4', '.avi', '.mkv']:
            self.mode = 'video'
        elif os.path.isdir(video_path):
            self.mode = 'image'
        else:
            raise ValueError(f"Invalid video path: {video_path}")
        
        if self.mode == 'video':
            self.container = av.open(video_path)
            self.stream = self.container.streams.video[0]
            self.iter = self.container.decode(self.stream)
            self.frame_idx = 0
        elif self.mode == 'image':
            self.img_ls = natsort.natsorted(glob.glob(os.path.join(video_path, '*.png')))
            self.frame_idx = 0

    def __del__(self):
        if self.mode == 'video':
            self.container.close()

    def next_frame(self):
        if self.mode == 'video':
            try:
                frame = next(self.iter)
                image_i = frame.to_ndarray(format='rgb24')
                time_i = frame.pts
                return image_i, time_i
            except StopIteration:
                return None, None
        elif self.mode == 'image':
            if self.frame_idx < len(self.img_ls):
                image_i = cv2.imread(self.img_ls[self.frame_idx])
                self.frame_idx += 1
                return image_i, self.frame_idx
            else:
                return None, None

def check_sync(video_path_ls, save_dir):
    img = load_1st_frame(video_path_ls[0])
    H, W = img.shape[:2]

    
    os.makedirs(os.path.dirname(save_dir), exist_ok=True)
    container = av.open(save_dir, mode='w')

    bar = tqdm.tqdm(total=len(video_path_ls), desc="Check sync: ")
    
    
    read_container_ls = []
    for video_path in video_path_ls:
        read_container_ls.append(VideoReader(video_path))

    while True:
        bar.update(1)
        is_break = False

        frame_ls = []
        timestamp_ls = []
        for read_container in read_container_ls:
            frame_i, time_i = read_container.next_frame()
            if frame_i is None:
                is_break = True
                break
            frame_ls.append(frame_i)
            timestamp_ls.append(time_i)
        if is_break:
            break

        print(timestamp_ls)
        h_img_num = np.ceil(np.sqrt(len(frame_ls))).astype(int)
        v_img_num = np.ceil(len(frame_ls) / h_img_num).astype(int)
        dummy_img = np.zeros((H, W, 3), dtype=np.uint8)
        for i in range(h_img_num * v_img_num - len(frame_ls)):
            frame_ls.append(dummy_img)

        all_img_ls = []
        for i in range(h_img_num):
            h_img_ls = []
            for j in range(v_img_num):
                h_img_ls.append(frame_ls[i * v_img_num + j])
            h_img = np.concatenate(h_img_ls, axis=1)
            all_img_ls.append(h_img)
        all_img = np.concatenate(all_img_ls, axis=0)
        # all_img = cv2.resize(all_img, (all_img.shape[1]//3, all_img.shape[0]//3))

        if bar.n == 1:
            container.add_stream('h264', 1)
            container.streams.video[0].width = all_img.shape[1]
            container.streams.video[0].height = all_img.shape[0]
            container.streams.video[0].pix_fmt = 'yuv420p'
            container.streams.video[0].options = {'crf': '25'}
        
        write_frame = av.VideoFrame.from_ndarray(all_img, format='rgb24')
        for packet in container.streams.video[0].encode(write_frame):
            container.mux(packet)

    for packet in container.streams.video[0].encode(write_frame):
        container.mux(packet)

    container.close()


if __name__ == '__main__':
    video_path_ls = [
        '/Volumes/UU/Storage/calibration_k4a/data_device_0/sync_time_change_pc2/000757214012/2025-01-19_17-10-19.mkv',
        '/Volumes/UU/Storage/calibration_k4a/data_device_0/sync_time_change_pc2/001512595012/2025-01-19_17-10-19.mkv',
        '/Volumes/UU/Storage/calibration_k4a/data_device_1/sync_time_change_pc2/000623301312/2025-01-19_17-09-47.mkv',
        '/Volumes/UU/Storage/calibration_k4a/data_device_1/sync_time_change_pc2/000756301312/2025-01-19_17-09-47.mkv',
        '/Volumes/UU/Storage/calibration_k4a/data_device_2/sync_time_change_pc2/000757214012/2025-01-19_17-09-46.mkv',
        '/Volumes/UU/Storage/calibration_k4a/data_device_2/sync_time_change_pc2/001512595012/2025-01-19_17-09-46.mkv',
    ]
    save_dir = './output/check_sync6.mp4'
    check_sync(video_path_ls, save_dir)