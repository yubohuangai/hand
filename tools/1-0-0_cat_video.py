import cv2
import numpy as np
from lib.video import VideoReader, VideoWriter


def cat_video(video_path_ls: list, output_path: str, fps: int = 1, start_frame: int = 0, end_frame: int = -1, scale: float = 1.0):
    video_reader_ls = [VideoReader(video_path) for video_path in video_path_ls]
    writer = VideoWriter(output_path, fps)

    while True:
        img_ls = []
        for vr in video_reader_ls:
            img = vr.read_np()
            if scale != 1.0:
                img = cv2.resize(img, (int(img.shape[1]*scale), int(img.shape[0]*scale)))
            img_ls.append(img)

        if video_reader_ls[0].n < start_frame:
            continue

        h, w = img_ls[0].shape[:2]
        W = np.floor(np.sqrt(len(video_reader_ls))).astype(np.int32)
        H = np.ceil(len(video_reader_ls) / W).astype(np.int32)

        img_cat = np.zeros((H*h, W*w, 3), dtype=np.uint8)
        for i, img in enumerate(img_ls):
            W_i = i % W
            H_i = i // W
            img_cat[H_i*h:(H_i+1)*h, W_i*w:(W_i+1)*w, :] = img

        writer.write_np(img_cat)

        if end_frame != -1 and video_reader_ls[0].n >= end_frame:
            break

        print(video_reader_ls[0].n, end='\r')

if __name__ == '__main__':
    video_path_ls = [
        r"C:\JunZhou\project\data\protect\hand_shape\000050215012\2025-02-13_11-31-12.mp4",
        r"C:\JunZhou\project\data\protect\hand_shape\000619514412\2025-02-13_11-31-12.mp4",
        r"C:\JunZhou\project\data\protect\hand_shape\000623301312\2025-02-13_10-25-36.mp4",
        r"C:\JunZhou\project\data\protect\hand_shape\000756301312\2025-02-13_10-25-36.mp4",
        r"C:\JunZhou\project\data\protect\hand_shape\000757214012\2025-02-13_11-34-45.mp4",
        r"C:\JunZhou\project\data\protect\hand_shape\001512595012\2025-02-13_11-34-45.mp4",
    ]
    output_path = r"C:\JunZhou\project\data\protect\hand_shape\check_sync.mp4"
    cat_video(video_path_ls, output_path, fps=1, start_frame=300, end_frame=1000, scale=0.3)

