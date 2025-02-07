import os
import numpy as np
import av
import cv2
from copy import deepcopy


FPS = 30

def main(video_path_ls, time_diff_ls, cache_frames=300):

    av_frame_ls = []
    for video_path in video_path_ls:
        container = av.open(video_path)
        av_frame_ls.append(container.decode(video=0))

    current_index = cache_frames // 2

    i = 0
    images_ls = [[] for _ in range(len(av_frame_ls))]
    timeline_ls = [[] for _ in range(len(av_frame_ls))]
    is_end = np.zeros(len(av_frame_ls), dtype=bool)
    while i:=i+1:
        if i % 1000 == 0: print(i)
        for j, container in enumerate(av_frame_ls):
            try:
                frame = next(container)
                img = frame.to_ndarray(format='bgr24')
                time = frame.time
                time = deepcopy(time)
                time = time * time_diff_ls[j][0] + time_diff_ls[j][1]
                
                images_ls[j].append(img)
                timeline_ls[j].append(time)
            except StopIteration:
                is_end[j] = True
        if is_end.all():
            break

        if i >= cache_frames:

            cat_img = []
            master_time = timeline_ls[0][current_index]
            for j in range(len(timeline_ls)):
                t_diff = np.array(timeline_ls[j]) - master_time
                t_diff = np.abs(t_diff)
                idx = np.argmin(t_diff)
                img = images_ls[j][idx]
                cat_img.append(img)
            cat_img = np.vstack(cat_img)

            if i == cache_frames:
                sync_container = av.open('sync_video.mp4', 'w')
                stream = sync_container.add_stream('mpeg4', rate=FPS)
                stream.width = cat_img.shape[1]
                stream.height = cat_img.shape[0]
                stream.pix_fmt = 'yuv420p'
            cat_img = cat_img[::-1, ::-1].copy()
            frame = av.VideoFrame.from_ndarray(cat_img, format='bgr24')
            packet = stream.encode(frame)
            sync_container.mux(packet)

            for j in range(len(images_ls)):
                if len(images_ls[j]) > 0:
                    images_ls[j].pop(0)
                    timeline_ls[j].pop(0)
        
    sync_container.close()


if __name__ == "__main__":
    video_path_ls = [
        "/Users/jun/Repository/Research/6-HOFE/code/time_sync2/data/test4/MiPro.mp4",
        "/Users/jun/Repository/Research/6-HOFE/code/time_sync2/data/test4/Redmi.mp4",
    ]

    time_diff_ls = [
        [1.0000462854552954, 3.1769869490198266],
        [1.0000624995898924, 5.183934808079389]
    ]
    main(video_path_ls, time_diff_ls)