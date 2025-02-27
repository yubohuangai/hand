import os
import av
import cv2
import numpy as np


def cat_videos(
    video_path_ls, 
    save_path, 
    time_period=None, 
    frame_period=(300, 600),
    sample_ratio=2,
    resolution_ratio=0.5
):
    container_ls = [av.open(video_path) for video_path in video_path_ls]
    stream_ls = [container.streams.video[0] for container in container_ls]
    frame_reader_ls = [iter(container.decode(video=0)) for container in container_ls]

    fps = stream_ls[0].average_rate

    if time_period is not None:
        start_frame = int(time_period[0] * fps)
        end_frame = int(time_period[1] * fps)
        frame_period = (start_frame, end_frame)

    k = 0
    is_break_while = False
    init_av = True
    while True:
        img_ls = []
        for i, container in enumerate(container_ls):
            try:
                frame = next(frame_reader_ls[i])


                if frame is None:
                    is_break_while = True
                    break

                if k < frame_period[0]:
                    continue
                elif k > frame_period[1]:
                    break
                else:
                    if k % sample_ratio == 0:
                        img = frame.to_ndarray(format='bgr24')
                        if resolution_ratio != 1:
                            img = cv2.resize(img, (0, 0), fx=resolution_ratio, fy=resolution_ratio)

                        img_ls.append(img)
            except av.InvalidDataError:
                is_break_while = True
                break

        if is_break_while:
            break

        if len(img_ls) == len(container_ls):
            h = int(np.ceil(np.sqrt(len(img_ls))))
            w = int(np.ceil(len(img_ls) / h))

            all_img_ls = []
            for i in range(h):
                h_img_ls = []

                for j in range(w):
                    h_img_ls.append(img_ls[i*w+j])
                h_img_ls = np.concatenate(h_img_ls, axis=1)
                all_img_ls.append(h_img_ls)
            all_img_ls = np.concatenate(all_img_ls, axis=0)

            # cv2.imshow('img', all_img_ls)
            # cv2.waitKey(1)

            if init_av:
                init_av = False
                new_container = av.open(save_path, mode='w')
                new_stream = new_container.add_stream('h264', rate=1)
                new_stream.width = all_img_ls.shape[1]
                new_stream.height = all_img_ls.shape[0]
                new_stream.pix_fmt = 'yuv420p'
            
            new_frame = av.VideoFrame.from_ndarray(all_img_ls, format='bgr24')

            for packet in new_stream.encode(new_frame):
                new_container.mux(packet)

        print(k, end='\r')


        if k >= frame_period[1]:
            break

        k += 1

    for packet in new_stream.encode():
        new_container.mux(packet)

    for container in container_ls:
        container.close()
    new_container.close()



if __name__ == '__main__':



    video_path_ls = [
        r'C:\JunZhou\code\HandForceCollection\CalibCam\data\yilintest\000050215012\2025-02-02_12-53-00.mp4',
        r'C:\JunZhou\code\HandForceCollection\CalibCam\data\yilintest\000619514412\2025-02-02_12-53-00.mp4',
        r'C:\JunZhou\code\HandForceCollection\CalibCam\data\yilintest\000623301312\2025-02-02_12-57-52.mp4',
        r'C:\JunZhou\code\HandForceCollection\CalibCam\data\yilintest\000756301312\2025-02-02_12-57-52.mp4',
        r'C:\JunZhou\code\HandForceCollection\CalibCam\data\yilintest\000757214012\2025-02-02_12-54-02.mp4',
        r'C:\JunZhou\code\HandForceCollection\CalibCam\data\yilintest\001512595012\2025-02-02_12-54-02.mp4',
    ]

    cat_videos(video_path_ls, 'output.mp4', resolution_ratio=0.3, time_period=(0, 60))




