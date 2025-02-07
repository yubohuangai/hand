import os
import cv2
from moviepy import VideoFileClip
import numpy as np
import av


def load_images_and_timestamps_from_video(video_path, compress_ratio:float=1.0):
    timestamps = []
    images = []
    
    container = av.open(video_path)
    i = 0
    for frame in container.decode(video=0):
        i += 1
        timestamp = frame.time
        img = frame.to_ndarray(format='bgr24')
        if compress_ratio < 1.0:
            img = cv2.resize(img, (0, 0), fx=compress_ratio, fy=compress_ratio)
        images.append(img)
        timestamps.append(timestamp)
    timestamps = np.array(timestamps)
    container.close()
    return images, timestamps


def load_video_stream(video_path, compress_ratio:float=None):
    image_sequence = []
    cap = cv2.VideoCapture(video_path)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if compress_ratio is not None:
            frame = cv2.resize(frame, (0, 0), fx=compress_ratio, fy=compress_ratio)
        
        image_sequence.append(frame)

    cap.release()
    cv2.destroyAllWindows()
    return image_sequence



def cvt_img_to_video(img_sequence, output_path='./QRCode_stream.avi', fps=100, scale=1.0):
    if os.path.splitext(output_path)[1] == ".avi":
        height, width, _ = img_sequence[0].shape
        height, width = int(height*scale), int(width*scale)
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        for img in img_sequence:
            out.write(img)

        out.release()
        cv2.destroyAllWindows()
    elif os.path.splitext(output_path)[1] == ".mp4":
        height, width, _ = img_sequence[0].shape
        height, width = int(height*scale), int(width*scale)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        for img in img_sequence:
            out.write(img)

        out.release()
        cv2.destroyAllWindows()