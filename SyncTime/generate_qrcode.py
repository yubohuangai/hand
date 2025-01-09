import os
import argparse
import numpy as np
import cv2
import av
import tqdm

from lib_timesync.QRCode import QRCodeGenerator, get_parity


def main(duration: int, fps: int, frames_per_qr: int, save_path: str):
    num_frames = duration * 60 * fps


    for f in tqdm.trange(num_frames):
        if f % frames_per_qr == 0:
            qr = QRCodeGenerator()
            t = f / fps
            parity = get_parity(f)
            info = f"({f}, {t}, {parity})"
            qr_img = qr.make(info)

        if f == 0:
            height, width, _ = qr_img.shape
            img = np.ones_like(qr_img) * 255
            info = f"Duration: {duration} minutes, FPS: {fps}"
            cv2.putText(img, info, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
            
            container = av.open(save_path, mode='w')
            stream = container.add_stream('mpeg4', rate=fps)
            stream.width = width
            stream.height = height
            stream.pix_fmt = 'yuv420p'

            frame = av.VideoFrame.from_ndarray(img, format='bgr24')
            packet = stream.encode(frame)
            container.mux(packet)

        info = f"Time: [{t/60:.3f}]/[{duration}]"
        cv2.putText(qr_img, info, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        frame = av.VideoFrame.from_ndarray(qr_img, format='bgr24')
        packet = stream.encode(frame)
        container.mux(packet)

    container.close()

            
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--duration", type=int, default=60, help="Duration of the video in minutes")
    parser.add_argument("--fps", type=int, default=100, help="FPS of the video")
    parser.add_argument("--frames_per_qr", "-f", type=int, default=10, help="number of frames per QR code")
    parser.add_argument("--save_path", "-s", type=str, default="./QRCode_stream.avi", help="Path to save the video")
    args = parser.parse_args()

    duration = args.duration
    fps = args.fps
    frames_per_qr = args.frames_per_qr
    save_path = args.save_path

    main(duration, fps, frames_per_qr, save_path)

    