import qrcode
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from pyzbar import pyzbar
import av
import tqdm

class QRCodeGenerator():
    def __init__(self, box_size=50, border=2):
        self.box_size = box_size
        self.border = border
        self.qr = qrcode.QRCode(
            version=1,
            error_correction=qrcode.constants.ERROR_CORRECT_L,
            box_size=box_size,
            border=border,
        )

    def make(self, data):
        self.qr.add_data(data)
        self.qr.make(fit=True)
        img = self.qr.make_image(fill_color="black", back_color="white")
        img_np = np.asarray(img.get_image())
        img_gray = img_np.astype(np.uint8) * 255
        img_rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
        return img_rgb

    def show(self, data):
        cv2.imshow("QR Code", self.make(data))
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def detect_QRCode(img, method="zbar"):
    if method == "cv2":
        detector = cv2.QRCodeDetector()
        data, bbox, _ = detector.detectAndDecode(img)
        return data, bbox
    elif method == "zbar":
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_pil = Image.fromarray(img_gray)
        data = pyzbar.decode(img_pil)
        return data
    
    
def fast_detect_QRCode_in_video(video_path, time_period=(0, 0.5)):
    def _detect_QRCode(img, compressed_ratio=1):
        img = frame.to_ndarray(format='bgr24')
        img = cv2.resize(img, (0, 0), fx=compressed_ratio, fy=compressed_ratio)
        data = detect_QRCode(img)
        return data
    
    container = av.open(video_path)
    video_frames = container.streams.video[0].frames
    
    if video_frames > 0:
        start_frame = int(time_period[0] * video_frames)
        end_frame = int(time_period[1] * video_frames)
    else:
        start_frame = 0
        end_frame = np.inf

    effective_counter = 0
    t_video = []
    t_qr = []
    bar = tqdm.tqdm(total=container.streams.video[0].frames, 
                    desc=f"Detecting QRCode: {video_path}")
    index = 0
    for frame in container.decode(video=0):
        index += 1
        if index < start_frame:
            bar.update(1)
            continue
        elif index > end_frame:
            break
        
        effective_counter += 1
        timestamp = frame.time

        if effective_counter < 100 or effective_counter % 100 == 0:
            data = _detect_QRCode(frame)
            if data:
                effective_counter = 0
                data_qr = eval(data[0].data)
                bbox = [tuple(pt) for pt in data[0].polygon]
                if isinstance(data_qr, tuple):
                    if len(data_qr) == 3:
                        time_qr = data_qr[0]
                    else:
                        time_qr = -1
                else:
                    time_qr = -1
            else:
                time_qr = -1
        else:
            time_qr = -1
        
        t_video.append(timestamp)
        t_qr.append(time_qr)
        bar.update(1)
    bar.close()
    container.close()

    t_qr = np.array(t_qr)
    t_video = np.array(t_video)

    if video_frames == 0:
        video_frames = len(t_video)
        start_frame = int(time_period[0] * video_frames)
        end_frame = int(time_period[1] * video_frames)
        t_qr = t_qr[start_frame:end_frame]
        t_video = t_video[start_frame:end_frame]
    return t_qr, t_video


def fast_detect_and_varify_QRCode_in_video(video_path, time_period=(0, 0.5)):
    def _detect_QRCode(img, compressed_ratio=1):
        img = frame.to_ndarray(format='bgr24')
        img = cv2.resize(img, (0, 0), fx=compressed_ratio, fy=compressed_ratio)
        data = detect_QRCode(img)
        return data
    
    container = av.open(video_path)
    video_frames = container.streams.video[0].frames
    
    if video_frames > 0:
        start_frame = int(time_period[0] * video_frames)
        end_frame = int(time_period[1] * video_frames)
    else:
        start_frame = 0
        end_frame = np.inf

    effective_counter = 0
    t_video = []
    t_qr = []
    bar = tqdm.tqdm(total=container.streams.video[0].frames, 
                    desc=f"Detecting QRCode: {video_path}")
    index = 0
    for frame in container.decode(video=0):
        index += 1
        if index < start_frame:
            bar.update(1)
            continue
        elif index > end_frame:
            break
        
        effective_counter += 1
        timestamp = frame.time

        if effective_counter < 100 or effective_counter % 100 == 0:
            data = _detect_QRCode(frame)
            if data:
                effective_counter = 0
                data_qr = eval(data[0].data)
                bbox = [tuple(pt) for pt in data[0].polygon]
                if isinstance(data_qr, tuple):
                    if len(data_qr) == 3:
                        time_qr = data_qr[0]
                        parity = int(get_parity(data_qr[0]))
                        if parity != data_qr[2]:
                            time_qr = -1
                    else:
                        time_qr = -1
                else:
                    time_qr = -1
            else:
                time_qr = -1
        else:
            time_qr = -1
        
        t_video.append(timestamp)
        t_qr.append(time_qr)
        bar.update(1)
    bar.close()
    container.close()

    t_qr = np.array(t_qr)
    t_video = np.array(t_video)

    if video_frames == 0:
        video_frames = len(t_video)
        start_frame = int(time_period[0] * video_frames)
        end_frame = int(time_period[1] * video_frames)
        t_qr = t_qr[start_frame:end_frame]
        t_video = t_video[start_frame:end_frame]
    return t_qr, t_video


def get_parity(f: int) -> str:
    ff = str(f)
    a = 0
    b = 1
    for i in ff:
        a += int(i)
        if i != "0":
            b *= int(i)
    return str(a) + str(b)



def save_detect_QRCode(img):
    data = detect_QRCode(img)
    if data:
        try:
            data_qr = eval(data[0].data)
            if isinstance(data_qr, tuple):
                if len(data_qr) == 3:
                    time_qr = data_qr[0]
                    parity = int(get_parity(data_qr[0]))
                    if parity != data_qr[2]:
                        time_qr = -1
                else:
                    time_qr = -1
            else:
                time_qr = -1
        except:
            time_qr = -1
    else:
        time_qr = -1
    return time_qr