import qrcode
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from pyzbar import pyzbar
from qrcode import (
    ERROR_CORRECT_L,
    ERROR_CORRECT_M,
    ERROR_CORRECT_Q,
    ERROR_CORRECT_H,
)

error_compromise_level = {
    'L': ERROR_CORRECT_L,
    'M': ERROR_CORRECT_M,
    'Q': ERROR_CORRECT_Q,
    'H': ERROR_CORRECT_H,
}

class QRCodeGenerator():
    def __init__(self, box_size=50, border=2, error_level='L'):


        self.box_size = box_size
        self.border = border
        self.qr = qrcode.QRCode(
            version=1,
            error_correction=error_compromise_level[error_level],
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