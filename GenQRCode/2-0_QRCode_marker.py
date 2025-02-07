import os
import cv2
import numpy as np

from lib.lib_QRCode import QRCodeGenerator
from lib.lib_QRCode import detect_QRCode

def generate_random_alphanumeric_str(length=4):
    return ''.join(np.random.choice(list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'), size=length))



if __name__ == '__main__':
    np.random.seed(0)
    rand_value = np.random.randint(1000, 9999, size=20)
    rand_key = [generate_random_alphanumeric_str() for _ in range(20)]

    output_dir = './output_markers'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for i, (rk, rv) in enumerate(zip(rand_key, rand_value)):
        qr_generator = QRCodeGenerator(error_level='H', border=1)
        img = qr_generator.make(f'{rk}_{rv}')

        # add text {rk} and {rv} on the top-center of the image
        text = f'{i}:{rk}_{rv}'
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 4
        thickness = 6
        # get text size

        (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)

        margin_img = np.zeros((text_height, img.shape[1], 3), dtype=np.uint8) + 255
        img = np.concatenate([margin_img, img], axis=0)

        # calculate text position to center it
        text_x = (img.shape[1] - text_width) // 2
        text_y = 10 + text_height  # y position needs to account for the margin and text height
        cv2.putText(img, text, (text_x, text_y), font, font_scale, (0, 0, 0), thickness)
        cv2.imwrite(f'{output_dir}/{rk}_{rv}.png', img)


        # detect_res = detect_QRCode(img)
        # print(detect_res)
