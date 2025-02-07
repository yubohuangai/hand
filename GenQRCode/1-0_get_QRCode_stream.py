import os
import cv2
import numpy as np
from lib.lib_QRCode import QRCodeGenerator, detect_QRCode


def write_text_on_img(img, text, pos=(10, 30), font=cv2.FONT_HERSHEY_SIMPLEX, font_scale=0.8, color=(0, 0, 255), thickness=2):
    cv2.putText(img, text, pos, font, font_scale, color, thickness)
    return img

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



def generate_QRCode_sequence(n_frames=2000, n_repeat=(40, 100), fps=120):
    img_sequence = []

    random_repeat = np.random.randint(n_repeat[0], n_repeat[1], 1)[0]
    n_account = 0
    for i in range(n_frames):
        if n_account == 0:
            qr_gen = QRCodeGenerator(box_size=20)
            qr_img = qr_gen.make(f"({i}, {fps}, {random_repeat})")

        print(i, random_repeat)

        qr_img_ = qr_img.copy()
        qr_img_ = write_text_on_img(qr_img_, f"frame:{i} fps:{fps}, duration:{random_repeat}")

        img_sequence.append(qr_img_)
        
        n_account += 1
        if n_account == random_repeat:
            n_account = 0
            random_repeat = np.random.randint(n_repeat[0], n_repeat[1], 1)[0]

        if i == n_frames - 1:
            break
        
    #     cv2.imshow("QR Code", qr_img_)
    #     cv2.waitKey(1)
    # cv2.destroyAllWindows()

    return img_sequence


if __name__ == "__main__":
    fps = 120
    img_sequence = generate_QRCode_sequence(120*60*10, n_repeat=(12, 13), fps=fps)
    cvt_img_to_video(img_sequence, "QRCode_sequence_10min.avi", fps=fps, scale=1)


