import cv2
import numpy as np
import pickle
from lib.lib_QRCode import detect_QRCode


def load_QRCode_stream(video_path):
    image_sequence = []
    cap = cv2.VideoCapture(video_path)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        image_sequence.append(frame)

        cv2.imshow("QR Code", frame)
        cv2.waitKey(1)
    cap.release()
    cv2.destroyAllWindows()
    return image_sequence


def iterate_decode_QRCode(image_sequence):
    data_seq = []
    for img in image_sequence:
        data = detect_QRCode(img, method='zbar')
        if len(data) > 0:
            print(data[0].data.decode('utf-8'))
            data_seq.append(eval(data[0].data.decode('utf-8')))
        else:
            print("failed")
            data_seq.append(None)

            cv2.imshow("QR Code", img)
            cv2.waitKey(0)

    cv2.destroyAllWindows()
    return data_seq

if __name__ == "__main__":
    image_sequence = load_QRCode_stream("data/video_2.mp4")
    data_seq = iterate_decode_QRCode(image_sequence)

    with open("output/data_seq2.pkl", "wb") as f:
        pickle.dump(data_seq, f)

    print(data_seq)