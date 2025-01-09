import cv2


def cvt_img_to_video(img_sequence, output_path='./QRCode_stream.mp4', fps=100):
    height, width, _ = img_sequence[0].shape
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    for img in img_sequence:
        out.write(img)

    out.release()
    cv2.destroyAllWindows()


def load_video_stream(video_path):
    image_sequence = []
    cap = cv2.VideoCapture(video_path)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        image_sequence.append(frame)

    cap.release()
    cv2.destroyAllWindows()
    return image_sequence