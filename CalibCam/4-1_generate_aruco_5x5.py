import os
import cv2
import argparse
from lib.ArUco_utils import gen_markers, PREDEFINED_DICT_5X5_100

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_markers', type=int, default=72)
    parser.add_argument('--marker_size', type=int, default=500)
    parser.add_argument('--output_dir', type=str, default='./output_5x5')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    img_ls = gen_markers(args.marker_size, args.num_markers, dict_type=PREDEFINED_DICT_5X5_100)
    for i, img in enumerate(img_ls):
        img = cv2.copyMakeBorder(img, 50, 50, 50, 50, cv2.BORDER_CONSTANT, value=(255, 255, 255))

        h, w = img.shape[:2]

        text_size = cv2.getTextSize(f'{i}', cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
        text_x = (w - text_size[0]) // 2
        cv2.putText(img, f'{i}', (text_x, 25), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        cv2.imshow("img", img)
        cv2.waitKey(1)
        cv2.imwrite(os.path.join(args.output_dir, f'marker_{i}.png'), img)

    cv2.destroyAllWindows()
