import os
import shutil
from tqdm import tqdm
from natsort import natsorted
import glob
import natsort
import multiprocessing as mp

from PIL import Image, ImageDraw, ImageFont

def draw_grid_with_coordinates(image_path, output_path, x, font_path=None):
    image = Image.open(image_path)
    width, height = image.size

    draw = ImageDraw.Draw(image)

    try:
        font = ImageFont.truetype(font_path, 15) if font_path else ImageFont.load_default()
    except IOError:
        print(" font file not found, use default font")
        font = ImageFont.load_default()

    for i in range(0, height, x):
        draw.line((0, i, width, i), fill="red", width=1) 
        for j in range(0, width, x):
            if i == 0:
                draw.line((j, 0, j, height), fill="red", width=1)  

            text = f"({j},{i})"

            bbox = font.getbbox(text)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
            draw.text((j + 5, i + 5), text, fill="blue", font=font) 

    image.save(output_path)


def get_1st_frames(img_dir_ls, save_dir):
    for img_dir in img_dir_ls:
        img_p = natsorted(glob.glob(os.path.join(img_dir, '*.jpg')))[0]
        serial_num = img_p.split('/')[-3]
        save_p = os.path.join(save_dir, serial_num, os.path.basename(img_p))
        os.makedirs(os.path.join(save_dir, serial_num), exist_ok=True)
        # os.system(f'cp {img_p} {save_p}')

        draw_grid_with_coordinates(img_p, save_p, 100)


if __name__ == "__main__":
    ext = '.rgb.sync.undistort.split_1_drill'
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-3_all_devices"
    img_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"k4a_*/*{ext}")))
    first_frame_dir = os.path.join(main_dir, '0-0_tmp', 'object', ext.split('.')[-1]+'.first_frame')
    os.makedirs(first_frame_dir, exist_ok=True)

    get_1st_frames(img_dir_ls, first_frame_dir)
    
