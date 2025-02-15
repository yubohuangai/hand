import zipfile
import os
import multiprocessing as mp
import shutil

def zip_to_png(zip_path: str, output_dir: str):
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(output_dir)

if __name__ == '__main__':
    input_dir_ls = [
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/000050215012/2025-02-13_11-31-12.depth.zip.zip",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/000619514412/2025-02-13_11-31-12.depth.zip.zip",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/000623301312/2025-02-13_10-25-36.depth.zip.zip",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/000756301312/2025-02-13_10-25-36.depth.zip.zip",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/000757214012/2025-02-13_11-34-45.depth.zip.zip",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/001512595012/2025-02-13_11-34-45.depth.zip.zip",
    ]

    output_dir_ls = []
    for input_dir in input_dir_ls:
        output_dir = input_dir.replace('.zip.zip', '')
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)
        os.makedirs(output_dir)
        output_dir_ls.append(output_dir)

    with mp.Pool(processes=len(input_dir_ls)) as pool:
        pool.starmap(zip_to_png, zip(input_dir_ls, output_dir_ls))

    print("Done")
