import zipfile
import os
import multiprocessing as mp
import shutil
import glob
import natsort

def zip_to_png(zip_path: str, output_dir: str):
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(output_dir)

    # remove the zip file
    os.remove(zip_path)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--main_dir", type=str, default="/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/4-0_Jun")
    args = parser.parse_args()

    main_dir = args.main_dir
    input_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, "*/*.zip")))
    # input_dir_ls = [x for x in input_dir_ls if 'k4a' in x]

    output_dir_ls = []
    for input_dir in input_dir_ls:
        output_dir = input_dir.replace('.zip', '')
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)
        os.makedirs(output_dir)
        output_dir_ls.append(output_dir)

    with mp.Pool(processes=len(input_dir_ls)) as pool:
        pool.starmap(zip_to_png, zip(input_dir_ls, output_dir_ls))

    print("Done")
