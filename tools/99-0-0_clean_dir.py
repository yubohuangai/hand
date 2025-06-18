import os
import glob


def clean_dir(main_dir):
    sub_dir_ls = os.listdir(main_dir)
    for sub_dir in sub_dir_ls:
        sub_dir = os.path.join(main_dir, sub_dir)
        if os.path.isdir(sub_dir):
            subsub_dir_ls = os.listdir(sub_dir)
            for subsub_dir in subsub_dir_ls:
                subsub_dir = os.path.join(sub_dir, subsub_dir)
                if 'k4a' in subsub_dir:
                    if '.mp4' not in subsub_dir and '.zip' not in subsub_dir:
                        os.system(f"rm -rf {subsub_dir}")
                elif 'pressure' in subsub_dir:
                    if '.csv' not in subsub_dir:
                        os.system(f"rm -rf {subsub_dir}")
                else:
                    if '.mp4' not in subsub_dir and '.zip' not in subsub_dir:
                        os.system(f"rm -rf {subsub_dir}")

if __name__ == "__main__":
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-1_subject_3/Arden/Arden"
    clean_dir(main_dir)

