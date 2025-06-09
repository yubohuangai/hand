import os
import time


splits_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-0_subject_1/Akash/1-0_split"
dst_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-0_subject_1/Akash/subject_01"
input_dt = {
    "split_0_cylinder_0": {
        "k4a": [
            (162.5760, 198.9900),
        ],
        "smartphone_MI14PRO": [
            (162.6760, 198.9900)
        ],
        "smartphone_REDMI40S": [
            (162.6760, 198.9900)
        ],
        "realsense_817412070379": [
        ],
        "fisheye_INSTA360": [
            (163.8156, 185.0405),
            (187.4692, 197.6438),
        ],
    },
    "split_1_cylinder_1": {
        "k4a": [
            (207.4600, 249.4100),
        ],
        "smartphone_MI14PRO": [
            (207.4600, 249.4100),
        ],
        "smartphone_REDMI40S": [
            (207.4600, 249.4100),
        ],
        "realsense_817412070379": [
        ],
        "fisheye_INSTA360": [
            (208.4323, 219.6826),
            (221.7898, 234.4380),
            (235.9471, 243.3833),
        ],
    },
    "split_4_tenderflake": {
        "k4a": [
            (487.4050, 505.1819),
            (508.3281, 519.2901),
        ],
        "smartphone_MI14PRO": [
            (487.4050, 505.1819),
            (508.3281, 519.2901),
        ],
        "smartphone_REDMI40S": [
            (487.4050, 505.1819),
            (508.3281, 519.2901),
        ],
        "realsense_817412070379": [
            (487.6388, 505.1819),
            (508.3281, 519.2901),
        ],
        "fisheye_INSTA360": [
            (488.2361, 499.8239),
            (501.1780, 505.1819),
            (508.3281, 519.2901),
        ],
    },
    "split_5_mustard": {
        "k4a": [
            (590.9470, 632.1300),
        ],
        "smartphone_MI14PRO": [
            (590.9470, 632.1300),
        ],
        "smartphone_REDMI40S": [
            (590.9470, 632.1300),
        ],
        "realsense_817412070379": [
            (592.9966, 595.2306),
            (598.4929, 603.9961),
            (613.0698, 617.3064),
        ],
        "fisheye_INSTA360": [],
    },
    "split_6_shampool": {
        "k4a": [
            (672.7460, 715.0970),
        ],
        "smartphone_MI14PRO": [
            (672.7460, 715.0970),
        ],
        "smartphone_REDMI40S": [
            (672.7460, 715.0970),
        ],
        "realsense_817412070379": [
            (675.0546, 683.2165),
            (692.5925, 696.7908),
        ],
        "fisheye_INSTA360": [
            (675.3158, 685.1103),
            (691.2624, 699.3027),
            (703.3204, 715.0970),
        ],
    },
    "split_7_tablesalt": {
        "k4a": [
            (842.3470, 878.2965),
        ],
        "smartphone_MI14PRO": [
            (842.3470, 878.2965),
        ],
        "smartphone_REDMI40S": [
            (842.3470, 878.2965),
        ],
        "realsense_817412070379": [
            (842.3470, 863.1909),
            (865.6904, 870.6237),
            (875.9961, 878.2965)
        ],
        "fisheye_INSTA360": [
            (842.3470, 878.2965),
        ],
    },
    "split_8_cheezit": {
        "k4a": [
            (925.2140, 946.0890),
        ],
        "smartphone_MI14PRO": [
            (925.2140, 946.0890),
        ],
        "smartphone_REDMI40S": [
            (925.2140, 946.0890),
        ],
        "realsense_817412070379": [
            (928.2644, 932.3134),
            (936.3126, 942.1203),
        ],
        "fisheye_INSTA360": [
            (925.2140, 946.0890),
        ],
    },
    "split_9_drill": {
        "k4a": [
            (961.7280, 1005.0460),
        ],
        "smartphone_MI14PRO": [
            (961.7280, 1005.0460),
        ],
        "smartphone_REDMI40S": [
            (961.7280, 1005.0460),
        ],
        "realsense_817412070379": [
            (961.7280, 976.6356),
            (982.8869, 993.0289),
        ],
        "fisheye_INSTA360": [
            (961.7280, 1005.0460),
        ],
    },
    "split_10_hungryjack": {
        "k4a": [
            (1021.9860, 1028.4220),
            (1031.0230, 1046.2620),
            (1047.7960, 1054.5990)
        ],
        "smartphone_MI14PRO": [
            (1021.9860, 1028.4220),
            (1031.0230, 1046.2620),
            (1047.7960, 1054.5990)
        ],
        "smartphone_REDMI40S": [
            (1021.9860, 1028.4220),
            (1031.0230, 1046.2620),
            (1047.7960, 1054.5990)
        ],
        "realsense_817412070379": [
            (1021.9860, 1027.8751),
            (1031.2065, 1034.2556),
            (1036.0104, 1043.8492),
            (1050.6877, 1054.5990),
        ],
        "fisheye_INSTA360": [
            (1022.5824, 1028.4220),
            (1033.9538, 1041.4921),
            (1042.3709, 1046.6338),
            (1049.8682, 1054.5990),
        ],
    },
}


for k, v in input_dt.items():
    k_split_dir = os.path.join(splits_dir, k)
    keep_time_ls = f"\"{v}\""

    cmd = f"python 4-1-0_selection_frames_split_all_cam.py --split_dir {k_split_dir} --keep_time_ls {keep_time_ls} --dst_dir {dst_dir}"
    time.sleep(1)
    os.system(cmd)