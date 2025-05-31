import os
import time


splits_dir = " /mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Alex/Alex_grasp/1-0_split"
dst_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Alex/subject_1"
input_dt = {
    "split_0_cylinder_1": {
        "keep_time_ls": [
            (103.169, 135.083),
            (136.283, 162.9280)
        ],
        "remove_time_dt": {
            "fisheye_INSTA360": [(150.7258, 156.535)],
            "realsense_817412070379":[(120.140, 123.509)],
            "smartphone_MI14PRO": [],
            "smartphone_REDMI40S": [(149.9174, 153)],
        }
    },
    "split_1_cylinder_3": {
        "keep_time_ls": [
            (193.840, 258.6340),
        ],
        "remove_time_dt": {
            "fisheye_INSTA360": [(207.8472, 210.2898), (212.2894, 213.3558), (220.2068, 222.6479), (226.6817, 232.7611), (240.1015, 242.3672), (244.4051, 247.1541), (250.1244, 251.9610)],
            "realsense_817412070379":[(207.3738, 217.4761), (235.2270, 239.6632), (242.2336, 252.1437)],
            "smartphone_MI14PRO": [(207.3738, 214.5535), (220.4458, 222.4767), (229.5975, 233.5573), (238.3213, 253.9575), ],
            "smartphone_REDMI40S": [(207.3738, 214.5535), (240.0173, 245.9328)],
        }
    },
    "split_2_cylinder_4": {
        "keep_time_ls": [
            (271.0390, 294.7160),
            (299.2510, 312.2820), 
            (313.0818, 321.3940),
            (323.5610, 328.5630),
            (333.3990, 341.4350),
        ],
        "remove_time_dt": {
            "fisheye_INSTA360": [],
            "realsense_817412070379":[(271.0390, 274.5603), (279.2289, 295.5107), (306.6169, 311.3861), (328.0672, 338.7059)],
            "smartphone_MI14PRO": [(317.9875, 322.9676)],
            "smartphone_REDMI40S": [],
        }
    },
    "split_3_mustard": {
        "keep_time_ls": [
            (353.3740, 366.0460),
            (369.5140, 461.4520),
        ],
        "remove_time_dt": {
            "fisheye_INSTA360": [],
            "realsense_817412070379":[(360.0866, 363.0219), (369.9617, 372.4305), (380.5353, 410.3639), (460.1001, 461.4294)],
            "smartphone_MI14PRO": [(374.2865, 375.6258)],
            "smartphone_REDMI40S": [],
        }
    },
    "split_4_tenderflake": {
        "keep_time_ls": [
            (476.1580, 501.2350),
            (506.3370, 521.3100),
            (526.1120, 539.9180),
        ],
        "remove_time_dt": {
            "fisheye_INSTA360": [(531.4228, 534.5744), (539.3144, 539.9180)],
            "realsense_817412070379":[],
            "smartphone_MI14PRO": [],
            "smartphone_REDMI40S": [],
        }
    },
    "split_5_shampool": {
        "keep_time_ls": [
            (560.3600, 635.8580),
        ],
        "remove_time_dt": {
            "fisheye_INSTA360": [(627.0801, 628.2794)],
            "realsense_817412070379":[(581.1497, 595.3652), (601.0362, 632.4602), (635.2950, 635.8580)],
            "smartphone_MI14PRO": [],
            "smartphone_REDMI40S": [],
        },
    },
    "split_7_juice":{
        "keep_time_ls": [
            (673.2070, 699.3180),
            (700.4850, 719.2600),
            (722.3940, 731.1310),
        ],
        "remove_time_dt": {
            "fisheye_INSTA360": [(725.8627, 728.5006)],
            "realsense_817412070379":[(679.1265, 680.9657), (692.2004, 695.1090)],
            "smartphone_MI14PRO": [],
            "smartphone_REDMI40S": [],
        },
    },
    "split_8_tablesalt": {
        "keep_time_ls": [
            (745.8040, 811.6650),
        ],
        "remove_time_dt": {
            "fisheye_INSTA360": [(775.9801, 778.3103)],
            "realsense_817412070379":[(758.2861, 760.6924), (788.8070, 792.1442)],
            "smartphone_MI14PRO": [],
            "smartphone_REDMI40S": [],
        },
    },
    "split_9_cheezit":{
        "keep_time_ls": [
            (826.6040, 873.5910),
            (877.5920, 896.4000),
        ],
        "remove_time_dt": {
            "fisheye_INSTA360": [(845.0106, 848.2148)],
            "realsense_817412070379":[(834.0829, 837.3539), (858.9662, 862.4353), (881.3204, 888.5579)],
            "smartphone_MI14PRO": [(891.1641, 892.2982)],
            "smartphone_REDMI40S": [],
        },
    },
    "split_10_hungryjack": {
        "keep_time_ls": [
            (943.5870, 1004.4765),
            (932.2000, 951.2000),
        ],
        "remove_time_dt": {
            "fisheye_INSTA360": [],
            "realsense_817412070379":[(943.1614, 945.5658), (969.9487, 975.1202)],
            "smartphone_MI14PRO": [],
            "smartphone_REDMI40S": [],
        }
    },
    "split_11_drill": {
        "keep_time_ls": [
            (1017.4840, 1081.2110),
        ],
        "remove_time_dt": {
            "fisheye_INSTA360": [(1029.4494, 1030.0810), (1068.4659, 1069.7062)],
            "realsense_817412070379":[(1046.6765, 1056.7808), (1076.3968, 1081.2110)],
            "smartphone_MI14PRO": [],
            "smartphone_REDMI40S": [],
        }
    },
    "split_12_tide": {
        "keep_time_ls": [
            (1105.4540, 1141.2360),
            (1146.6050, 1152.8740)
        ],
        "remove_time_dt": {
            "fisheye_INSTA360": [(1122.5937, 1124.9524), ],
            "realsense_817412070379":[(1114.5272, 1117.7596), (1130.4090, 1130.6366)],
            "smartphone_MI14PRO": [],
            "smartphone_REDMI40S": [],
        }
    }
}


for k, v in input_dt.items():
    k_split_dir = os.path.join(splits_dir, k)
    keep_time_ls = f"\"{v['keep_time_ls']}\""
    remove_time_dt = f"\"{v['remove_time_dt']}\""

    cmd = f"python 4-1-0_seal_split_all_cam.py --split_dir {k_split_dir} --keep_time_ls {keep_time_ls} --remove_time_dt {remove_time_dt} --dst_dir {dst_dir}"
    print(cmd)
    time.sleep(1)
    os.system(cmd)