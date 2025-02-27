import os
import glob
import natsort


rgb_ext = '.rgb'



ext = '.rgb.sync.undistort.split_0.WiLoR'
main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/HandObject"
optimized_shape = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/0-1_optimized_hand_shape/JunZhou.pkl"

detection_dir_ls = natsorted(glob.glob(os.path.join(main_dir, f"*/*{ext}")))
ext_sep = ext.split(".")
trangl_dir = f"{main_dir}/hand/{ext_sep[-2]}.{ext_sep[-1]}.triangl"
init_mano_dir = f"{main_dir}/hand/{ext_sep[-2]}.{ext_sep[-1]}.triangl.mano"
op_mano_dir = f"{main_dir}/hand/{ext_sep[-2]}.{ext_sep[-1]}.triangl.mano.optim"
os.makedirs(os.path.dirname(trangl_dir), exist_ok=True)
os.makedirs(os.path.dirname(init_mano_dir), exist_ok=True)
os.makedirs(os.path.dirname(op_mano_dir), exist_ok=True)