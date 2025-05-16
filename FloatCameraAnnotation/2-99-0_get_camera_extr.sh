main_dir="/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Alex/Alex_grasp"
k4a_extrinsic_dir="/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Alex/Calib0413_alex/0-0_tmp"

# python 2-0-0_detect_aruco_2D.py --main_dir $main_dir 
# python 2-1-0_pnp_aruco_3D.py --main_dir $main_dir --k4a_extrinsic_dir $k4a_extrinsic_dir
python 2-2-0_cal_float_to_k4a_pose.py --main_dir $main_dir --k4a_extrinsic_dir $k4a_extrinsic_dir
# python 2-3-0_write_k4a_extrinsic.py --main_dir $main_dir --k4a_extrinsic_dir $k4a_extrinsic_dir
