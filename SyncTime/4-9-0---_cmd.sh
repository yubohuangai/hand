main_dir="/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Alex/Alex_grasp"

# ------------------------------------------------------------
# echo "run 1-1-1_fast_cal_time_factor_imgdir.py, need to input"
# python 1-1-1_fast_cal_time_factor_imgdir.py

# echo "run 3-1-0_crop_led.py, need to input"
# python 3-1-0_crop_led.py

# python 3-2-0_cal_LED_rel_red.py

# ------------------------------------------------------------
# python 4-0-0_add_timestamp_for_pressure.py --main_dir $main_dir

# echo "run 4-1-0_cat_pressure.py, need to input"
# python 4-1-0_cat_pressure.py

# echo "run 4-2-0_scale_pressure.py"
# python 4-2-0_scale_pressure.py --main_dir $main_dir

# # use the timestamp of timecode.
# python 3-3-0_revise_pressure_k4a.py

# ------------------------------------------------------------

python 3-5-0_denoise_pressure.py --main_dir $main_dir
python 3-6-0_reorder_pressure.py --main_dir $main_dir