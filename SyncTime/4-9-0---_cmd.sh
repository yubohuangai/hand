main_dir="/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-0_subject_1/Akash"

# ------------------------------------------------------------
# echo "run 1-1-1_fast_cal_time_factor_imgdir.py, need to input"
# python 1-1-1_fast_cal_time_factor_imgdir.py
# sync camera's bar code

# echo "run 3-1-0_crop_led.py, need to input"
# python 3-1-0_crop_led.py
# crop the session that does not contain the led light 

# python 3-2-0_cal_LED_rel_red.py
# normalize the led signal
# ------------------------------------------------------------
# python 4-0-0_add_timestamp_for_pressure.py --main_dir $main_dir
# distribute evently for a one-second pressure data 

# echo "run 4-1-0_cat_pressure.py, need to input"
# python 4-1-0_cat_pressure.py
# sync the pressure data from different devices

# echo "run 4-2-0_scale_pressure.py"
# python 4-2-0_scale_pressure.py --main_dir $main_dir
# normalize the pressure data

# # use the timestamp of timecode.
# python 3-3-0_revise_pressure_k4a.py --main_dir $main_dir
# sync the pressure data with the camera's data

# ------------------------------------------------------------

python 3-5-0_denoise_pressure.py --main_dir $main_dir
python 3-6-0_reorder_pressure.py --main_dir $main_dir