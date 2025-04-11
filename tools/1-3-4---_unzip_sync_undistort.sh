main_dir="/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Jun"
time_delay_ls="[0, 2, 2, 2, 2, 2]"

echo "--------------------------------"
echo "1-0-1_zip_to_png.py"
python 1-0-1_zip_to_png.py --main_dir $main_dir

echo "--------------------------------"
echo "1-0-2_mp4_to_jpg_timestamp.py"
python 1-0-2_mp4_to_jpg_timestamp.py --main_dir $main_dir 

# echo "--------------------------------"
# echo "1-2-0_sync_k4a.py"
# python 1-2-0_sync_k4a.py --main_dir $main_dir --time_delay_ls $time_delay_ls

# echo "--------------------------------"
# echo "1-3-1_undistort_k4a_imgdir.py"
# python 1-3-1_undistort_k4a_imgdir.py --main_dir $main_dir

# echo "--------------------------------"
# echo "1-3-3_undistort_any_imgdir.py"
# python 1-3-3_undistort_any_imgdir.py --main_dir $main_dir

