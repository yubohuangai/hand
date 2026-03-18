main_dir='/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/subject_10/yi_calib'


echo "--------------------------------"
echo "1-1-1_detect_corners_from_imgdir.py"
python 1-1-1_detect_corners_from_imgdir.py --main_dir $main_dir


echo "--------------------------------"
echo "1-2-1_Calib_MV_RGB.py"
# python 1-2-1_Calib_MV_RGB.py --main_dir $main_dir
python 1-2-3_Calib_MV_RGB.py --main_dir $main_dir



