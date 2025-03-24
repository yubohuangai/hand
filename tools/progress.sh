
tools:
    # decode images
    1-0-1_zip_to_png.py
    1-0-2_mp4_to_jpg_timestamp.py

SyncTime:
    # sync k4a
    1-2-0_sync_k4a.py (depth, rgb) .sync
    
    # sync other camera to k4a
    1-1-1_fast_cal_time_factor_imgdir (each camera) 
    1-2-1_match_img.py (each camera) .sync

    # sync pressure to k4a
    3-1-0_crop_led.py (k4a 2)
    3-2-0_cal_LED_rel_red
    3-3-0_revise_pressure_k4a.py (each pressure) .revised.txt
    3-4-0_sync_pressure_k4a.py (all pressure) .sync.txt


tools:
    # undistort
    1-3-1_undistort_k4a_imgdir.py (rgb depth w/o fisheye)

    # split
    1-4-0_split_imgdir.py
    1-6-0_split_pressure.py

Hand
    WiLoR:
        1-0-0_detect_hand.py only k4a

    OptimHandMesh:
        1-0-0_triangulate_pt3d.py
        1-1_init_mano.py
        1-3-1_optim_mano_pose.py
        # 1-3-2_viz_check.py


Object:
    SAM2:
        1-2-0_get_1st_frames.py
        1-2-1_run_multi-imgdir.py

