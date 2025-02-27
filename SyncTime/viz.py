import os
import numpy as np

from lib_timesync.video import load_images_and_timestamps_from_video, cvt_img_to_video
from lib_timesync.validation import plot_error_hist, plot_error_scatter


FPS = 30

def sync_video(video_path_ls, time_diff_ls):

    timeline_ls = []
    imgs_ls = []
    for video_path, time_diff in zip(video_path_ls, time_diff_ls):
        images, timestamps = load_images_and_timestamps_from_video(video_path, compress_ratio=0.25)
        timeline = timestamps * time_diff[0] + time_diff[1]
        timeline_ls.append(timeline)
        imgs_ls.append(images)

    # region [find shared time period]
    t_min_ls = [timeline.min() for timeline in timeline_ls]
    t_max_ls = [timeline.max() for timeline in timeline_ls]
    t_min_ls = np.array(t_min_ls)
    t_max_ls = np.array(t_max_ls)

    start_time = t_min_ls.max()
    end_time = t_max_ls.min()

    share_timeline = []
    for i, timeline in enumerate(timeline_ls):
        mask = (timeline >= start_time) & (timeline <= end_time)
        share_timeline.append(timeline[mask])
    # endregion


    best_timeline = []
    frame_time = 1/FPS
    time_searcher = np.arange(-frame_time/4, frame_time/4, 0.001)
    i = start_time + frame_time/2
    while True:
        ts = i + time_searcher

        tf_ls = []
        for timeline in timeline_ls:
            mask = np.logical_and(timeline > i - frame_time, timeline < i + frame_time)
            tl = timeline[mask]
            tf = np.abs(ts[:, None] - tl[None, :])
            tf = tf.min(axis=1)
            tf_ls.append(tf)
        tf_all = np.stack(tf_ls, axis=0)
        tf_all = np.sqrt((tf_all**2).sum(axis=0))

        best_time = ts[np.argmin(tf_all)]
        best_timeline.append(best_time)
        i = best_time + frame_time
        if i > end_time:
            break

    
    sync_img_ls = []
    sync_error_ls = []
    for i, t in enumerate(best_timeline):
        img_ls = []
        error_ls = []
        for j, timeline in enumerate(timeline_ls):
            diff = np.abs(timeline - t)
            idx = np.argmin(diff)
            img_ls.append(imgs_ls[j][idx])
            error_ls.append(diff[idx])

        
        img1 = np.hstack([img_ls[0], img_ls[1]])
        img2 = np.hstack([img_ls[2], img_ls[3]])
        img = np.vstack([img1, img2])
        sync_img_ls.append(img)
        error_max = np.array(error_ls).max()
        sync_error_ls.append(error_max)
        
    cvt_img_to_video(sync_img_ls, output_path="sync_video.mp4", fps=30)

    sync_error_ls = np.array(sync_error_ls)
    plot_error_scatter(sync_error_ls, "sync_error_scatter.jpg")


if __name__ == "__main__":
    video_path_ls = [
        # "data/test3/device_0.mkv",
        # "data/test3/device_1.mkv",
        "data/test4/MiPro.mp4",
        "data/test4/Redmi.mp4"
    ]
    time_diff_ls = [
        # [1, -21.233320137254903],
        # [1, -19.699192214285713],
        # [1, -18.030247940947945],
        # [1, -15.217027366255143]
        [1.0000462854552954, 3.1769869490198266],
        [1.0000624995898924, 5.183934808079389],

    ]
    sync_video(video_path_ls, time_diff_ls)