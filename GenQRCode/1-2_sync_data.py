import cv2
import pickle
import numpy as np

from lib.lib_video import load_video_stream
from lib.lib_video import cvt_img_to_video


def clean_data(data_seq):
    data_seq_cleaned = []
    for data in data_seq:
        if data != None:
            if data[0] == 0:
                data = None
        data_seq_cleaned.append(data)

    return data_seq_cleaned

def pickup_change_point(data_seq):
    change_point_ls = []

    is_start = False
    is_changing = False
    accum_changing_index = []
    for i in range(len(data_seq) - 2):
        data_i = data_seq[i]
        data_i1 = data_seq[i + 1]

        # start from non None data
        if data_i != None and not is_start:
            is_start = True
            last_data = data_i
            last_valid_point = i
        elif not is_start:
            continue
        
        print(i)
        print(1)
        if data_i1 != data_i:
            if data_i1 == None:
                is_changing = True
                accum_changing_index.append( (i+i+1)/2 )
            elif data_i == None:
                is_changing = False
                accum_changing_index.append( (i+i+1)/2 )
            else:
                accum_changing_index.append( (i+i+1)/2 )
        else:
            if is_changing:
                accum_changing_index.append( (i+i+1)/2 )
            else:
                accum_changing_index = []
        print(2)

        if len(accum_changing_index) > 0 and not is_changing:
            accum_changing_index = np.array(accum_changing_index)
            change_point = accum_changing_index.mean()
            change_point_ls.append(change_point)
            accum_changing_index = []

    change_point_ls = np.array(change_point_ls)
    return change_point_ls

def sync_data(data_seq_1, data_seq_2, delta_t):
    out_data_seq = []

    for i_1 in range(len(data_seq_1)):
        data_1 = data_seq_1[i_1]
        
        i_2 = i_1 - delta_t
        i_2 = int(i_2)
        if i_2 < 0 or i_2 >= len(data_seq_2):
            data_2 = np.zeros_like(data_1)
        else:
            data_2 = data_seq_2[i_2]

        concat_data = np.concatenate([data_1, data_2], axis=1)
        out_data_seq.append(concat_data)

    return out_data_seq


def concat_data(data_seq_1, data_seq_2):
    out_data_seq = []

    for i in range(len(data_seq_1)):
        data_1 = data_seq_1[i]

        if i >= len(data_seq_2):
            data_2 = np.zeros_like(data_1)
        else:
           data_2 = data_seq_2[i]
    
        concat_data = np.concatenate([data_1, data_2], axis=1)
        out_data_seq.append(concat_data)
    return out_data_seq


if __name__ == "__main__":
    video_1_path = "data/video_1.mp4"
    video_2_path = "data/video_2.mp4"
    data_seq_1_path = "output/data_seq1.pkl"
    data_seq_2_path = "output/data_seq2.pkl"

    image_sequence_1 = load_video_stream(video_1_path)
    image_sequence_2 = load_video_stream(video_2_path)

    with open(data_seq_1_path, "rb") as f:
        data_seq_1 = pickle.load(f)
    with open(data_seq_2_path, "rb") as f:
        data_seq_2 = pickle.load(f)

    data_seq_1 = clean_data(data_seq_1)
    data_seq_2 = clean_data(data_seq_2)

    print(data_seq_1)
    print(data_seq_2)

    change_points_1 = pickup_change_point(data_seq_1)
    change_points_2 = pickup_change_point(data_seq_2)

    delta_t = change_points_1 - change_points_2
    delta_t = delta_t.mean()
    
    print(delta_t)

    sync_data = sync_data(image_sequence_1, image_sequence_2, delta_t)
    cvt_img_to_video(sync_data, "output/sync_data.mp4", fps=30)

    concat_data = concat_data(image_sequence_1, image_sequence_2)
    cvt_img_to_video(concat_data, "output/concat_data.mp4", fps=30)
