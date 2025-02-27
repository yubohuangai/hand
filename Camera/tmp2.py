from pymediainfo import MediaInfo


def get_mkv_info(mkv_path):
    info = MediaInfo.parse(mkv_path)
    for track in info.tracks:
        print('track type: ', track.track_type)
        for k, v in track.to_data().items():
            print('\t', k, v)


get_mkv_info(r"C:\JunZhou\project\data\device_k4a_0\xxx\000050215012\2025-02-10_18-11-32.mkv")

