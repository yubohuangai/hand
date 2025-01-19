import sys
import PySide6
import os
import time
import pandas as pd
import numpy as np
import cv2
from collections import defaultdict
import multiprocessing
import argparse

from lib_master.ui_designer import Ui_Dialog
from lib_master.redis_helper import RedisHelper, STATUS

parser = argparse.ArgumentParser()
parser.add_argument('--root_dir', type=str, default='./data_master')
parser.add_argument('--device_num', type=int, default=1)
parser.add_argument('--redis_ip', type=str, default='142.244.62.123')
parser.add_argument('--redis_port', type=int, default=6379)
parser.add_argument('--redis_password', type=str, default='jzhou32')
args = parser.parse_args()


def get_current_time_full():
    return time.strftime("%m-%d %H:%M:%S", time.localtime())

def get_current_time():
    return time.strftime("%H:%M:%S", time.localtime())


class SharedValue:
    def __init__(self):
        self.is_recording = False
        self.is_replaying = False
        self.is_compressing = False
        self.is_deleting = False
        self.recoding_start_time = time.time()
        self.device_num = args.device_num
        self.device_cmd_status = {}
        self.cmd_ls = ['record', 'replay', 'compress', 'delete', 'restart']
        for cmd in self.cmd_ls:
            self.device_cmd_status[cmd] = []
            for i in range(self.device_num):
                self.device_cmd_status[cmd].append('done')
        self.replay_process = None
SV = SharedValue()


def color_mapping(s):
    s = s.replace('new', '<font color="blue">new</font>')
    s = s.replace('stop', '<font color="blue">stop</font>')
    s = s.replace('done', '<font color="green">done</font>')
    s = s.replace('error', '<font color="red">error</font>')
    s = s.replace('restart', '<font color="red">restart</font>')
    return s


class MainApp(PySide6.QtWidgets.QDialog, Ui_Dialog):
    def __init__(self):
        super(MainApp, self).__init__()
        self.setupUi(self)
        self.setStyleSheet("QDialog  {background-color: #D3D3D3; }")
        self.setWindowTitle("Device Control")

        self.redis_helper = RedisHelper(
            num_devices=SV.device_num,
            redis_ip=args.redis_ip,
            redis_port=args.redis_port,
            redis_password=args.redis_password
        )
        self.redis_helper.set_master_time(get_current_time())
        
        self.setup_buttons()
        self.setup_date_timer()
        self.setup_recording_timer()
        self.setup_device_status_timer()
        self.setup_device_system_status_timer()
    def format_log(self, log, device="master"):
        log = color_mapping(log)
        time_str = get_current_time()
        text = f'{time_str} [{device}] {log}'
        self.logText.append(text)

    def setup_buttons(self):
        self.recordButton.clicked.connect(self.click_record)
        self.markButton.clicked.connect(self.click_mark)
        self.compressButton.clicked.connect(self.click_compress)
        self.replayButton.clicked.connect(self.click_replay)
        self.deleteButton.clicked.connect(self.click_delete)
        self.restartBotton.clicked.connect(self.click_restart)

    def temporate_disable_button(self, button, time=2000):
        button.setEnabled(False)
        fn = lambda: button.setEnabled(True)
        PySide6.QtCore.QTimer.singleShot(time, fn)

    def setup_date_timer(self):
        self.update_date()
        self.date_timer = PySide6.QtCore.QTimer()
        self.date_timer.timeout.connect(self.update_date)
        self.date_timer.start(1000)
    def update_date(self):
        self.dateText.setText(PySide6.QtCore.QDateTime.currentDateTime().toString("yyyy-MM-dd hh:mm"))

    def setup_device_status_timer(self):
        self.device_status_timer = PySide6.QtCore.QTimer()
        self.device_status_timer.timeout.connect(self.update_device_status)
        self.device_status_timer.start(1000)
    def update_device_status(self):
        for cmd in SV.cmd_ls:
            device_status = []
            is_changed = False
            for i in range(SV.device_num):
                device_status.append(self.redis_helper.get_device_status(cmd, i))
                if device_status[i] != SV.device_cmd_status[cmd][i]:
                    if device_status[i] in ['done', 'error', 'stop']:
                        device_log = self.redis_helper.get_device_log(cmd, i)
                        if device_log is not None and device_log != '':
                            self.format_log(device_log, f'device_{i}')
                    is_changed = True

            if is_changed:
                device_status_str = str(device_status)
                device_status_str = device_status_str.replace('\'', '')
                print(device_status_str)
                self.format_log(device_status_str, f'{cmd}')
            SV.device_cmd_status[cmd] = device_status
    

    def setup_device_system_status_timer(self):
        self.device_system_status_timer = PySide6.QtCore.QTimer()
        self.device_system_status_timer.timeout.connect(self.update_device_system_status)
        self.device_system_status_timer.start(1000)
    def update_device_system_status(self):
        device_system_status = self.redis_helper.get_device_system_status()
        status_dict = defaultdict(list)
        for i in range(SV.device_num):
            if device_system_status[i] is not None:
                status_dict['cpu(%)'].append(device_system_status[i]['cpu_percent'])
                status_dict['memory(gb)'].append(device_system_status[i]['memory']['available'])
                status_dict['disk(gb)'].append(device_system_status[i]['disk']['free'])
        df = pd.DataFrame(status_dict)
        df = df.T
        text = df.to_html()
        self.statusText.setHtml(text)

    def send_dir_name(self):
        dir_name = self.dirnameText.toPlainText()
        print(dir_name)
        self.redis_helper.send_dir_name(dir_name)

    def setup_recording_timer(self):
        SV.recoding_start_time = time.time()
        self.recording_timer = PySide6.QtCore.QTimer()
        self.recording_timer.timeout.connect(self.update_recording_time)
        self.recording_timer.start(1000)

    def update_recording_time(self):
        if SV.is_recording:
            time_diff = time.time() - SV.recoding_start_time
            info = f"{int(time_diff/60):02d}:{int(time_diff%60):02d}"
            if time_diff < 3600: # black
                self.timeText.setStyleSheet("color: black;")
                self.timeText.setText(info)
            else: # red
                self.timeText.setStyleSheet("color: red;")
                self.timeText.setText(info)


    def click_record(self):
        self.temporate_disable_button(self.recordButton)

        SV.is_recording = not SV.is_recording
        if SV.is_recording:
            self.recordButton.setText('Stop')
            self.send_dir_name()
            self.redis_helper.send_command('record')
            self.format_log('new: record')
            self.setup_recording_timer()
        else:
            self.recordButton.setText('Record')
            self.recording_timer.stop()
            self.redis_helper.update_command('record', 'stop')
            self.format_log('stop: record')

    def click_compress(self):
        self.temporate_disable_button(self.compressButton)
        SV.is_compressing = not SV.is_compressing
        print(SV.is_compressing)
        if SV.is_compressing:
            self.compressButton.setText('Stop')
            self.redis_helper.send_command('compress')
            self.format_log('new: compress')
            self.setup_compress_timer()
        else:
            self.compressButton.setText('Compress')
            self.redis_helper.update_command('compress', 'stop')
            self.format_log('stop: compress')
            self.compress_timer.stop()
    def setup_compress_timer(self):
        self.compress_timer = PySide6.QtCore.QTimer()
        self.compress_timer.timeout.connect(self.update_compress_time)
        self.compress_timer.start(1000)
    def update_compress_time(self):
        if SV.is_compressing:
            is_done_ls = np.zeros(SV.device_num, dtype=bool)
            for i in range(SV.device_num):
                if not is_done_ls[i]:
                    status = self.redis_helper.get_device_status('compress', i)
                    if status in ['done', 'error', 'stop']:
                        is_done_ls[i] = True
            if is_done_ls.all():
                self.compress_timer.stop()
                self.compressButton.setText('Compress')
                SV.is_compressing = False

    def click_replay(self):
        self.temporate_disable_button(self.replayButton)

        SV.is_replaying = not SV.is_replaying
        if SV.is_replaying:
            self.replayButton.setText('Stop')
            self.send_dir_name()
            self.redis_helper.send_command('replay')
            self.replay_process = multiprocessing.Process(target=replay_data)
            self.replay_process.start()
            self.setup_replay_timer()
            self.format_log('new: replay')
        else:
            self.replayButton.setText('Replay')
            self.redis_helper.update_command('replay', 'stop')
            if self.replay_process is not None:
                if self.replay_process.is_alive():
                    self.replay_process.terminate()
                    self.replay_process = None
            self.format_log('stop: replay')

    def setup_replay_timer(self):
        self.replay_timer = PySide6.QtCore.QTimer()
        self.replay_timer.timeout.connect(self.update_replay_time)
        self.replay_timer.start(1000)
    def update_replay_time(self):
        if SV.is_replaying:
            is_done_ls = np.zeros(SV.device_num, dtype=bool)
            for i in range(SV.device_num):
                if not is_done_ls[i]:
                    status = self.redis_helper.get_device_status('replay', i)
                    if status in ['done', 'error', 'stop']:
                        is_done_ls[i] = True
            if is_done_ls.all():
                self.replay_timer.stop()
                self.replayButton.setText('Replay')
                SV.is_replaying = False

    def click_mark(self):
        self.temporate_disable_button(self.markButton)
        
        mark_text = self.markText.toPlainText()
        record_time = time.time() - SV.recoding_start_time
        record_time = f"{int(record_time/60):02d}:{int(record_time%60):02d}"
        mark_text = f"{record_time}-{mark_text}"

        dir_name = self.dirnameText.toPlainText()
        dir_name = os.path.join(args.root_dir, dir_name)
        mark_text = os.path.join(dir_name, mark_text)
        os.makedirs(dir_name, exist_ok=True)
        os.system(f"touch {mark_text}")
        self.format_log(f'mark: {mark_text}')

    def click_delete(self):
        self.deleteButton.setEnabled(False)
        SV.is_deleting = True
        self.redis_helper.send_command('delete')
        self.format_log('delete')
        self.setup_delete_timer()

        dir_name = self.dirnameText.toPlainText()
        dir_name = os.path.join(args.root_dir, dir_name)
        if os.path.exists(dir_name):
            os.system(f'rm -rf {dir_name}')

    def setup_delete_timer(self):
        self.delete_timer = PySide6.QtCore.QTimer()
        self.delete_timer.timeout.connect(self.update_delete_time)
        self.delete_timer.start(1000)
    def update_delete_time(self):
        if SV.is_deleting:
            self.delete_timer.stop()
            self.deleteButton.setEnabled(True)
            SV.is_deleting = False

    def click_restart(self):
        self.temporate_disable_button(self.restartBotton)
        self.redis_helper.send_command('restart')
        self.format_log('restart after 3 seconds')

        def fn():
            app.quit()
            os.execl(sys.executable, sys.executable, *sys.argv)
        PySide6.QtCore.QTimer.singleShot(3000, fn)


def replay_data():
    redis_helper = RedisHelper(is_init=False)
    while True:
        is_all_done = np.zeros(SV.device_num, dtype=bool)
        for i in range(SV.device_num):
            status = redis_helper.get_device_status('replay', i)
            if status == 'running':
                img_i = redis_helper.get_device_data(i)
                if img_i is not None:
                    cv2.imshow(f'device_{i}', img_i)
                    cv2.waitKey(1)
            elif status in ['done', 'error', 'stop']:
                is_all_done[i] = True
        if is_all_done.all():
            break
        time.sleep(0.1)
    cv2.destroyAllWindows()
    

if __name__ == '__main__':
    app = PySide6.QtWidgets.QApplication(sys.argv)
    main_app = MainApp()
    main_app.show()
    sys.exit(app.exec())
