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
import shutil

from lib_device.HyperParameter import REDIS_IP, REDIS_PORT
from lib_master.ui_designer import Ui_Dialog
from lib_master.redis_helper import RedisHelper, STATUS
from lib_master.preview_dir_img import preview_images

parser = argparse.ArgumentParser()
parser.add_argument('--root_dir', type=str, default='../../data/data_master')
parser.add_argument('--device_num', type=int, default=1)
parser.add_argument('--redis_ip', type=str, default=REDIS_IP)
parser.add_argument('--redis_port', type=int, default=REDIS_PORT)
parser.add_argument('--redis_password', type=str, default='jzhou32')
args = parser.parse_args()


def get_current_time_full():
    return time.strftime("%m-%d %H:%M:%S", time.localtime())

def get_current_time():
    return time.strftime("%H:%M:%S", time.localtime())


class SharedValue:
    def __init__(self):
        self.is_recording = False
        self.is_previewing = False
        self.is_compressing = False
        self.is_deleting = False
        self.recoding_start_time = time.time()
        self.device_num = args.device_num
        self.device_cmd_status = {}
        self.cmd_ls = ['record', 'preview', 'compress', 'delete', 'restart']
        for cmd in self.cmd_ls:
            self.device_cmd_status[cmd] = []
            for i in range(self.device_num):
                self.device_cmd_status[cmd].append('done')
        self.preview_process = None

        self.resolution = 1080
        self.fps = 30
        self.preview_interval = 30
        self.preview_counter = 0
        self.preview_dir = None
        self.compress_start_time = time.time()
        self.compress_temp_wait = True
        self.num_k4a = 6
        self.num_rs = 1
        self.do_save_ir = False
        self.do_save_origin_depth = False
        self.do_save_aligned_depth = True
        self.do_del_src = True
        self.do_rectify_depth = False


SV = SharedValue()


def color_mapping(s):
    s = s.replace('new', '<font color="blue">new</font>')
    s = s.replace('stop', '<font color="blue">stop</font>')
    s = s.replace('done', '<font color="green">done</font>')
    s = s.replace('error', '<font color="red">error</font>')
    s = s.replace('restart', '<font color="red">restart</font>')
    s = s.replace('warning', '<font color="orange">warning</font>')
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

        self.setup_checkbox()
        self.click_checkbox_1080p()
        self.click_checkbox_30hz()
        self.setup_spinbox()

    def format_log(self, log, device="master"):
        log = color_mapping(log)
        time_str = get_current_time()
        text = f'{time_str} [{device}] {log}'
        self.logText.append(text)

    def setup_checkbox(self):
        self.checkBox_720p.stateChanged.connect(self.click_checkbox_720p)
        self.checkBox_1080p.stateChanged.connect(self.click_checkbox_1080p)
        self.checkBox_1440p.stateChanged.connect(self.click_checkbox_1440p)
        self.checkBox_1536p.stateChanged.connect(self.click_checkbox_1536p)
        self.checkBox_2160p.stateChanged.connect(self.click_checkbox_2160p)
        self.checkBox_3072p.stateChanged.connect(self.click_checkbox_3072p)

        self.checkBox_5hz.stateChanged.connect(self.click_checkbox_5hz)
        self.checkBox_15hz.stateChanged.connect(self.click_checkbox_15hz)
        self.checkBox_30hz.stateChanged.connect(self.click_checkbox_30hz)

        self.checkBox_30hz.setChecked(True)
        self.checkBox_1080p.setChecked(True)


        # self.checkBox_save_ir.setText(QCoreApplication.translate("Dialog", u"IR", None))
        # self.checkBox_origin_depth.setText(QCoreApplication.translate("Dialog", u"Origin Depth", None))
        # self.checkBox_aligned_depth.setText(QCoreApplication.translate("Dialog", u"Aligned Depth", None))

        self.checkBox_save_ir.stateChanged.connect(self.click_checkbox_save_ir)
        self.checkBox_origin_depth.stateChanged.connect(self.click_checkbox_origin_depth)
        self.checkBox_aligned_depth.stateChanged.connect(self.click_checkbox_aligned_depth)
        self.checkBox_aligned_depth.stateChanged.connect(self.click_checkbox_aligned_depth)
        self.checkBox_del_src.stateChanged.connect(self.click_checkbox_del_src)
        self.checkBox_rectify_depth.stateChanged.connect(self.click_checkbox_rectify_depth)
        self.checkBox_save_ir.setChecked(False)
        self.checkBox_origin_depth.setChecked(False)
        self.checkBox_aligned_depth.setChecked(True)
        self.checkBox_del_src.setChecked(True)
        self.checkBox_rectify_depth.setChecked(False)

    def click_checkbox_720p(self):
        if self.checkBox_720p.isChecked():
            SV.resolution = '720p'
            self.checkBox_1080p.setChecked(False)
            self.checkBox_1440p.setChecked(False)
            self.checkBox_1536p.setChecked(False)
            self.checkBox_2160p.setChecked(False)
            self.checkBox_3072p.setChecked(False)
            self.redis_helper.send_resolution(SV.resolution)
    
    def click_checkbox_1080p(self):
        if self.checkBox_1080p.isChecked():
            SV.resolution = '1080p'
            self.checkBox_720p.setChecked(False)
            self.checkBox_1440p.setChecked(False)
            self.checkBox_1536p.setChecked(False)
            self.checkBox_2160p.setChecked(False)
            self.checkBox_3072p.setChecked(False)
            self.redis_helper.send_resolution(SV.resolution)

    def click_checkbox_1440p(self):
        if self.checkBox_1440p.isChecked():     
            SV.resolution = '1440p'
            self.checkBox_720p.setChecked(False)
            self.checkBox_1080p.setChecked(False)
            self.checkBox_1536p.setChecked(False)
            self.checkBox_2160p.setChecked(False)
            self.checkBox_3072p.setChecked(False)
            self.redis_helper.send_resolution(SV.resolution)

    def click_checkbox_1536p(self):
        if self.checkBox_1536p.isChecked():
            SV.resolution = '1536p'
            self.checkBox_720p.setChecked(False)
            self.checkBox_1080p.setChecked(False)
            self.checkBox_1440p.setChecked(False)
            self.checkBox_2160p.setChecked(False)
            self.checkBox_3072p.setChecked(False)
            self.redis_helper.send_resolution(SV.resolution)

    def click_checkbox_2160p(self):
        if self.checkBox_2160p.isChecked():
            SV.resolution = '2160p'
            self.checkBox_720p.setChecked(False)
            self.checkBox_1080p.setChecked(False)
            self.checkBox_1440p.setChecked(False)
            self.checkBox_1536p.setChecked(False)
            self.checkBox_3072p.setChecked(False)
            self.redis_helper.send_resolution(SV.resolution)

    def click_checkbox_3072p(self):
        if self.checkBox_3072p.isChecked():
            SV.resolution = '3072p'
            self.checkBox_720p.setChecked(False)
            self.checkBox_1080p.setChecked(False)
            self.checkBox_1440p.setChecked(False)
            self.checkBox_1536p.setChecked(False)
            self.checkBox_2160p.setChecked(False)
            self.redis_helper.send_resolution(SV.resolution)

    def click_checkbox_5hz(self):
        if self.checkBox_5hz.isChecked():
            SV.fps = 5
            self.checkBox_15hz.setChecked(False)
            self.checkBox_30hz.setChecked(False)
            self.redis_helper.send_fps(SV.fps)

    def click_checkbox_15hz(self):
        if self.checkBox_15hz.isChecked():
            SV.fps = 15
            self.checkBox_5hz.setChecked(False)
            self.checkBox_30hz.setChecked(False)
            self.redis_helper.send_fps(SV.fps)

    def click_checkbox_30hz(self):
        if self.checkBox_30hz.isChecked():
            SV.fps = 30
            self.checkBox_5hz.setChecked(False)
            self.checkBox_15hz.setChecked(False)
            self.redis_helper.send_fps(SV.fps)

    def click_checkbox_save_ir(self):
        SV.do_save_ir = self.checkBox_save_ir.isChecked()
        self.redis_helper.send_do_save_ir(SV.do_save_ir)

    def click_checkbox_origin_depth(self):
        SV.do_save_origin_depth = self.checkBox_origin_depth.isChecked()
        self.redis_helper.send_do_save_origin_depth(SV.do_save_origin_depth)
        
    def click_checkbox_aligned_depth(self):
        SV.do_save_aligned_depth = self.checkBox_aligned_depth.isChecked()
        self.redis_helper.send_do_save_aligned_depth(SV.do_save_aligned_depth)

    def click_checkbox_del_src(self):
        SV.do_del_src = self.checkBox_del_src.isChecked()
        self.redis_helper.send_do_del_src(SV.do_del_src)

    def click_checkbox_rectify_depth(self):
        SV.do_rectify_depth = self.checkBox_rectify_depth.isChecked()
        self.redis_helper.send_do_rectify_depth(SV.do_rectify_depth)

    def setup_buttons(self):
        self.recordButton.clicked.connect(self.click_record)
        self.markButton.clicked.connect(self.click_mark)
        self.compressButton.clicked.connect(self.click_compress)
        self.previewButton.clicked.connect(self.click_preview)
        self.deleteButton.clicked.connect(self.click_delete)
        self.restartBotton.clicked.connect(self.click_restart)

    def setup_spinbox(self):
        self.spinBox_preview_interval.setValue(SV.preview_interval)
        self.spinBox_num_k4a.setValue(6)
        self.spinBox_preview_interval.valueChanged.connect(self.click_spinbox_preview_interval)
        self.spinBox_num_k4a.valueChanged.connect(self.click_spinbox_num_k4a)

    def click_spinbox_preview_interval(self):
        SV.preview_interval = self.spinBox_preview_interval.value()
        
    def click_spinbox_num_k4a(self):
        SV.num_k4a = self.spinBox_num_k4a.value()

    def temporate_disable_button(self, button, time=2000):
        button.setEnabled(False)
        fn = lambda: button.setEnabled(True)
        PySide6.QtCore.QTimer.singleShot(time, fn)

    def disable_all_button(self):
        self.recordButton.setEnabled(False)
        self.markButton.setEnabled(False)
        self.compressButton.setEnabled(False)
        self.previewButton.setEnabled(False)
        self.deleteButton.setEnabled(False)
        self.restartBotton.setEnabled(False)
    
    def enable_all_button(self):
        self.recordButton.setEnabled(True)
        self.markButton.setEnabled(True)
        self.compressButton.setEnabled(True)
        self.previewButton.setEnabled(True)
        self.deleteButton.setEnabled(True)
        self.restartBotton.setEnabled(True)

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
        self.redis_helper.send_dir_name(dir_name)

    def setup_recording_timer(self):
        SV.recoding_start_time = time.time() + 4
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
            dir_name = self.dirnameText.toPlainText()
            self.format_log(f'new: record in {dir_name}')
            self.redis_helper.send_command('record')
            self.setup_recording_timer()
        else:
            self.recordButton.setText('Record')
            self.recording_timer.stop()
            self.redis_helper.update_command('record', 'stop')
            self.format_log('stop: record')

    def click_compress(self):
        self.temporate_disable_button(self.compressButton)
        SV.is_compressing = not SV.is_compressing
        if SV.is_compressing:
            self.redis_helper.send_preview_interval(SV.preview_interval)
            self.preview_counter = 0
            dir_name = self.dirnameText.toPlainText()
            dir_name = os.path.join(args.root_dir, dir_name)
            self.preview_dir = os.path.join(dir_name, 'preview')

            self.send_dir_name()
            os.makedirs(self.preview_dir, exist_ok=True)

            self.compressButton.setText('Stop')
            self.redis_helper.send_command('compress')
            self.format_log(f'new: compress in {dir_name}')
            self.setup_compress_timer()
            
        else:
            self.compressButton.setText('Compress')

            self.redis_helper.update_command('compress', 'stop')
            self.format_log('stop: compress')
            self.compress_timer.stop()
    def setup_compress_timer(self):
        self.compress_timer = PySide6.QtCore.QTimer()
        self.compress_timer.timeout.connect(self.update_compress_time)
        self.compress_timer.start(1000 / 30 * SV.preview_interval)
    def update_compress_time(self):
        if SV.is_compressing:

            is_done_ls = np.zeros(SV.device_num, dtype=bool)
            for i in range(SV.device_num):
                if not is_done_ls[i]:
                    status = self.redis_helper.get_device_status('compress', i)
                    if status in ['done', 'error', 'stop']:
                        is_done_ls[i] = True

            if SV.compress_temp_wait:
                time.sleep(1)
                SV.compress_temp_wait = False
            self.save_k4a_preview_img()
            self.save_rs_preview_img()

            if is_done_ls.all():
                self.compress_timer.stop()
                self.compressButton.setText('Compress')
                SV.is_compressing = False
                self.preview_counter = 0
                SV.compress_temp_wait = True
                self.redis_helper.clear_queue('pv_rgb')

    def save_k4a_preview_img(self):
        len_ls = self.redis_helper.len_queue_ls('k4a_pv_rgb')
        len_ls = np.array(len_ls)

        if len(len_ls) > SV.num_k4a:
            SV.num_k4a = len(len_ls)

        if len(len_ls) == SV.num_k4a and len_ls.all() > 0:
            img_ls = self.redis_helper.de_queue_ls('k4a_pv_rgb')
            h = int(np.ceil(np.sqrt(len(img_ls))))
            w = int(np.ceil(len(img_ls) / h))
            img_h, img_w = img_ls[0].shape[:2]

            dummy_img = np.zeros((img_h, img_w, 3), dtype=np.uint8)
            for i in range(w*h - len(img_ls)):
                img_ls.append(dummy_img)

            all_img_ls = []
            for i in range(h):
                h_img_ls = []
                for j in range(w):
                    h_img_ls.append(img_ls[i*w+j])
                h_img_ls = np.concatenate(h_img_ls, axis=1)
                all_img_ls.append(h_img_ls)
            all_img_ls = np.concatenate(all_img_ls, axis=0)
            all_img_ls = cv2.cvtColor(all_img_ls, cv2.COLOR_RGB2BGR)
            path = os.path.join(self.preview_dir, f'k4a_{self.preview_counter * SV.preview_interval}.png')
            cv2.imwrite(path, all_img_ls)
            cv2.waitKey(1)
            self.preview_counter += 1

    def save_rs_preview_img(self):
        len_ls = self.redis_helper.len_queue_ls('rs_pv_rgb')
        len_ls = np.array(len_ls)

        if len(len_ls) > SV.num_rs:
            SV.num_rs = len(len_ls)

        if len(len_ls) == SV.num_rs and len_ls.all() > 0:
            img_ls = self.redis_helper.de_queue_ls('rs_pv_rgb')
            h = int(np.ceil(np.sqrt(len(img_ls))))
            w = int(np.ceil(len(img_ls) / h))
            img_h, img_w = img_ls[0].shape[:2]

            dummy_img = np.zeros((img_h, img_w, 3), dtype=np.uint8)
            for i in range(w*h - len(img_ls)):
                img_ls.append(dummy_img)

            all_img_ls = []
            for i in range(h):
                h_img_ls = []
                for j in range(w):
                    h_img_ls.append(img_ls[i*w+j])
                h_img_ls = np.concatenate(h_img_ls, axis=1)
                all_img_ls.append(h_img_ls)
            all_img_ls = np.concatenate(all_img_ls, axis=0)
            all_img_ls = cv2.cvtColor(all_img_ls, cv2.COLOR_RGB2BGR)
            path = os.path.join(self.preview_dir, f'rs_{self.preview_counter * SV.preview_interval}.png')
            cv2.imwrite(path, all_img_ls)
            cv2.waitKey(1)
            self.preview_counter += 1

    def click_preview(self):
        self.disable_all_button()

        dir_name = self.dirnameText.toPlainText()
        title = f'preview: {dir_name} (press q to exit)'
        dir_name = os.path.join(args.root_dir, dir_name)
        preview_dir = os.path.join(dir_name, 'preview')
        
        success = preview_images(preview_dir, window_name=title)
        if not success:
            self.format_log(f'warning: no preview images in {dir_name}')

        self.enable_all_button()

    def click_mark(self):
        self.temporate_disable_button(self.markButton)
        
        mark_text = self.markText.toPlainText()
        record_time = time.time() - SV.recoding_start_time
        record_time = f"{int(record_time/60):02d}:{int(record_time%60):02d}"
        mark_text = f"{record_time}_{mark_text}"

        dir_name = self.dirnameText.toPlainText()
        dir_name = os.path.join(args.root_dir, dir_name)
        mark_text = os.path.join(dir_name, mark_text)
        mark_text = mark_text.replace(':', '-')
        os.makedirs(dir_name, exist_ok=True)
        with open(mark_text, 'w') as f:
            f.write(mark_text)
        self.format_log(f'mark: {mark_text}')

    def click_delete(self):
        self.deleteButton.setEnabled(False)
        SV.is_deleting = True
        self.send_dir_name()
        self.redis_helper.send_command('delete')
        dir_name = self.dirnameText.toPlainText()
        self.format_log(f'delete {dir_name}')
        self.setup_delete_timer()

        dir_name = self.dirnameText.toPlainText()
        dir_name = os.path.join(args.root_dir, dir_name)
        if os.path.exists(dir_name):
            shutil.rmtree(dir_name)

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


def preview_data():
    redis_helper = RedisHelper(is_init=False)

    while True:
        is_all_done = np.zeros(SV.device_num, dtype=bool)
        for i in range(SV.device_num):
            status = redis_helper.get_device_status('preview', i)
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
