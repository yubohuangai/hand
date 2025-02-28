import sys
import cv2
import av
import os
import numpy as np
import threading
import time
import argparse
import multiprocessing
import pyrealsense2 as rs
import shutil
import traceback
import glob
import psutil

from lib_device.HyperParameter import REDIS_IP, REDIS_PORT
from lib_device.redis_helper import RedisHelper
from lib_device.launch_rs import RealSenseRecorder
from lib_device.compress_rs import compress_rs
from lib_device.check_file import get_folder_size

parser = argparse.ArgumentParser()
parser.add_argument('--device_id', type=int, default=0)
parser.add_argument('--root_dir', type=str, default=r'../../data/device_rs')
parser.add_argument('--redis_ip', type=str, default=REDIS_IP)
parser.add_argument('--redis_port', type=int, default=REDIS_PORT)
parser.add_argument('--redis_password', type=str, default='jzhou32')
parser.add_argument('--master_delay', type=int, default=2)
parser.add_argument('--is_delete_src', action='store_false', default=True)
args = parser.parse_args()
args.root_dir = args.root_dir + f'_{args.device_id}'


def get_current_time():
    return time.strftime('%Y-%m-%d_%H-%M-%S', time.localtime(time.time()))


class DeviceMain:
    def __init__(self, device_id):
        print(f'launch device {device_id}')
        print(f'camera: Realsense D435')
        self.device_id = device_id
        self.redis_helper = RedisHelper(
            device_id=self.device_id,
            redis_ip=args.redis_ip,
            redis_port=args.redis_port,
            redis_password=args.redis_password
        )

        self.record_sub_thread = None
        self.compress_sub_process = None
        self.delete_sub_process = None
        self.system_status = None
        self.has_master = False

    def thread_run(self, fn):
        th = threading.Thread(target=fn)
        th.start()
        return th

    def process_run(self, fn):
        ps = multiprocessing.Process(target=fn)
        ps.start()
        return ps

    def system_status_check(self):
        self.is_running = True
        while self.is_running:
            # Get CPU usage percentage
            cpu_percent = psutil.cpu_percent(interval=1)
            
            # Get memory usage
            memory = psutil.virtual_memory()
            memory_percent = memory.percent
            
            # Get disk usage
            disk = psutil.disk_usage('/')
            disk_percent = disk.percent

            system_status = {
                'cpu_percent': f'{cpu_percent:.1f}',
                'memory_percent': f'{memory_percent:.1f}',
                'disk_percent': f'{disk_percent:.1f}',
                # Additional detailed info
                'memory': {
                    'total': f'{memory.total / (1024 ** 3):.1f}',
                    'available': f'{memory.available / (1024 ** 3):.1f}',
                    'used': f'{memory.used / (1024 ** 3):.1f}'
                },
                'disk': {
                    'total': f'{disk.total / (1024 ** 3):.1f}',
                    'used': f'{disk.used / (1024 ** 3):.1f}',
                    'free': f'{disk.free / (1024 ** 3):.1f}'
                }
            }
            
            self.system_status = system_status

    def run(self):
        self.is_running = True
        self.system_status_thread = self.thread_run(self.system_status_check)

        try:
            while self.is_running:
                for cmd in self.redis_helper.command:
                    status = self.redis_helper.recv_command(cmd)
                    if status == 'new':
                        self.redis_helper.update_command(cmd, 'running')
                        self.run_cmd(cmd)

                    if status == 'stop':
                        self.redis_helper.update_command(cmd, 'running')
                        self.stop_cmd(cmd)

                if self.system_status is not None:
                    self.redis_helper.send_system_status(self.system_status)
                    self.system_status = None

                time.sleep(0.1)
        except KeyboardInterrupt:
            print("\nCtrl+C detected, shutting down gracefully...")
            self.atexit()

    def atexit(self):
        self.is_running = False
        if self.system_status_thread is not None:
            self.system_status_thread.join()
            self.system_status_thread = None
        if self.record_sub_thread is not None:
            self.stop_record()
        if self.compress_sub_process is not None:
            self.compress_sub_process.terminate() 
        if self.delete_sub_process is not None:
            self.delete_sub_process.terminate()

        sys.exit(0)

    def run_cmd(self, cmd):
        if cmd == 'restart':
            print('restarting')

            if self.record_sub_thread is not None:
                self.stop_record()
                self.record_sub_thread = None
            if self.compress_sub_process is not None:
                self.compress_sub_process.terminate()
                self.compress_sub_process = None
            if self.delete_sub_process is not None:
                self.delete_sub_process.terminate()
                self.delete_sub_process = None

            python = sys.executable
            os.execl(python, python, *sys.argv)
        
        
        if cmd == 'record':
            if self.record_sub_thread is not None:
                if self.record_sub_thread.is_alive():
                    self.redis_helper.send_log('record', 'error', 'record is already running')
                    return
            self.record_sub_thread = self.thread_run(self._record)

        if cmd == 'compress':
            if self.compress_sub_process is not None:
                if self.compress_sub_process.is_alive():
                    self.redis_helper.send_log('compress', 'error', 'compress is already running')
                    return
            self.compress_sub_process = multiprocessing.Process(target=compress)
            self.compress_sub_process.start()

        if cmd == 'delete':
            if self.delete_sub_process is not None:
                if self.delete_sub_process.is_alive():
                    self.redis_helper.send_log('delete', 'error', 'delete is already running')
                    self.redis_helper.update_command('delete', 'error')
                    return
            
            self.delete_sub_process = multiprocessing.Process(target=delete)
            self.delete_sub_process.start()

    def stop_cmd(self, cmd):
        if cmd == 'record':
            print('stop record')
            self.thread_run(self.stop_record)

        if cmd == 'compress':
            print('stop compress')
            if self.compress_sub_process is not None:
                if self.compress_sub_process.is_alive():
                    self.compress_sub_process.terminate()
                    self.compress_sub_process = None
                else:
                    self.redis_helper.send_log('compress', 'warning', 'compress is not running')
                    self.redis_helper.update_command('compress', 'done')
            else:
                self.redis_helper.send_log('compress', 'warning', 'compress is not running')
                self.redis_helper.update_command('compress', 'done')


    def _record(self):
        resolution = self.redis_helper.recv_resolution()
        fps = self.redis_helper.recv_fps()
        if resolution is None or fps is None:
            self.redis_helper.send_log('record', 'error', 'resolution or fps is not set')
            self.redis_helper.update_command('record', 'error')
            raise Exception('resolution or fps is not set')
        
        if resolution == '1080p':
            resolution = (1920, 1080)
        elif resolution == '720p':
            resolution = (1280, 720)
        else:
            self.redis_helper.send_log('record', 'error', 'resolution is not supported')
            self.redis_helper.update_command('record', 'error')
            raise Exception('resolution is not supported')
        
        if fps == '30':
            fps = 30
        else:
            self.redis_helper.send_log('record', 'error', 'fps is not supported')
            self.redis_helper.update_command('record', 'error')
            raise Exception('fps is not supported')
        
        dir_name = self.redis_helper.recv_dir_name()
        dir_name = os.path.join(args.root_dir, dir_name, 'realsense_817412070379', get_current_time()+'.bag')
        pwd = os.getcwd()
        dir_name = os.path.join(pwd, dir_name,)
        os.makedirs(os.path.dirname(dir_name), exist_ok=True)

        self.is_recording = True
        self.record_file_path_ls = [dir_name]
        self.thread_run(self.check_file_size_loop)
        self.recorder = RealSenseRecorder((1280, 720), resolution, fps)
        self.recorder.record(dir_name)

        self.record_file_path_ls = [dir_name]


    def check_file_size_loop(self):
        time.sleep(4)
        size_ls = [0] * len(self.record_file_path_ls)
        while True:
            cur_size_ls = self.check_file_size(self.record_file_path_ls)


            diff_ls = [cur_size_ls[i] - size_ls[i] for i in range(len(size_ls))]
            size_ls = cur_size_ls

            error_id_ls = []
            for i, diff in enumerate(diff_ls):
                if diff == 0:
                    error_id_ls.append(i)

            if len(error_id_ls) > 0:
                error_str = str(error_id_ls)
                self.redis_helper.update_command('record', 'error')
                self.redis_helper.send_log('record', 'error', f'device {error_str} is not recording')
            time.sleep(1)
            
            if not self.is_recording:
                break

        time.sleep(1)

    def after_recording_check(self, file_path_ls):
        size_ls = self.check_file_size(file_path_ls)
        time.sleep(1)
        cur_size_ls = self.check_file_size(file_path_ls)
        diff_ls = [cur_size_ls[i] - size_ls[i] for i in range(len(size_ls))]

        error_id_ls = []
        for i, diff in enumerate(diff_ls):
            if diff != 0:
                error_id_ls.append(i)

        if len(error_id_ls) > 0:
            error_str = str(error_id_ls)
            self.redis_helper.send_log('record', 'error', f'device {error_str} is not stopped')
            return False
        return True
        

    def check_file_size(self, file_path_ls):
        size_ls = []
        for file_path in file_path_ls:
            size = get_folder_size(file_path)
            size_ls.append(size)
        return size_ls

    def stop_record(self):
        self.is_recording = False
        if hasattr(self, 'recorder') and self.recorder is not None:
            self.recorder.stop()
            self.recorder = None

            time.sleep(5)

            flag = self.after_recording_check(self.record_file_path_ls)

            if self.record_sub_thread.is_alive():
                self.record_sub_thread.terminate()
                self.record_sub_thread = None
                self.redis_helper.send_log('record', 'error', 'record is terminated abnormally')
                self.redis_helper.update_command('record', 'error')
            else:
                if flag:
                    file_size = get_folder_size(self.record_file_path_ls[0])
                    if file_size < 10:
                        self.redis_helper.send_log('record', 'warning', f'recording file for device {self.device_id} is too small {file_size} MB')
                    else:
                        self.redis_helper.clear_log('record')
                    self.redis_helper.update_command('record', 'done')
                else:
                    self.redis_helper.send_log('record', 'error', 'record is not stopped')
                    self.redis_helper.update_command('record', 'error')

def compress(is_del_src=args.is_delete_src):
    redis_helper = RedisHelper(args.device_id, 
                               redis_ip=args.redis_ip, 
                               redis_port=args.redis_port, 
                               redis_password=args.redis_password)

    try:
        preview_interval = redis_helper.recv_preview_interval()
        dir_name = redis_helper.recv_dir_name()
        dir_name = os.path.join(args.root_dir, dir_name)
        dir_name = os.path.join(dir_name, 'realsense_817412070379')
        pwd = os.getcwd()
        dir_name = os.path.join(pwd, dir_name)
        search_file_name = os.path.join(dir_name, '*.bag')
        file_name = glob.glob(search_file_name)[-1]
        mp4_file_name = file_name.replace('.bag', '.mp4')
        output_dir = os.path.dirname(mp4_file_name)

        compress_rs(file_name, output_dir, redis_helper, 0, preview_interval)

        mp4_size = get_folder_size(mp4_file_name)
        if mp4_size < 10:
            redis_helper.send_log('compress', 'warning', f'recording file for device {args.device_id} is too small {mp4_size} MB')
            redis_helper.update_command('compress', 'warning')

        if is_del_src:
            os.remove(file_name)
            depth_dir = os.path.join(output_dir, file_name.replace(".bag", ".depth"))
            shutil.rmtree(depth_dir)

        print('compress done')
        redis_helper.clear_log('compress')
        redis_helper.update_command('compress', 'done')
    except Exception as e:
        redis_helper.send_log('compress', 'error', traceback.format_exc())
        redis_helper.update_command('compress', 'error')
        print(traceback.format_exc())
    finally:
        redis_helper.close()
    


def delete():
    redis_helper = RedisHelper(args.device_id, 
                               redis_ip=args.redis_ip, 
                               redis_port=args.redis_port, 
                               redis_password=args.redis_password)

    try:
        dir_name = redis_helper.recv_dir_name()
        dir_name = os.path.join(args.root_dir, dir_name)
        pwd = os.getcwd()
        dir_name = os.path.join(pwd, dir_name)
        if os.path.exists(dir_name):
            shutil.rmtree(dir_name)
            print(f'delete {dir_name}')
        else:
            print(f'{dir_name} not found') 
        redis_helper.clear_log('delete')
        redis_helper.update_command('delete', 'done')
    except Exception as e:
        redis_helper.send_log('delete', 'error', traceback.format_exc())
        redis_helper.update_command('delete', 'error')
        print(traceback.format_exc())
    finally:
        redis_helper.close()

if __name__ == "__main__":
    device = DeviceMain(args.device_id)
    device.run()
