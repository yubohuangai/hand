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

parser = argparse.ArgumentParser()
parser.add_argument('--device_id', type=int, default=0)
parser.add_argument('--root_dir', type=str, default=r'.\data_device')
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
                        self.stop_cmd(cmd)
                        self.redis_helper.update_command(cmd, 'done')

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
                    return
            
            self.delete_sub_process = multiprocessing.Process(target=delete)
            self.delete_sub_process.start()

    def stop_cmd(self, cmd):
        if cmd == 'record':
            print('stop record')
            self.thread_run(self.stop_record)

        if cmd == 'compress':
            if self.compress_sub_process is not None:
                if self.compress_sub_process.is_alive():
                    self.compress_sub_process.terminate()
                    self.compress_sub_process = None
                else:
                    self.redis_helper.send_log('compress', 'warning', 'compress is not running')
            else:
                self.redis_helper.send_log('compress', 'warning', 'compress is not running')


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

        self.recorder = RealSenseRecorder((1280, 720), resolution, fps)
        self.recorder.record(dir_name)

    def stop_record(self):
        if self.recorder is not None:
            self.recorder.stop()
            self.recorder = None

            time.sleep(5)
            if self.record_sub_thread.is_alive():
                self.record_sub_thread.terminate()
                self.record_sub_thread = None
                self.redis_helper.update_command('record', 'error')
                self.redis_helper.send_log('record', 'error', 'record is terminated abnormally')
            else:
                self.redis_helper.update_command('record', 'done')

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
        if is_del_src:
            os.remove(file_name)
        print('compress done')
        redis_helper.update_command('compress', 'done')
    except Exception as e:
        redis_helper.update_command('compress', 'error')
        redis_helper.send_log('compress', 'error', traceback.format_exc())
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
        redis_helper.update_command('delete', 'done')
    except Exception as e:
        redis_helper.update_command('delete', 'error')
        redis_helper.send_log('delete', 'error', traceback.format_exc())
        print(traceback.format_exc())
    finally:
        redis_helper.close()

if __name__ == "__main__":
    device = DeviceMain(args.device_id)
    device.run()
