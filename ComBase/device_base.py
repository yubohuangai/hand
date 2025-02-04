import sys
import os
import time
import redis
import multiprocessing
import traceback
import psutil
import threading
import argparse
import pickle
import glob
import numpy as np
import cv2
import natsort

from lib_device.HyperParameter import REDIS_IP, REDIS_PORT
from lib_device.redis_helper import RedisHelper


parser = argparse.ArgumentParser()
parser.add_argument('--device_id', type=int, default=0)
parser.add_argument('--root_dir', type=str, default='./data_device')
parser.add_argument('--redis_ip', type=str, default=REDIS_IP)
parser.add_argument('--redis_port', type=int, default=REDIS_PORT)
parser.add_argument('--redis_password', type=str, default='jzhou32')
args = parser.parse_args()
args.root_dir = args.root_dir + f'_{args.device_id}'


def get_current_time():
    return time.strftime('%Y-%m-%d_%H-%M-%S', time.localtime(time.time()))

class DeviceMain:
    def __init__(self, device_id):
        print(f'launch device {device_id}')
        self.device_id = device_id
        self.redis_helper = RedisHelper(
            device_id=self.device_id,
            redis_ip=args.redis_ip,
            redis_port=args.redis_port,
            redis_password=args.redis_password
        )

        self.record_sub_process = None
        self.replay_sub_process = None
        self.compress_sub_process = None
        self.delete_sub_process = None

        self.system_status = None

    def run(self):
        self.run_thread()
        while True:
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

    def run_cmd(self, cmd):
        if cmd == 'restart':
            print('restarting')

            if self.record_sub_process is not None:
                self.record_sub_process.terminate()
                self.record_sub_process = None
            if self.replay_sub_process is not None:
                self.replay_sub_process.terminate()
                self.replay_sub_process = None
            if self.compress_sub_process is not None:
                self.compress_sub_process.terminate()
                self.compress_sub_process = None
            if self.delete_sub_process is not None:
                self.delete_sub_process.terminate()
                self.delete_sub_process = None

            python = sys.executable
            os.execl(python, python, *sys.argv)

        if cmd == 'record':
            if self.record_sub_process is not None:
                if self.record_sub_process.is_alive():
                    self.redis_helper.send_log('record', 'error', 'record is already running')
                    return
                
            self.record_sub_process = multiprocessing.Process(target=record)
            self.record_sub_process.start()

        if cmd == 'replay':
            if self.replay_sub_process is not None:
                if self.replay_sub_process.is_alive():
                    self.redis_helper.send_log('replay', 'error', 'replay is already running')
                    return
                
            self.replay_sub_process = multiprocessing.Process(target=replay)
            self.replay_sub_process.start()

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
            if self.record_sub_process is not None:
                if self.record_sub_process.is_alive():
                    print('terminate record')
                    self.record_sub_process.terminate()
                    self.record_sub_process = None

        if cmd == 'replay':
            if self.replay_sub_process is not None:
                if self.replay_sub_process.is_alive():
                    self.replay_sub_process.terminate()
                    self.replay_sub_process = None

        if cmd == 'compress':
            if self.compress_sub_process is not None:
                if self.compress_sub_process.is_alive():
                    self.compress_sub_process.terminate()
                    self.compress_sub_process = None

    def run_thread(self):
        self.system_thread = threading.Thread(target=self.system_status_check)
        self.system_thread.start()

    def system_status_check(self):
        while True:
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
            time.sleep(1)

def record():
    redis_helper = RedisHelper(args.device_id)
    try:
        dir_name = redis_helper.recv_dir_name()
        dir_name = os.path.join(args.root_dir, dir_name)
        print(dir_name)
        os.makedirs(dir_name, exist_ok=True)
        file_name = os.path.join(dir_name, f'{get_current_time()}.mkv')

        # simulate record
        print(f'record {dir_name}')
        os.system(f'touch {file_name}')
        time.sleep(1000)
        print('record done')

        redis_helper.update_command('record', 'done')
    except Exception as e:
        redis_helper.update_command('record', 'error')
        redis_helper.send_log('record', 'error', traceback.format_exc())
        print(traceback.format_exc())
    finally:
        redis_helper.close()


def compress():
    redis_helper = RedisHelper(args.device_id)
    try:
        dir_name = redis_helper.recv_dir_name()
        dir_name = os.path.join(args.root_dir, dir_name)
        search_file_name = os.path.join(dir_name, '*.mkv')
        file_name = glob.glob(search_file_name)[-1]

        # simulate compress
        print(f'compress {file_name}')
        mp4_file_name = file_name.replace('.mkv', '.mp4')
        os.system(f'touch {mp4_file_name}')
        time.sleep(5)
        print('compress done')

        redis_helper.update_command('compress', 'done')
    except Exception as e:
        redis_helper.update_command('compress', 'error')
        redis_helper.send_log('compress', 'error', traceback.format_exc())
        print(traceback.format_exc())
    finally:
        redis_helper.close()

def replay():
    redis_helper = RedisHelper(args.device_id)
    try:
        dir_name = redis_helper.recv_dir_name()
        dir_name = os.path.join(args.root_dir, dir_name)
        search_file_name = os.path.join(dir_name, '*.mp4')
        file_name = natsort.natsorted(glob.glob(search_file_name))[-1]

        # simulate replay
        i = 300
        while i:=i-1:
            dummy_img = np.random.rand(1080, 1920, 3)
            dummy_img = cv2.resize(dummy_img, (dummy_img.shape[1]//4, dummy_img.shape[0]//4))
            dummy_img_pkl = pickle.dumps(dummy_img)
            redis_helper.send_data(dummy_img_pkl)
            time.sleep(0.01)
        print('replay done')

        redis_helper.update_command('replay', 'done')
    except Exception as e:
        redis_helper.update_command('replay', 'error')
        redis_helper.send_log('replay', 'error', traceback.format_exc())
        print(traceback.format_exc())
    finally:
        redis_helper.close()

def delete():
    redis_helper = RedisHelper(args.device_id)

    try:
        dir_name = redis_helper.recv_dir_name()
        dir_name = os.path.join(args.root_dir, dir_name)
        if os.path.exists(dir_name):
            os.system(f'rm -rf {dir_name}')
        print(f'delete {dir_name}')
        time.sleep(1) # wait for redis update
        redis_helper.update_command('delete', 'done')
    except Exception as e:
        redis_helper.update_command('delete', 'error')
        redis_helper.send_log('delete', 'error', traceback.format_exc())
        print(traceback.format_exc())
    finally:
        redis_helper.close()


if __name__ == '__main__':
    device = DeviceMain(args.device_id)
    device.run()
