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
from copy import deepcopy

from lib_device.HyperParameter import REDIS_IP, REDIS_PORT
from lib_device.redis_helper import RedisHelper
from lib_device.launch_pressure import PressureSensorReader
from lib_device.beep import beep

parser = argparse.ArgumentParser()
parser.add_argument('--device_id', type=int, default=0)
parser.add_argument('--root_dir', type=str, default=r'../../data/device_pressure')
parser.add_argument('--redis_ip', type=str, default=REDIS_IP)
parser.add_argument('--redis_port', type=int, default=REDIS_PORT)
parser.add_argument('--redis_password', type=str, default='jzhou32')

parser.add_argument('--pressure_port', nargs='+', default=['COM4', 'COM9', 'COM6'])
args = parser.parse_args()
args.root_dir = args.root_dir + f'_{args.device_id}'


def get_current_time():
    return time.strftime('%Y-%m-%d_%H-%M-%S', time.localtime(time.time()))


class DeviceMain:
    def __init__(self, device_id):
        print(f'launch device {device_id}')
        print(f'Pressure Sensor')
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

        self.value_ls = [None] * len(args.pressure_port)
        self.recorder_ls = [None] * len(args.pressure_port)
        self.record_th_ls = []
        for i in range(len(args.pressure_port)):
            th = self.thread_run(lambda: self.forever_record(i))
            self.record_th_ls.append(th)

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
            self.record_sub_thread = self.thread_run(self.__record)

        if cmd == 'compress':
            self.redis_helper.update_command('compress', 'done')
            return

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
            ...

    def forever_record(self, i):
        recorder = PressureSensorReader(args.pressure_port[i])
        self.recorder_ls[i] = recorder
        self.value_ls[i] = np.zeros(12).astype(np.int32) - 1
        while self.is_running:
            output = recorder.read_one()
            if output is not None:
                pressure, time = output
            else:
                continue
            time = int(time * 1000)
            data = [time] + pressure
            self.value_ls[i] = data
            self.redis_helper.send_pressure_data(pressure, i)


    def __record(self):
        for i in range(len(args.pressure_port)):
            self.thread_run(lambda: self._record(i))

    def _record(self, i):
        try:
            t0 = None
            dir_name = self.redis_helper.recv_dir_name()
            dir_name = os.path.join(args.root_dir, dir_name, f'pressure_{i}', get_current_time()+'.txt')
            pwd = os.getcwd()
            dir_name = os.path.join(pwd, dir_name,)
            dir_name = dir_name.replace('\\', '/')
            os.makedirs(os.path.dirname(dir_name), exist_ok=True)

            t_last = None
            self.is_recording = True

            last_time = 0
            while self.is_recording:
                data = self.value_ls[i]
                if t0 is None:
                    t0 = data[0]
                if data[0] != t_last:
                    t_last = data[0]
                    t = data[0] - t0
                    t = f'{t:09d}'
                    save_data = deepcopy(data)
                    save_data[0] = t
                    
                    cur_time =time.time()
                    if cur_time - last_time > 0.5:
                        last_time = cur_time
                        pressure_val = np.array(data[1:])
                        max_val = np.max(pressure_val)
                        if max_val > 50:
                            level = int(max_val / 200) + 1
                            self.thread_run(lambda: beep(0.3, int(1000*level)))

                with open(dir_name, 'a') as f:
                    f.write(f'{save_data}\n')
                time.sleep(1/33/2)

        except Exception as e:
            self.redis_helper.send_log('record', 'error', traceback.format_exc())
            self.redis_helper.update_command('record', 'error')
            print(traceback.format_exc())

    def stop_record(self):
        self.is_recording = False
        self.redis_helper.clear_log('record')
        self.redis_helper.update_command('record', 'done')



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
