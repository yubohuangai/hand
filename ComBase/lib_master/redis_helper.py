from natsort import natsorted
import redis
import pickle
import numpy as np

STATUS = ['new', 'running', 'done', 'error', 'stop']

class RedisHelper:
    def __init__(self, num_devices=6, is_init=True, redis_ip='localhost', redis_port=6379, redis_password='jzhou32'):
        self.num_devices = num_devices
        self.command = ['record', 'replay', 'compress', 'delete', 'restart']
        self.redis = redis.Redis(host=redis_ip, port=redis_port, password=redis_password)
        if is_init:
            self.clear_all()
            self.init_redis_keys(num_devices)

    def clear_all(self):
        self.redis.flushall()

    def init_redis_keys(self, num_devices):
        for i in range(num_devices):
            for cmd in self.command:
                self.redis.set(f'device_{i}_{cmd}', 'done')
                self.redis.set(f'device_{i}_{cmd}_log', '')
                self.redis.set(f'device_{i}_{cmd}_data', '')
        self.redis.set('dir_name', '')
        self.redis.set('master_time', '')

        for i in range(num_devices):
            self.redis.set(f'device_{i}_system_status', '')

    def send_command(self, cmd):
        for i in range(self.num_devices):
            self.redis.set(f'device_{i}_{cmd}', 'new')

    def update_command(self, cmd, status):
        for i in range(self.num_devices):
            self.redis.set(f'device_{i}_{cmd}', status)
    
    def send_dir_name(self, dir_name):
        self.redis.set('dir_name', dir_name)

    def get_device_status(self, cmd, device_id):
        status = self.redis.get(f'device_{device_id}_{cmd}')
        if status is None or status == b'':
            status = 'done'
        else:
            status = status.decode('utf-8')
        return status
    
    def get_device_log(self, cmd, device_id):
        return self.redis.get(f'device_{device_id}_{cmd}_log').decode('utf-8')
    
    def get_device_system_status(self):
        system_status_ls = []
        for i in range(self.num_devices):
            system_status_pkl = self.redis.get(f'device_{i}_system_status')
            if system_status_pkl is not None and system_status_pkl != b'':
                system_status = pickle.loads(system_status_pkl)
                system_status_ls.append(system_status)
            else:
                system_status_ls.append(None)
        return system_status_ls
    
    def get_device_data(self, device_id):
        data_pkl = self.redis.get(f'device_{device_id}_data')
        if data_pkl is None or data_pkl == b'':
            return None
        data = pickle.loads(data_pkl)
        return data
    
    def get_master_time(self):
        time = self.redis.get('master_time')
        if time is None or time == b'':
            return None
        return time.decode('utf-8')
    
    def set_master_time(self, time):
        self.redis.set('master_time', time)
