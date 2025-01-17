from natsort import natsorted
import redis
import pickle


STATUS = ['new', 'running', 'done', 'error', 'stop']

class RedisHelper:
    def __init__(self, device_id, redis_ip='localhost', redis_port=6379, redis_password='jzhou32'):
        self.device_id = device_id
        self.command = ['record', 'replay', 'compress', 'delete', 'restart']
        self.redis = redis.Redis(host=redis_ip, port=redis_port, password=redis_password)

    def close(self):
        self.redis.close()

    def recv_command(self, cmd):
        status = self.redis.get(f'device_{self.device_id}_{cmd}')
        if status is not None:
            return status.decode('utf-8')
        return None

    def update_command(self, cmd, status):
        self.redis.set(f'device_{self.device_id}_{cmd}', status)
    
    def send_log(self, cmd, level, log):
        msg = f'{level}: {log}'
        self.redis.set(f'device_{self.device_id}_{cmd}_log', msg)

    def recv_dir_name(self):
        dir_name = self.redis.get(f'dir_name')
        if dir_name is None or dir_name == b'':
            return ""
        return dir_name.decode('utf-8')
    
    def send_system_status(self, system_status):
        system_status_pkl = pickle.dumps(system_status)
        self.redis.set(f'device_{self.device_id}_system_status', system_status_pkl)

    def send_data(self, data):
        self.redis.set(f'device_{self.device_id}_data', data)

    def get_master_time(self):
        time = self.redis.get('master_time')
        if time is None or time == b'':
            return None
        return time.decode('utf-8')
