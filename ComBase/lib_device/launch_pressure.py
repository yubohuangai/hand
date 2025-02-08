import serial
import time
import struct

def bytes_to_hex(bytes):
    return bytes.hex()

def hex_to_int(hex):
    return int(hex, 16)

def bytes_to_int(bytes):
    return int(bytes.hex(), 16)

def int_to_bytes(interger):
    return hex(interger)


class PressureSensorReader:
    def __init__(self, port, max_try=1000):
        self.ser = serial.Serial(
            port=port,
            baudrate=115200,
            bytesize=8,
            parity=serial.PARITY_NONE,
            stopbits=1,
            timeout=1
        )
        self.max_try = max_try
        if self.ser.is_open:
            print(f"PressureSensorReader: port {port} is open")
        self.init_time()
        self.is_running = True

    def init_time(self):
        self.start_time = time.time()

    def read_one(self, ):
        try_count = 0
        while self.is_running:
            try_count += 1
            data = self.ser.read()
            if data == b'\x40':
                data = self.ser.read()
                if data == b'\x5C':

                    _valid = bytes_to_int(b'\x40') + bytes_to_int(b'\x5C')
                    channel_ls = []
                    for i in range(12):
                        channel_i_2 = b''
                        for j in range(3):
                            data = self.ser.read()
                            channel_i_2 += data
                            _valid += bytes_to_int(data)
                            
                        channel_i_16 = channel_i_2.hex()
                        channel_i_10 = int(channel_i_16, 16)
                        channel_ls.append(channel_i_10)
                    
                    _valid = str(int_to_bytes(_valid))
                    valid = str(bytes_to_hex(self.ser.read()))

                    if _valid[-2:] == valid[-2:]:
                        return channel_ls, time.time() - self.start_time
                    
            if try_count >= self.max_try:
                return [0] * 12, time.time() - self.start_time
            
    def __del__(self):
        self.ser.close()
        print(f"PressureSensorReader: port {self.ser.port} is closed")

    def stop(self):
        self.ser.close()
        print(f"PressureSensorReader: port {self.ser.port} is closed")


if __name__ == '__main__':
    reader = PressureSensorReader('COM6')
    while True:
        print(reader.read_one())

