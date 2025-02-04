import subprocess
import platform
import time

def timer(func):
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        print(f"Time taken: {end_time - start_time:.4f} seconds")
        return result
    return wrapper


@timer
def get_folder_size(path):
    # Detect operating system
    os_type = platform.system().lower()
    
    if os_type == 'windows':
        command = f'dir "{path}"'
        result = subprocess.run(command, capture_output=True, text=True, shell=True)
        
        # Extract total bytes from the last lines
        lines = result.stdout.strip().split('\n')
        print(command)
        print(lines)

        for line in reversed(lines):
            if 'bytes' in line and 'free' not in line: 
                size_str = line.split('(s)')[-1].split('bytes')[0]
                print(size_str)
                size_str = size_str.replace(',', '')
                size = int(size_str)
                size = size / 1024 / 1024
                print(size)
                return size
    else:  # Linux/Unix systems

        command = f'du -s "{path}"'
        print(command)
        result = subprocess.run(command, capture_output=True, text=True, shell=True)
        print(result.stdout)

        
        if result.returncode == 0:
            # du outputs size in bytes followed by path
            size = int(result.stdout.strip().split()[0]) / 1024
            return size

    return 0

if __name__ == '__main__':
    folder_path = r'/Users/jun/Repository/Research/6-HOFE/code/DataCollection/SyncTime'
    size_in_bytes = get_folder_size(folder_path)

    for i in range(10):
        size_in_bytes = get_folder_size(folder_path)
    print(f'dir size: {size_in_bytes:.2f} MB')
