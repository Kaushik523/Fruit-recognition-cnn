import sys
import os
import shutil
import subprocess

def get_ram_info():
    try:
        out_total = subprocess.check_output("wmic ComputerSystem get TotalPhysicalMemory", shell=True).decode().split()
        out_free = subprocess.check_output("wmic OS get FreePhysicalMemory", shell=True).decode().split()
        total_bytes = int(out_total[-1])
        total_gb = total_bytes / (1024**3)
        free_kb = int(out_free[-1])
        free_gb = free_kb / (1024**2)
        return total_gb, free_gb
    except Exception as e:
        return 0.0, 0.0

def main():
    total_ram, free_ram = get_ram_info()
    usage = shutil.disk_usage("C:\\")
    c_total = usage.total / (1024**3)
    c_free = usage.free / (1024**3)
    
    tf_ver = "Not installed"
    has_gpu = False
    keras_ver = "Not installed"
    try:
        import tensorflow as tf
        tf_ver = tf.__version__
        gpus = tf.config.list_physical_devices('GPU')
        has_gpu = len(gpus) > 0
        try:
            import keras
            keras_ver = keras.__version__
        except:
            pass
    except Exception as e:
        tf_ver = f"Failed to import: {e}"

    pytest_ver = "Not installed"
    try:
        import pytest
        pytest_ver = pytest.__version__
    except:
        pass
        
    with open("sys_info.txt", "w") as f:
        f.write(f"Python Version: {sys.version}\n")
        f.write(f"Python Executable: {sys.executable}\n")
        f.write(f"Total RAM: {total_ram:.2f} GB\n")
        f.write(f"Free RAM: {free_ram:.2f} GB\n")
        f.write(f"Disk Total: {c_total:.2f} GB\n")
        f.write(f"Disk Free: {c_free:.2f} GB\n")
        f.write(f"TensorFlow: {tf_ver}\n")
        f.write(f"GPU Available: {has_gpu}\n")
        f.write(f"Keras: {keras_ver}\n")
        f.write(f"Pytest: {pytest_ver}\n")

if __name__ == '__main__':
    main()
