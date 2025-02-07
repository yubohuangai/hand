import serial.tools.list_ports

# Get a list of all available ports
ports = serial.tools.list_ports.comports()

# Iterate through the ports and print details
for port in ports:
    print(f"Device: {port.device}, Name: {port.name}, Description: {port.description}")

# If you only need the device names (e.g., COM1, COM3), you can extract them like this:
available_ports = [port.device for port in ports]
print("Available COM ports:", available_ports)