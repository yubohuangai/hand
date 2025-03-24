import winsound

def beep(duration=0.5, frequency=1000):
    duration_ms = int(duration * 1000)
    winsound.Beep(frequency, duration_ms)

# beep(0.1, 1000)

