#!/usr/bin/env python3
"""KV260 + Pcam 5C camera.

Live feed on HDMI (Ctrl+C stops):
    sudo kv260-cam

Frames in Python:
    from kv260cam import Camera
    with Camera() as cam:
        for frame in cam.frames():    # numpy array, 720 x 1280 x 3, BGR (OpenCV order)
            ...
"""
import subprocess
import time
from pathlib import Path

WIDTH, HEIGHT = 1280, 720
FRAME_BYTES = WIDTH * HEIGHT * 3
SATURATION = 2.0    # colour boost applied to Camera frames

# Sensor register values from Digilent's Zybo Pcam demo: (address, value).
# They give the colours and brightness
DIGILENT_REGISTERS = [
    (0x3600, 0x37), (0x3612, 0x59), (0x3630, 0x2e), (0x3633, 0x23), (0x3634, 0x44), (0x3636, 0x06),
    (0x3731, 0x02), (0x5000, 0x07), (0x5001, 0x03), (0x5181, 0x50), (0x5182, 0x11), (0x5183, 0x00),
    (0x5184, 0x20), (0x5186, 0x1c), (0x5187, 0x18), (0x5188, 0x18), (0x5189, 0x56), (0x518a, 0x5c),
    (0x518b, 0xd0), (0x518c, 0xbd), (0x518d, 0x26), (0x518e, 0x2b), (0x518f, 0x42), (0x5190, 0x42),
    (0x5191, 0xf8), (0x5192, 0x04), (0x3406, 0x00), (0x3c01, 0x34), (0x3c07, 0x08), (0x303d, 0x10),
    (0x3824, 0x01), (0x4800, 0x14),
]


def sh(*command):
    """Run a command and return its output; raise if it fails."""
    return subprocess.run([str(c) for c in command], check=True, capture_output=True, text=True).stdout


def load_fpga():
    """Program the FPGA and start the camera drivers. Only does work once per boot."""
    overlay = Path('/sys/kernel/config/device-tree/overlays/kv260-vision')
    if overlay.exists():
        return
    Path('/sys/class/fpga_manager/fpga0/flags').write_text('0')
    Path('/sys/module/firmware_class/parameters/path').write_text('/lib/firmware/xilinx/kv260-vision')
    overlay.mkdir()
    (overlay / 'path').write_text('kv260-vision.dtbo')    # loads system_wrapper.bin, then the drivers

    for _ in range(10):    # wait for the camera to appear
        graph = subprocess.run(['media-ctl', '-p'], capture_output=True, text=True).stdout
        if 'ov5640' in graph:
            return
        time.sleep(1)
    raise SystemExit('Camera not found: check the cable.')


def set_formats():
    """Give every block in the video pipeline the frame size and pixel format."""
    bayer = f'SRGGB8_1X8/{WIDTH}x{HEIGHT}'    # raw from the sensor
    rgb = f'RBG888_1X24/{WIDTH}x{HEIGHT}'     # after demosaic
    pads = [
        ('"ov5640 6-003c":0', bayer + '@1/30'),
        ('"81000000.mipi_csi2_rx_subsystem":0', bayer),
        ('"81010000.v_demosaic":0', bayer),
        ('"81010000.v_demosaic":1', rgb),
        ('"81020000.v_gamma_lut":0', rgb),
        ('"axi:camera_subset":0', rgb),
        ('"axi:camera_subset":1', rgb),
    ]
    for pad, fmt in pads:
        sh('media-ctl', '-V', f'{pad} [fmt:{fmt} field:none]')
    sh('v4l2-ctl', '-d', '/dev/video0', f'--set-fmt-video=width={WIDTH},height={HEIGHT},pixelformat=BGR3')

    gamma = sh('media-ctl', '-e', '81020000.v_gamma_lut').strip()    # gamma 0.5: brighter image
    sh('v4l2-ctl', '-d', gamma, '--set-ctrl=red_gamma_correction_1_0_1_10=5,'
       'green_gamma_correction_1_0_1_1=5,blue_gamma_correction_1_0_1_10=5')


def start_stream():
    """Start the camera. Returns a process whose stdout gives raw frames (R,G,B bytes)."""
    load_fpga()
    set_formats()
    stream = subprocess.Popen(['v4l2-ctl', '-d', '/dev/video0', '--stream-mmap=3', '--stream-to=-'],
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    time.sleep(0.5)    # the sensor resets these registers when it starts, so write them after
    for address, value in DIGILENT_REGISTERS:
        sh('i2ctransfer', '-f', '-y', '6', 'w3@0x3c', address >> 8, address & 0xff, value)
    return stream


class Camera:
    def __enter__(self):
        self.stream = start_stream()
        return self

    def __exit__(self, *_):
        self.stream.terminate()
        self.stream.wait()

    def frames(self):
        import numpy as np
        while True:
            data = self.stream.stdout.read(FRAME_BYTES)
            if len(data) < FRAME_BYTES:
                return
            rgb = np.frombuffer(data, np.uint8).reshape(HEIGHT, WIDTH, 3)
            yield saturate(rgb[:, :, ::-1], SATURATION)    # BGR for OpenCV


def saturate(image, amount):
    """Push each pixel's colour away from its grey level."""
    import numpy as np
    pixels = image.astype(np.float32)
    grey = pixels.mean(axis=2, keepdims=True)
    return np.clip(grey + amount * (pixels - grey), 0, 255).astype(np.uint8)


def show_on_hdmi():
    """Live feed on the HDMI monitor, without the colour boost (too slow on the CPU)."""
    stream = start_stream()
    pipeline = (f'gst-launch-1.0 -q fdsrc fd=0 blocksize={FRAME_BYTES}'
                f' ! rawvideoparse format=rgb width={WIDTH} height={HEIGHT} framerate=30/1'
                f' ! queue max-size-buffers=2 leaky=downstream'
                f' ! kmssink bus-id=fd4a0000.display fullscreen-overlay=true sync=false')
    player = subprocess.Popen(pipeline.split(), stdin=stream.stdout)
    print('Cam Live, Ctrl+C stops.')
    try:
        player.wait()
    except KeyboardInterrupt:
        pass
    finally:
        stream.terminate()
        player.terminate()


if __name__ == '__main__':
    show_on_hdmi()
