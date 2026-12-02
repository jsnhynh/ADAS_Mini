#!/usr/bin/env python3
"""KV260 + Pcam 5C: camera in, HDMI out

Live camera on HDMI (Ctrl+C stops):
    sudo kv260-cam

In Python (needs sudo):
    import kv260cam
    with kv260cam.Camera() as camera, kv260cam.Hdmi() as hdmi:
        for frame in camera.frames():    # 720 x 1280 x 3, R,G,B
            hdmi.show(frame)
"""
import queue
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT = 1280, 720

# Software colour fix (pipeline has no colour correction): tone curve, then saturation
BLACK, WHITE = 28, 245    # levels mapped to 0 and 255
CONTRAST = 0.5            # S-curve strength, 0 = none
SATURATION = 1.7          # 1 = unchanged

# OV5640 registers from Digilent's Zybo Pcam demo (address, value). Better colour than driver defaults
DIGILENT_REGISTERS = [
    (0x3600, 0x37), (0x3612, 0x59), (0x3630, 0x2e), (0x3633, 0x23), (0x3634, 0x44), (0x3636, 0x06),
    (0x3731, 0x02), (0x5000, 0x07), (0x5001, 0x03), (0x5181, 0x50), (0x5182, 0x11), (0x5183, 0x00),
    (0x5184, 0x20), (0x5186, 0x1c), (0x5187, 0x18), (0x5188, 0x18), (0x5189, 0x56), (0x518a, 0x5c),
    (0x518b, 0xd0), (0x518c, 0xbd), (0x518d, 0x26), (0x518e, 0x2b), (0x518f, 0x42), (0x5190, 0x42),
    (0x5191, 0xf8), (0x5192, 0x04), (0x3406, 0x00), (0x3c01, 0x34), (0x3c07, 0x08), (0x303d, 0x10),
    (0x3824, 0x01), (0x4800, 0x14),
]


def sh(*command):
    """Run command, return stdout. Raises on failure"""
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return result.stdout


def load_fpga():
    """Load bitstream and drivers via device-tree overlay. Once per boot"""
    overlay = Path('/sys/kernel/config/device-tree/overlays/kv260-vision')
    if overlay.exists():
        return
    Path('/sys/class/fpga_manager/fpga0/flags').write_text('0')    # full bitstream
    Path('/sys/module/firmware_class/parameters/path').write_text('/lib/firmware/xilinx/kv260-vision')
    overlay.mkdir()
    overlay_file = overlay / 'path'
    overlay_file.write_text('kv260-vision.dtbo')    # loads system_wrapper.bin, then drivers

    # Wait for the sensor driver. media-ctl fails until then, so not sh().
    for attempt in range(10):
        result = subprocess.run(['media-ctl', '-p'], capture_output=True, text=True)
        if 'ov5640' in result.stdout:
            return
        time.sleep(1)
    raise SystemExit('Camera not found: check the cable.')


def set_formats():
    """Frame size and format on every pipeline block; gamma 0.5."""
    bayer = f'SRGGB8_1X8/{WIDTH}x{HEIGHT}'    # sensor raw
    rgb = f'RBG888_1X24/{WIDTH}x{HEIGHT}'     # after demosaic (AMD 24-bit video)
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
    # VDMA memory format.
    sh('v4l2-ctl', '-d', '/dev/video0', f'--set-fmt-video=width={WIDTH},height={HEIGHT},pixelformat=BGR3')

    # Gamma 0.5: brighter. Units of 0.1, 10 = off. Control names truncated by the driver.
    gamma_device = sh('media-ctl', '-e', '81020000.v_gamma_lut').strip()
    gamma_controls = ('red_gamma_correction_1_0_1_10=5,'
                      'green_gamma_correction_1_0_1_1=5,'
                      'blue_gamma_correction_1_0_1_10=5')
    sh('v4l2-ctl', '-d', gamma_device, '--set-ctrl=' + gamma_controls)


def write_sensor_registers():
    """DIGILENT_REGISTERS to the OV5640 over I2C (bus 6, 0x3c). Call after stream start: it resets them."""
    for address, value in DIGILENT_REGISTERS:
        high_byte = address >> 8
        low_byte = address & 0xff
        # w3: write 3 bytes. -f: driver owns the address. -y: no prompt.
        sh('i2ctransfer', '-f', '-y', '6', 'w3@0x3c', str(high_byte), str(low_byte), str(value))


def tone_curve():
    """256-entry LUT: stretch BLACK..WHITE to 0..255, then S-curve."""
    x = np.arange(256, dtype=float)
    x = (x - BLACK) / (WHITE - BLACK)                 # to 0..1
    x = np.clip(x, 0, 1)
    x = x + CONTRAST * x * (1 - x) * (2 * x - 1)      # S-curve
    table = np.clip(x * 255 + 0.5, 0, 255)            # to 0..255, rounded
    return table.astype(np.uint8)


TONE_CURVE = tone_curve()


def colour_fix(rgb):
    """Tone curve, then push each pixel away from its grey by SATURATION."""
    toned = cv2.LUT(rgb, TONE_CURVE)
    grey = cv2.cvtColor(toned, cv2.COLOR_RGB2GRAY)
    grey = cv2.cvtColor(grey, cv2.COLOR_GRAY2RGB)     # grey as 3 channels
    # SATURATION * toned + (1 - SATURATION) * grey, in place
    return cv2.addWeighted(toned, SATURATION, grey, 1 - SATURATION, 0, dst=grey)


class Mailbox:
    """One-slot thread handoff. put() overwrites an untaken item."""

    def __init__(self):
        self.slot = queue.Queue(maxsize=1)

    def put(self, item):
        try:
            self.slot.get_nowait()    # drop old item
        except queue.Empty:
            pass
        self.slot.put_nowait(item)

    def get(self, timeout=None):
        """Wait for an item. None on timeout."""
        try:
            return self.slot.get(timeout=timeout)
        except queue.Empty:
            return None


class Camera:
    """Colour-fixed frames, up to 30 fps. frames() gives the newest.

    Two threads keep the camera at full rate:
    - reader: drains the driver. Waiting frames starve its buffers.
    - colour: fixes the newest frame, 20 ms each. In the reader: 21-26 fps.
    reader -> self.raw -> colour -> self.newest -> frames()
    """

    def __enter__(self):
        load_fpga()
        set_formats()
        # Labelled BGR, bytes are R,G,B (subset converter order).
        pipeline = ' ! '.join([
            'v4l2src device=/dev/video0 io-mode=mmap',            # VDMA buffers
            f'video/x-raw,format=BGR,width={WIDTH},height={HEIGHT}',
            'appsink drop=true max-buffers=1 sync=false',         # newest frame only
        ])
        self.capture = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        ok, _ = self.capture.read()    # starts the stream
        if not ok:
            raise RuntimeError('Camera did not start')
        write_sensor_registers()

        self.raw = Mailbox()
        self.newest = Mailbox()
        self.running = True
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        threading.Thread(target=self._colour, daemon=True).start()
        return self

    def __exit__(self, *_):
        self.running = False
        self.reader.join(timeout=2)
        self.raw.put(None)    # stop colour thread
        self.capture.release()

    def _read(self):
        """Reader thread."""
        while self.running:
            ok, frame = self.capture.read()
            if not ok:
                self.raw.put(None)    # camera stopped
                return
            self.raw.put(frame)

    def _colour(self):
        """Colour thread."""
        while True:
            frame = self.raw.get()
            if frame is None:
                break
            self.newest.put(colour_fix(frame))
        self.newest.put(None)    # end frames()

    def frames(self):
        """Yield the newest frame (720 x 1280 x 3, R,G,B). Skips frames missed while busy."""
        while True:
            frame = self.newest.get(timeout=5)
            if frame is None:    # camera stopped, or 5 s timeout
                return
            yield frame


class Hdmi:
    """R,G,B frames to HDMI. show() returns at once; a thread feeds the player."""

    def __enter__(self):
        # Player reads raw frames from stdin. HDMI is the PS DisplayPort (fd4a0000), not the FPGA.
        pipeline = ' ! '.join([
            f'fdsrc fd=0 blocksize={WIDTH * HEIGHT * 3}',    # one frame per read
            f'rawvideoparse format=rgb width={WIDTH} height={HEIGHT} framerate=30/1',
            'queue max-size-buffers=2 leaky=downstream',     # drop old frames
            # fullscreen-overlay: display mode = frame size. sync=false: no waiting.
            'kmssink bus-id=fd4a0000.display fullscreen-overlay=true sync=false',
        ])
        command = ['gst-launch-1.0', '-q'] + pipeline.split()
        self.player = subprocess.Popen(command, stdin=subprocess.PIPE)
        self.newest = Mailbox()
        threading.Thread(target=self._send, daemon=True).start()
        return self

    def __exit__(self, *_):
        self.player.terminate()
        self.player.wait(timeout=3)

    def _send(self):
        """HDMI thread."""
        try:
            while True:
                frame = self.newest.get()
                self.player.stdin.write(frame)
        except (OSError, ValueError):    # player closed
            pass

    def show(self, frame):
        self.newest.put(frame)


def main():
    print('Camera live on HDMI, Ctrl+C stops.')
    try:
        with Camera() as camera, Hdmi() as hdmi:
            for frame in camera.frames():
                hdmi.show(frame)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
