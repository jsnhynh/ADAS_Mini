#!/usr/bin/env python3
"""KV260 + Pcam 5C: camera in, HDMI out

The FPGA gives two streams of each camera frame: full size and a copy shrunk in hardware for the
detector. Neither delivers until both are streaming. Their /dev/video numbers are not fixed (the
overlay registers the capture ports in reverse order), so full_device() and small_device() look
them up by name.

Live camera on HDMI (Ctrl+C stops):
    sudo kv260-cam

In Python (needs sudo):
    import kv260cam
    with kv260cam.Camera() as camera, kv260cam.Hdmi() as hdmi:
        for frame in camera.frames():    # 720 x 1280 x 3, R,G,B
            hdmi.show(frame)
    camera.pairs() gives (frame, small) instead, small being 288 x 512 x 3.
"""
import mmap
import queue
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT = 1280, 720
SMALL_WIDTH, SMALL_HEIGHT = 512, 288    # hardware downscaler output: the detector's input size
ROTATE_180 = True    # the camera sits upside down on its stand: the sensor flips both ways

# Colour fix (the pipeline has no colour correction): tone curve, then saturation.
# HARDWARE_TONE: the tone curve is loaded into the FPGA's gamma table, so it costs no CPU and
# reaches both streams. False: the CPU applies it, as before. Saturation is always on the CPU,
# so the hardware overlay display (detect.py) shows none.
HARDWARE_TONE = True
GAMMA_BASE = 0x81020000    # v_gamma_lut registers (overlay/pl.dtsi)
BLACK, WHITE = 28, 245    # levels mapped to 0 and 255
CONTRAST = 0.5            # S-curve strength, 0 = none
SATURATION = 1.7          # 1 = unchanged
# The detector's small frame gets the tone curve only: a full colour fix on it costs as much CPU
# as the resize the FPGA now does. True restores it, if detection turns out worse without.
SMALL_SATURATE = False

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


def capture_device(port):
    """/dev/videoN of capture port 0 (full size) or 1 (scaled), from its media entity name."""
    return sh('media-ctl', '-e', f'camera_capture output {port}').strip()


def full_device():
    return capture_device(0)


def small_device():
    return capture_device(1)


def set_formats():
    """Frame size and format on every pipeline block; gamma 0.5."""
    bayer = f'SRGGB8_1X8/{WIDTH}x{HEIGHT}'    # sensor raw
    rgb = f'RBG888_1X24/{WIDTH}x{HEIGHT}'     # after demosaic (AMD 24-bit video)
    small = f'RBG888_1X24/{SMALL_WIDTH}x{SMALL_HEIGHT}'    # after the scaler
    pads = [
        ('"ov5640 6-003c":0', bayer + '@1/30'),
        ('"81000000.mipi_csi2_rx_subsystem":0', bayer),
        ('"81010000.v_demosaic":0', bayer),
        ('"81010000.v_demosaic":1', rgb),
        ('"81020000.v_gamma_lut":0', rgb),
        ('"axi:camera_subset":0', rgb),
        ('"axi:camera_subset":1', rgb),
        ('"axi:camera_broadcaster":0', rgb),
        ('"axi:camera_broadcaster":1', rgb),
        ('"axi:camera_broadcaster":2', rgb),
        ('"81080000.v_proc_ss":0', rgb),
        ('"81080000.v_proc_ss":1', small),
    ]
    for pad, fmt in pads:
        sh('media-ctl', '-V', f'{pad} [fmt:{fmt} field:none]')
    # VDMA memory formats.
    sh('v4l2-ctl', '-d', full_device(), f'--set-fmt-video=width={WIDTH},height={HEIGHT},pixelformat=BGR3')
    sh('v4l2-ctl', '-d', small_device(),
       f'--set-fmt-video=width={SMALL_WIDTH},height={SMALL_HEIGHT},pixelformat=BGR3')

    # Gamma 0.5: brighter. Units of 0.1, 10 = off. Control names truncated by the driver.
    gamma_device = sh('media-ctl', '-e', '81020000.v_gamma_lut').strip()
    gamma_controls = ('red_gamma_correction_1_0_1_10=5,'
                      'green_gamma_correction_1_0_1_1=5,'
                      'blue_gamma_correction_1_0_1_10=5')
    sh('v4l2-ctl', '-d', gamma_device, '--set-ctrl=' + gamma_controls)


def rotate_sensor():
    """Sensor's horizontal and vertical flip on (ROTATE_180) or off. Costs no CPU per frame."""
    sensor = sh('media-ctl', '-e', 'ov5640 6-003c').strip()
    wanted = int(ROTATE_180)
    # The driver skips a control whose value has not changed, and stream start may have
    # rewritten the sensor's registers: set the other value first
    for value in (1 - wanted, wanted):
        sh('v4l2-ctl', '-d', sensor, f'--set-ctrl=horizontal_flip={value},vertical_flip={value}')


def gamma_table():
    """256 entries for the FPGA: gamma 0.5 (brighter, as set_formats asks of the driver), then
    the tone curve."""
    gamma = (255 * np.sqrt(np.arange(256) / 255) + 0.5).astype(np.uint8)
    return tone_curve()[gamma]


def load_gamma_table():
    """gamma_table() into the three colour tables of v_gamma_lut, two entries per 32-bit word
    (first one low). The driver loads its own tables at stream start: call after that."""
    table = [int(v) for v in gamma_table()]
    with open('/dev/mem', 'r+b', buffering=0) as mem:
        with mmap.mmap(mem.fileno(), 0x10000, offset=GAMMA_BASE) as registers:
            with memoryview(registers).cast('I') as words:    # whole-word writes
                for base in (0x0800, 0x1000, 0x1800):
                    for i in range(128):
                        words[base // 4 + i] = table[2 * i] | table[2 * i + 1] << 16


def write_sensor_registers():
    """DIGILENT_REGISTERS to the OV5640 over I2C (bus 6, 0x3c), the rotation and, with
    HARDWARE_TONE, the FPGA's gamma table. Call after stream start: it resets them."""
    rotate_sensor()
    if HARDWARE_TONE:
        load_gamma_table()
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
    """Tone curve (unless the FPGA did it), then push each pixel away from its grey by
    SATURATION."""
    toned = rgb if HARDWARE_TONE else cv2.LUT(rgb, TONE_CURVE)
    grey = cv2.cvtColor(toned, cv2.COLOR_RGB2GRAY)
    grey = cv2.cvtColor(grey, cv2.COLOR_GRAY2RGB)     # grey as 3 channels
    # SATURATION * toned + (1 - SATURATION) * grey, in place
    return cv2.addWeighted(toned, SATURATION, grey, 1 - SATURATION, 0, dst=grey)


def fix_small(rgb):
    """Colour fix for the detector's small frame. See SMALL_SATURATE."""
    if SMALL_SATURATE:
        return colour_fix(rgb)
    return rgb if HARDWARE_TONE else cv2.LUT(rgb, TONE_CURVE)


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


def open_capture(device, width, height):
    """Open a video device with GStreamer and read one frame."""
    # Labelled BGR, bytes are R,G,B (subset converter order).
    pipeline = ' ! '.join([
        f'v4l2src device={device} io-mode=mmap',            # VDMA buffers
        f'video/x-raw,format=BGR,width={width},height={height}',
        'appsink drop=true max-buffers=1 sync=false',       # newest frame only
    ])
    capture = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    ok, _ = capture.read()    # starts the stream
    if not ok:
        raise RuntimeError(f'Camera did not start on {device}')
    return capture


class Camera:
    """Colour-fixed frames, up to 30 fps. frames() or pairs() give the newest.

    Two threads keep the camera at full rate:
    - reader: drains the driver. Waiting frames starve its buffers.
    - colour: fixes the newest frame, 20 ms each. In the reader: 21-26 fps.
    reader -> self.raw -> colour -> self.newest -> pairs() / frames()

    Each item is a (full, small) pair. The two come from separate video devices and are matched
    only by read order, so they can occasionally be one camera frame apart.
    """

    def __enter__(self):
        load_fpga()
        set_formats()
        # Open both at once: the first read of either waits until both are streaming
        with ThreadPoolExecutor(2) as pool:
            full = pool.submit(open_capture, full_device(), WIDTH, HEIGHT)
            small = pool.submit(open_capture, small_device(), SMALL_WIDTH, SMALL_HEIGHT)
            self.capture = full.result()
            self.small_capture = small.result()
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
        self.small_capture.release()

    def _read(self):
        """Reader thread."""
        while self.running:
            ok, frame = self.capture.read()
            small_ok, small = self.small_capture.read()
            if not (ok and small_ok):
                self.raw.put(None)    # camera stopped
                return
            self.raw.put((frame, small))

    def _colour(self):
        """Colour thread."""
        while True:
            pair = self.raw.get()
            if pair is None:
                break
            frame, small = pair
            self.newest.put((colour_fix(frame), fix_small(small)))
        self.newest.put(None)    # end pairs()

    def pairs(self):
        """Yield the newest (frame, small): 720 x 1280 x 3 and 288 x 512 x 3, R,G,B.
        Skips frames missed while busy."""
        while True:
            pair = self.newest.get(timeout=5)
            if pair is None:    # camera stopped, or 5 s timeout
                return
            yield pair

    def frames(self):
        """Yield the newest full frame (720 x 1280 x 3, R,G,B)."""
        for frame, _ in self.pairs():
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
