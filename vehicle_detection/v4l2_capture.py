"""Zero-copy camera capture: V4L2 through ioctls, so frames can be handed to the display.

kv260cam.Camera reads through GStreamer, which cannot give out the buffers themselves. Here the
full-size frames (kv260cam.full_device()) are never touched by the CPU: each is exported once as
a DMABUF. The small detector frames (kv260cam.small_device()) are mapped and read as before.

Structures and numbers follow <linux/videodev2.h> on 64-bit Linux. The Xilinx video driver uses
the multi-planar API by default (module parameter is_mplane); both formats used here have 1 plane.
"""
import ctypes as C
import mmap
import os
import select
import time

import numpy as np

import kv260cam

CAPTURE_MPLANE = 9      # V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE
MEMORY_MMAP = 1         # V4L2_MEMORY_MMAP
FOURCC_BGR3 = ord('B') | ord('G') << 8 | ord('R') << 16 | ord('3') << 24

FULL_BUFFERS = 8        # up to 4 held (detector, next frame, screen, flip): 4 stay queued
SMALL_BUFFERS = 4
MAX_SKEW_NS = 16_000_000    # full and small frame belong together if finished this close


class PlanePixFormat(C.Structure):
    _pack_ = 1
    _fields_ = [('sizeimage', C.c_uint32), ('bytesperline', C.c_uint32),
                ('reserved', C.c_uint16 * 6)]


class PixFormatMplane(C.Structure):
    _pack_ = 1
    _fields_ = [('width', C.c_uint32), ('height', C.c_uint32), ('pixelformat', C.c_uint32),
                ('field', C.c_uint32), ('colorspace', C.c_uint32),
                ('plane_fmt', PlanePixFormat * 8), ('num_planes', C.c_uint8),
                ('flags', C.c_uint8), ('ycbcr_enc', C.c_uint8), ('quantization', C.c_uint8),
                ('xfer_func', C.c_uint8), ('reserved', C.c_uint8 * 7)]


class FormatUnion(C.Union):
    _fields_ = [('pix_mp', PixFormatMplane), ('raw', C.c_uint8 * 200),
                ('align', C.c_uint64)]    # the C union holds pointers


class Format(C.Structure):
    _fields_ = [('type', C.c_uint32), ('fmt', FormatUnion)]


class RequestBuffers(C.Structure):
    _fields_ = [('count', C.c_uint32), ('type', C.c_uint32), ('memory', C.c_uint32),
                ('capabilities', C.c_uint32), ('flags', C.c_uint8), ('reserved', C.c_uint8 * 3)]


class PlaneM(C.Union):
    _fields_ = [('mem_offset', C.c_uint32), ('userptr', C.c_ulong), ('fd', C.c_int32)]


class Plane(C.Structure):
    _fields_ = [('bytesused', C.c_uint32), ('length', C.c_uint32), ('m', PlaneM),
                ('data_offset', C.c_uint32), ('reserved', C.c_uint32 * 11)]


class Timeval(C.Structure):
    _fields_ = [('tv_sec', C.c_long), ('tv_usec', C.c_long)]


class BufferM(C.Union):
    _fields_ = [('offset', C.c_uint32), ('userptr', C.c_ulong), ('planes', C.POINTER(Plane)),
                ('fd', C.c_int32)]


class Buffer(C.Structure):
    _fields_ = [('index', C.c_uint32), ('type', C.c_uint32), ('bytesused', C.c_uint32),
                ('flags', C.c_uint32), ('field', C.c_uint32), ('timestamp', Timeval),
                ('timecode', C.c_uint32 * 4), ('sequence', C.c_uint32), ('memory', C.c_uint32),
                ('m', BufferM), ('length', C.c_uint32), ('reserved2', C.c_uint32),
                ('request_fd', C.c_int32)]


class ExportBuffer(C.Structure):
    _fields_ = [('type', C.c_uint32), ('index', C.c_uint32), ('plane', C.c_uint32),
                ('flags', C.c_uint32), ('fd', C.c_int32), ('reserved', C.c_uint32 * 11)]


def ioc(direction, number, struct):
    """Linux ioctl number for the V4L2 group 'V'. direction: 1 write, 3 read and write."""
    return direction << 30 | C.sizeof(struct) << 16 | ord('V') << 8 | number


VIDIOC_G_FMT = ioc(3, 4, Format)
VIDIOC_S_FMT = ioc(3, 5, Format)
VIDIOC_REQBUFS = ioc(3, 8, RequestBuffers)
VIDIOC_QUERYBUF = ioc(3, 9, Buffer)
VIDIOC_QBUF = ioc(3, 15, Buffer)
VIDIOC_EXPBUF = ioc(3, 16, ExportBuffer)
VIDIOC_DQBUF = ioc(3, 17, Buffer)
VIDIOC_STREAMON = ioc(1, 18, C.c_int)
VIDIOC_STREAMOFF = ioc(1, 19, C.c_int)


def ioctl(fd, request, arg):
    import fcntl    # Linux only
    fcntl.ioctl(fd, request, arg)


class Frame:
    """One full-size camera buffer. Call release() when the display no longer shows it."""

    def __init__(self, device, index, timestamp):
        self.device = device
        self.index = index
        self.timestamp = timestamp    # ns, monotonic
        self.dmabuf_fd = device.dmabuf_fds[index]
        self.pitch = device.pitch
        self.width = device.width
        self.height = device.height
        self.released = False

    def release(self):
        if not self.released:
            self.released = True
            self.device.queue(self.index)


class VideoDevice:
    """One capture device. export=True: DMABUF handles. Otherwise: CPU mappings."""

    def __init__(self, path, width, height, buffers, export):
        self.path = path
        self.dmabuf_fds = []
        self.maps = []
        self.streaming = False
        self.fd = os.open(path, os.O_RDWR | os.O_NONBLOCK)
        try:
            self._setup(width, height, buffers, export)
        except BaseException:
            self.close()
            raise

    def _setup(self, width, height, buffers, export):
        fmt = Format(type=CAPTURE_MPLANE)
        ioctl(self.fd, VIDIOC_G_FMT, fmt)    # set earlier by kv260cam.set_formats()
        pix = fmt.fmt.pix_mp
        # Set it again with num_planes = 1: this driver stores num_planes as given and starts
        # at 0, and v4l2-ctl passes back the 0 it read, so after boot it is still 0.
        pix.width, pix.height, pix.pixelformat, pix.num_planes = width, height, FOURCC_BGR3, 1
        ioctl(self.fd, VIDIOC_S_FMT, fmt)
        got = (pix.width, pix.height, pix.pixelformat, pix.num_planes)
        if got != (width, height, FOURCC_BGR3, 1):
            raise RuntimeError(f'{self.path}: unexpected format {got}')
        self.width, self.height = width, height
        self.pitch = pix.plane_fmt[0].bytesperline

        request = RequestBuffers(count=buffers, type=CAPTURE_MPLANE, memory=MEMORY_MMAP)
        ioctl(self.fd, VIDIOC_REQBUFS, request)
        if request.count < buffers:
            raise RuntimeError(f'{self.path}: only {request.count} buffers (CMA memory low?)')

        for index in range(buffers):
            if export:
                exported = ExportBuffer(type=CAPTURE_MPLANE, index=index,
                                        flags=os.O_CLOEXEC | os.O_RDWR)
                ioctl(self.fd, VIDIOC_EXPBUF, exported)
                self.dmabuf_fds.append(exported.fd)
            else:
                buffer, planes = self._buffer(index)
                ioctl(self.fd, VIDIOC_QUERYBUF, buffer)
                self.maps.append(mmap.mmap(self.fd, planes[0].length, mmap.MAP_SHARED,
                                           mmap.PROT_READ, offset=planes[0].m.mem_offset))
            self.queue(index)

    def _buffer(self, index=0):
        planes = (Plane * 1)()
        buffer = Buffer(index=index, type=CAPTURE_MPLANE, memory=MEMORY_MMAP, length=1)
        buffer.m.planes = C.cast(planes, C.POINTER(Plane))
        return buffer, planes

    def start(self):
        ioctl(self.fd, VIDIOC_STREAMON, C.c_int(CAPTURE_MPLANE))
        self.streaming = True

    def queue(self, index):
        if self.fd is not None:
            ioctl(self.fd, VIDIOC_QBUF, self._buffer(index)[0])

    def dequeue(self):
        """(index, timestamp in ns) of a filled buffer, or None if none is waiting."""
        buffer, _planes = self._buffer()
        try:
            ioctl(self.fd, VIDIOC_DQBUF, buffer)
        except BlockingIOError:
            return None
        stamp = buffer.timestamp.tv_sec * 1_000_000_000 + buffer.timestamp.tv_usec * 1000
        return buffer.index, stamp

    def newest(self, current, timeout):
        """Newest filled buffer, older ones going back to the driver. current: the one already
        taken, kept if nothing newer is waiting. Waits up to timeout seconds when it is None."""
        deadline = time.monotonic() + timeout
        while True:
            item = self.dequeue()
            if item is not None:
                if current is not None:
                    self.queue(current[0])
                current = item
                continue
            if current is not None:
                return current
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([self.fd], [], [], left)[0]:
                raise TimeoutError(f'{self.path}: no frame')

    def array(self, index):
        """Copy of a mapped buffer as height x width x 3."""
        view = np.frombuffer(self.maps[index], np.uint8, self.pitch * self.height)
        return view.reshape(self.height, self.pitch)[:, :self.width * 3].reshape(
            self.height, self.width, 3).copy()

    def close(self):
        if self.fd is None:
            return
        if self.streaming:
            ioctl(self.fd, VIDIOC_STREAMOFF, C.c_int(CAPTURE_MPLANE))
        for mapping in self.maps:
            mapping.close()
        for fd in self.dmabuf_fds:
            os.close(fd)
        os.close(self.fd)
        self.fd = None


def pick_pair(full, small, timeout=5):
    """Newest (full, small) buffers finished within MAX_SKEW_NS of each other."""
    a = full.newest(None, timeout)
    b = small.newest(None, timeout)
    for _ in range(10):
        a = full.newest(a, timeout)
        b = small.newest(b, timeout)
        if abs(a[1] - b[1]) <= MAX_SKEW_NS:
            return a, b
        if a[1] < b[1]:    # give the older one back and wait for its next
            full.queue(a[0])
            a = full.newest(None, timeout)
        else:
            small.queue(b[0])
            b = small.newest(None, timeout)
    raise RuntimeError('full and small streams do not line up')


class DmabufCamera:
    """pairs() yields (Frame, small): the full frame as a DMABUF, and the detector's
    288 x 512 x 3 R,G,B copy with kv260cam.fix_small() applied. The full frame gets no
    colour fix."""

    def __init__(self, set_up=True):
        self.set_up = set_up
        self.full = self.small = None

    def __enter__(self):
        if self.set_up:
            kv260cam.load_fpga()
            kv260cam.set_formats()
        try:
            self.full = VideoDevice(kv260cam.full_device(), kv260cam.WIDTH, kv260cam.HEIGHT,
                                    FULL_BUFFERS, export=True)
            self.small = VideoDevice(kv260cam.small_device(), kv260cam.SMALL_WIDTH,
                                     kv260cam.SMALL_HEIGHT,
                                     SMALL_BUFFERS, export=False)
            self.full.start()     # the pipeline runs only once both have started
            self.small.start()
            a, b = pick_pair(self.full, self.small)
            self.full.queue(a[0])
            self.small.queue(b[0])
            kv260cam.write_sensor_registers()    # stream start resets them
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        for device in (self.full, self.small):
            if device is not None:
                device.close()

    def pairs(self):
        """Newest pair each time. The caller releases each Frame."""
        while True:
            try:
                (index, stamp), (small_index, _) = pick_pair(self.full, self.small)
            except TimeoutError:
                return
            small = self.small.array(small_index)
            self.small.queue(small_index)
            yield Frame(self.full, index, stamp), kv260cam.fix_small(small)
