"""Camera on the DisplayPort video plane, boxes on the graphics plane, blended by hardware.

    with DmabufCamera() as camera, OverlayPlanes() as planes:
        frame, small = next(camera.pairs())
        planes.draw_boxes([((x1, y1, x2, y2), (r, g, b), 'car 12 m')])
        planes.show(frame)    # flips both planes; releases the frame shown before

Uses libdrm through ctypes (atomic mode setting). Facts relied on, from the 2023.1 kernel's
zynqmp_disp.c: graphics is the primary plane and video the overlay; neither scales nor moves,
and both must be the same size; the graphics plane starts with global alpha on (property
"g_alpha_en"), which must be off for per-pixel alpha. Not yet tried on the board: run
probe_planes.py there first.
"""
import ctypes as C
import mmap
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np


# ---------------------------------------------------------------- drawing (no hardware)

FONT = cv2.FONT_HERSHEY_SIMPLEX
LINE = 2    # box line width


def clip(x1, y1, x2, y2, width, height):
    """Rectangle (right and bottom excluded) kept inside the screen, or None if empty."""
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(x2, width), min(y2, height)
    return (x1, y1, x2, y2) if x1 < x2 and y1 < y2 else None


class Canvas:
    """Boxes and labels on a transparent B,G,R,A image (DRM ARGB8888).

    pixels may be display memory, which is slow to read: it is only ever written. Text is
    rendered in ordinary memory and copied across. Each Canvas remembers what it painted, so
    the next draw() clears only that."""

    def __init__(self, pixels):
        self.pixels = pixels    # height x width x 4
        self.painted = []       # rectangles (x1, y1, x2, y2)
        self.pixels[:] = 0

    def draw(self, boxes):
        """Replace the picture with boxes: [((x1, y1, x2, y2), (r, g, b), label), ...]."""
        for x1, y1, x2, y2 in self.painted:
            self.pixels[y1:y2, x1:x2] = 0
        self.painted = []
        for box, colour, label in boxes:
            self._box(box, colour, label)

    def _fill(self, rect, value):
        height, width = self.pixels.shape[:2]
        rect = clip(*rect, width, height)
        if rect:
            x1, y1, x2, y2 = rect
            self.pixels[y1:y2, x1:x2] = value
            self.painted.append(rect)

    def _box(self, box, colour, label):
        x1, y1, x2, y2 = (int(v) for v in box)
        r, g, b = colour
        paint = (b, g, r, 255)
        right, bottom = x2 + 1, y2 + 1
        self._fill((x1, y1, right, y1 + LINE), paint)
        self._fill((x1, bottom - LINE, right, bottom), paint)
        self._fill((x1, y1, x1 + LINE, bottom), paint)
        self._fill((right - LINE, y1, right, bottom), paint)
        if label:
            self._label(x1, y1, label, paint)

    def _label(self, x1, y1, text, paint):
        """Black text on a strip of the box colour above the box (as detect.draw)."""
        (text_width, text_height), baseline = cv2.getTextSize(text, FONT, 0.55, 1)
        strip_width = text_width + 7
        strip_height = text_height + baseline + 5
        strip = np.empty((strip_height, strip_width, 4), np.uint8)
        strip[:] = paint
        # Alpha 255: the letters are opaque black, not see-through
        cv2.putText(strip, text, (3, text_height + 2), FONT, 0.55, (0, 0, 0, 255), 1, cv2.LINE_AA)

        top = max(y1 - strip_height + 1, 0)
        height, width = self.pixels.shape[:2]
        rect = clip(x1, top, x1 + strip_width, top + strip_height, width, height)
        if rect:
            left, upper, right, lower = rect
            self.pixels[upper:lower, left:right] = strip[upper - top:lower - top,
                                                         left - x1:right - x1]
            self.painted.append(rect)


# ---------------------------------------------------------------- libdrm (names as in its headers)

def fourcc(code):
    return int.from_bytes(code.encode(), 'little')


# Camera bytes in memory are R,G,B, which DRM calls BGR888. No conversion needed
VIDEO_FORMAT = fourcc('BG24')      # DRM_FORMAT_BGR888
GRAPHICS_FORMAT = fourcc('AR24')   # DRM_FORMAT_ARGB8888: bytes B,G,R,A

CLIENT_CAP_UNIVERSAL_PLANES = 2
CLIENT_CAP_ATOMIC = 3
ATOMIC_ALLOW_MODESET = 0x400
CONNECTED = 1
OBJECT_CRTC, OBJECT_CONNECTOR, OBJECT_PLANE = 0xcccccccc, 0xc0c0c0c0, 0xeeeeeeee
PLANE_OVERLAY, PLANE_PRIMARY = 0, 1


class ModeInfo(C.Structure):
    _fields_ = [('clock', C.c_uint32)] + [(n, C.c_uint16) for n in (
        'hdisplay', 'hsync_start', 'hsync_end', 'htotal', 'hskew',
        'vdisplay', 'vsync_start', 'vsync_end', 'vtotal', 'vscan')] + [
        ('vrefresh', C.c_uint32), ('flags', C.c_uint32), ('type', C.c_uint32),
        ('name', C.c_char * 32)]


U32P = C.POINTER(C.c_uint32)


class Resources(C.Structure):
    _fields_ = [('count_fbs', C.c_int), ('fbs', U32P), ('count_crtcs', C.c_int), ('crtcs', U32P),
                ('count_connectors', C.c_int), ('connectors', U32P),
                ('count_encoders', C.c_int), ('encoders', U32P),
                ('min_width', C.c_uint32), ('max_width', C.c_uint32),
                ('min_height', C.c_uint32), ('max_height', C.c_uint32)]


class Connector(C.Structure):
    _fields_ = [('connector_id', C.c_uint32), ('encoder_id', C.c_uint32),
                ('connector_type', C.c_uint32), ('connector_type_id', C.c_uint32),
                ('connection', C.c_int), ('mmWidth', C.c_uint32), ('mmHeight', C.c_uint32),
                ('subpixel', C.c_int), ('count_modes', C.c_int), ('modes', C.POINTER(ModeInfo)),
                ('count_props', C.c_int), ('props', U32P),
                ('prop_values', C.POINTER(C.c_uint64)),
                ('count_encoders', C.c_int), ('encoders', U32P)]


class PlaneResources(C.Structure):
    _fields_ = [('count_planes', C.c_uint32), ('planes', U32P)]


class DrmPlane(C.Structure):
    _fields_ = [('count_formats', C.c_uint32), ('formats', U32P), ('plane_id', C.c_uint32),
                ('crtc_id', C.c_uint32), ('fb_id', C.c_uint32), ('crtc_x', C.c_uint32),
                ('crtc_y', C.c_uint32), ('x', C.c_uint32), ('y', C.c_uint32),
                ('possible_crtcs', C.c_uint32), ('gamma_size', C.c_uint32)]


class ObjectProperties(C.Structure):
    _fields_ = [('count_props', C.c_uint32), ('props', U32P),
                ('prop_values', C.POINTER(C.c_uint64))]


class Property(C.Structure):
    _fields_ = [('prop_id', C.c_uint32), ('flags', C.c_uint32), ('name', C.c_char * 32),
                ('count_values', C.c_int), ('values', C.POINTER(C.c_uint64)),
                ('count_enums', C.c_int), ('enums', C.c_void_p),
                ('count_blobs', C.c_int), ('blob_ids', U32P)]


class CreateDumb(C.Structure):
    _fields_ = [('height', C.c_uint32), ('width', C.c_uint32), ('bpp', C.c_uint32),
                ('flags', C.c_uint32), ('handle', C.c_uint32), ('pitch', C.c_uint32),
                ('size', C.c_uint64)]


class MapDumb(C.Structure):
    _fields_ = [('handle', C.c_uint32), ('pad', C.c_uint32), ('offset', C.c_uint64)]


class DestroyDumb(C.Structure):
    _fields_ = [('handle', C.c_uint32)]


class GemClose(C.Structure):
    _fields_ = [('handle', C.c_uint32), ('pad', C.c_uint32)]


def drm_ioc(direction, number, struct):
    return direction << 30 | C.sizeof(struct) << 16 | ord('d') << 8 | number


IOCTL_GEM_CLOSE = drm_ioc(1, 0x09, GemClose)
IOCTL_CREATE_DUMB = drm_ioc(3, 0xB2, CreateDumb)
IOCTL_MAP_DUMB = drm_ioc(3, 0xB3, MapDumb)
IOCTL_DESTROY_DUMB = drm_ioc(3, 0xB4, DestroyDumb)

# name: (return type, argument types)
PROTOTYPES = {
    'drmOpen': (C.c_int, [C.c_char_p, C.c_char_p]),
    'drmClose': (C.c_int, [C.c_int]),
    'drmIoctl': (C.c_int, [C.c_int, C.c_ulong, C.c_void_p]),
    'drmSetClientCap': (C.c_int, [C.c_int, C.c_uint64, C.c_uint64]),
    'drmModeGetResources': (C.POINTER(Resources), [C.c_int]),
    'drmModeFreeResources': (None, [C.POINTER(Resources)]),
    'drmModeGetConnector': (C.POINTER(Connector), [C.c_int, C.c_uint32]),
    'drmModeFreeConnector': (None, [C.POINTER(Connector)]),
    'drmModeGetPlaneResources': (C.POINTER(PlaneResources), [C.c_int]),
    'drmModeFreePlaneResources': (None, [C.POINTER(PlaneResources)]),
    'drmModeGetPlane': (C.POINTER(DrmPlane), [C.c_int, C.c_uint32]),
    'drmModeFreePlane': (None, [C.POINTER(DrmPlane)]),
    'drmModeObjectGetProperties': (C.POINTER(ObjectProperties),
                                   [C.c_int, C.c_uint32, C.c_uint32]),
    'drmModeFreeObjectProperties': (None, [C.POINTER(ObjectProperties)]),
    'drmModeGetProperty': (C.POINTER(Property), [C.c_int, C.c_uint32]),
    'drmModeFreeProperty': (None, [C.POINTER(Property)]),
    'drmModeCreatePropertyBlob': (C.c_int, [C.c_int, C.c_void_p, C.c_size_t, U32P]),
    'drmModeDestroyPropertyBlob': (C.c_int, [C.c_int, C.c_uint32]),
    'drmModeAtomicAlloc': (C.c_void_p, []),
    'drmModeAtomicFree': (None, [C.c_void_p]),
    'drmModeAtomicAddProperty': (C.c_int, [C.c_void_p, C.c_uint32, C.c_uint32, C.c_uint64]),
    'drmModeAtomicCommit': (C.c_int, [C.c_int, C.c_void_p, C.c_uint32, C.c_void_p]),
    'drmModeAddFB2': (C.c_int, [C.c_int, C.c_uint32, C.c_uint32, C.c_uint32, U32P, U32P, U32P,
                                U32P, C.c_uint32]),
    'drmModeRmFB': (C.c_int, [C.c_int, C.c_uint32]),
    'drmPrimeFDToHandle': (C.c_int, [C.c_int, C.c_int, U32P]),
}


def load_libdrm():
    library = C.CDLL('libdrm.so.2', use_errno=True)
    for name, (result, arguments) in PROTOTYPES.items():
        function = getattr(library, name)
        function.restype = result
        function.argtypes = arguments
    return library


class Drm:
    """The DisplayPort's DRM device: finding objects, buffers and atomic commits."""

    def __init__(self):
        self.lib = load_libdrm()
        # By bus id as kmssink does; the driver's name on this kernel is 'xlnx'
        self.fd = self.lib.drmOpen(None, b'fd4a0000.display')
        if self.fd < 0:
            self.fd = self.lib.drmOpen(b'xlnx', None)
        if self.fd < 0:
            raise RuntimeError('DisplayPort DRM device not found')
        self.check(self.lib.drmSetClientCap(self.fd, CLIENT_CAP_UNIVERSAL_PLANES, 1),
                   'universal planes')
        self.check(self.lib.drmSetClientCap(self.fd, CLIENT_CAP_ATOMIC, 1), 'atomic')

    def check(self, result, what):
        if result < 0:
            error = C.get_errno()
            raise OSError(error, f'DRM {what} failed: {os.strerror(error)}')

    def close(self):
        self.lib.drmClose(self.fd)

    def properties(self, object_id, object_type):
        """{name: (property id, current value)}"""
        found = {}
        pointer = self.lib.drmModeObjectGetProperties(self.fd, object_id, object_type)
        if not pointer:
            raise RuntimeError(f'no properties for DRM object {object_id}')
        for i in range(pointer.contents.count_props):
            prop = self.lib.drmModeGetProperty(self.fd, pointer.contents.props[i])
            found[prop.contents.name.decode()] = (prop.contents.prop_id,
                                                  pointer.contents.prop_values[i])
            self.lib.drmModeFreeProperty(prop)
        self.lib.drmModeFreeObjectProperties(pointer)
        return found

    def connector(self, width, height):
        """(connector id, mode, crtc id, crtc index) for a connected screen with this mode."""
        resources = self.lib.drmModeGetResources(self.fd)
        if not resources:
            raise RuntimeError('no DRM resources')
        res = resources.contents
        try:
            for i in range(res.count_connectors):
                pointer = self.lib.drmModeGetConnector(self.fd, res.connectors[i])
                if not pointer:
                    continue
                try:
                    conn = pointer.contents
                    if conn.connection != CONNECTED:
                        continue
                    modes = [ModeInfo.from_buffer_copy(conn.modes[m])
                             for m in range(conn.count_modes)]
                    modes = [m for m in modes if (m.hdisplay, m.vdisplay) == (width, height)]
                    if not modes:
                        continue
                    mode = min(modes, key=lambda m: abs(m.vrefresh - 60))
                    return conn.connector_id, mode, res.crtcs[0], 0
                finally:
                    self.lib.drmModeFreeConnector(pointer)
        finally:
            self.lib.drmModeFreeResources(resources)
        raise RuntimeError(f'no connected screen with a {width}x{height} mode')

    def planes(self):
        """[{id, formats, possible_crtcs, props}, ...]"""
        pointer = self.lib.drmModeGetPlaneResources(self.fd)
        if not pointer:
            raise RuntimeError('no DRM planes')
        found = []
        for i in range(pointer.contents.count_planes):
            plane = self.lib.drmModeGetPlane(self.fd, pointer.contents.planes[i])
            p = plane.contents
            found.append({'id': p.plane_id,
                          'formats': [p.formats[f] for f in range(p.count_formats)],
                          'possible_crtcs': p.possible_crtcs,
                          'props': self.properties(p.plane_id, OBJECT_PLANE)})
            self.lib.drmModeFreePlane(plane)
        self.lib.drmModeFreePlaneResources(pointer)
        return found

    def commit(self, changes, modeset=False):
        """Apply [(object id, property id, value), ...] together. Returns after the flip."""
        request = self.lib.drmModeAtomicAlloc()
        try:
            for object_id, property_id, value in changes:
                self.check(self.lib.drmModeAtomicAddProperty(request, object_id, property_id,
                                                             value), 'add property')
            flags = ATOMIC_ALLOW_MODESET if modeset else 0
            self.check(self.lib.drmModeAtomicCommit(self.fd, request, flags, None), 'commit')
        finally:
            self.lib.drmModeAtomicFree(request)

    def add_framebuffer(self, width, height, pixel_format, handle, pitch):
        handles = (C.c_uint32 * 4)(handle)
        pitches = (C.c_uint32 * 4)(pitch)
        offsets = (C.c_uint32 * 4)()
        fb = C.c_uint32()
        self.check(self.lib.drmModeAddFB2(self.fd, width, height, pixel_format, handles, pitches,
                                          offsets, C.byref(fb), 0), 'add framebuffer')
        return fb.value

    def import_dmabuf(self, dmabuf_fd, width, height, pitch):
        """Camera buffer -> (framebuffer id, handle). No copy."""
        handle = C.c_uint32()
        self.check(self.lib.drmPrimeFDToHandle(self.fd, dmabuf_fd, C.byref(handle)),
                   'import DMABUF')
        return (self.add_framebuffer(width, height, VIDEO_FORMAT, handle.value, pitch),
                handle.value)

    def dumb_buffer(self, width, height):
        """A CPU-writable ARGB buffer -> (framebuffer id, handle, mapping, pixels)."""
        create = CreateDumb(width=width, height=height, bpp=32)
        self.check(self.lib.drmIoctl(self.fd, IOCTL_CREATE_DUMB, C.byref(create)), 'create buffer')
        where = MapDumb(handle=create.handle)
        self.check(self.lib.drmIoctl(self.fd, IOCTL_MAP_DUMB, C.byref(where)), 'map buffer')
        mapping = mmap.mmap(self.fd, create.size, mmap.MAP_SHARED,
                            mmap.PROT_READ | mmap.PROT_WRITE, offset=where.offset)
        pixels = np.frombuffer(mapping, np.uint8, create.pitch * height)
        pixels = pixels.reshape(height, create.pitch // 4, 4)[:, :width]
        fb = self.add_framebuffer(width, height, GRAPHICS_FORMAT, create.handle, create.pitch)
        return fb, create.handle, mapping, pixels


# ---------------------------------------------------------------- the two planes

class OverlayPlanes:
    """draw_boxes() then show(frame), once per frame.

    show() flips video and graphics in one atomic commit, run on a helper thread so the wait
    for the screen's refresh overlaps the caller's work. A camera frame is released only after
    a later commit has returned."""

    def __init__(self, width=1280, height=720):
        self.width = width
        self.height = height

    def __enter__(self):
        self.drm = Drm()
        self.imported = {}    # camera buffer index -> (framebuffer, handle)
        self.buffers = []     # graphics: (framebuffer, handle, mapping)
        self.canvases = []
        self.back = 0         # graphics buffer to draw into next
        self.boxes = []
        self.pending = None   # commit in progress
        self.queued = None    # frame in that commit
        self.shown = None     # frame on screen before it
        self.enabled = False
        self.mode_blob = None
        self.flipper = ThreadPoolExecutor(1)
        try:
            self._set_up()
        except BaseException:
            self.__exit__()
            raise
        return self

    def _set_up(self):
        drm = self.drm
        connector, mode, crtc, crtc_index = drm.connector(self.width, self.height)
        self.crtc = crtc
        planes = [p for p in drm.planes() if p['possible_crtcs'] >> crtc_index & 1]
        self.video = self._find(planes, PLANE_OVERLAY, VIDEO_FORMAT, 'video')
        self.graphics = self._find(planes, PLANE_PRIMARY, GRAPHICS_FORMAT, 'graphics')
        if 'g_alpha_en' not in self.graphics['props']:
            raise RuntimeError('graphics plane has no g_alpha_en property: run probe_planes.py')

        for _ in range(2):
            fb, handle, mapping, pixels = drm.dumb_buffer(self.width, self.height)
            self.buffers.append((fb, handle, mapping))
            self.canvases.append(Canvas(pixels))

        # Switch both planes off first: they must be equal in size, and the console may be using one
        off = []
        for plane in (self.video, self.graphics):
            off += [(plane['id'], plane['props']['FB_ID'][0], 0),
                    (plane['id'], plane['props']['CRTC_ID'][0], 0)]

        blob = C.c_uint32()
        drm.check(drm.lib.drmModeCreatePropertyBlob(drm.fd, C.byref(mode), C.sizeof(mode),
                                                    C.byref(blob)), 'mode blob')
        self.mode_blob = blob.value
        crtc_props = drm.properties(crtc, OBJECT_CRTC)
        connector_props = drm.properties(connector, OBJECT_CONNECTOR)
        drm.commit(off + [
            (connector, connector_props['CRTC_ID'][0], crtc),
            (crtc, crtc_props['MODE_ID'][0], self.mode_blob),
            (crtc, crtc_props['ACTIVE'][0], 1),
        ], modeset=True)

    def _find(self, planes, kind, pixel_format, what):
        for plane in planes:
            if plane['props']['type'][1] == kind and pixel_format in plane['formats']:
                return plane
        raise RuntimeError(f'no {what} plane with the needed format: run probe_planes.py')

    def _place(self, plane, fb):
        """Properties putting a full-screen framebuffer on a plane. SRC_* are 16.16 fixed point."""
        values = {'FB_ID': fb, 'CRTC_ID': self.crtc,
                  'SRC_X': 0, 'SRC_Y': 0, 'SRC_W': self.width << 16, 'SRC_H': self.height << 16,
                  'CRTC_X': 0, 'CRTC_Y': 0, 'CRTC_W': self.width, 'CRTC_H': self.height}
        return [(plane['id'], plane['props'][name][0], value) for name, value in values.items()]

    def _finish_flip(self):
        """Wait for the commit in progress, then give back the frame it replaced."""
        if self.pending is None:
            return
        pending, self.pending = self.pending, None
        pending.result()    # raises if the commit failed
        if self.shown is not None:
            self.shown.release()
        self.shown, self.queued = self.queued, None

    def draw_boxes(self, boxes):
        """Boxes for the next show(): [((x1, y1, x2, y2), (r, g, b), label), ...]."""
        self._finish_flip()    # until then the back buffer may still be on screen
        self.canvases[self.back].draw(boxes)

    def show(self, frame):
        """Put frame (v4l2_capture.Frame) and the last drawn boxes on screen together."""
        self._finish_flip()
        if frame.index not in self.imported:
            self.imported[frame.index] = self.drm.import_dmabuf(frame.dmabuf_fd, frame.width,
                                                                frame.height, frame.pitch)
        changes = self._place(self.graphics, self.buffers[self.back][0])
        changes += self._place(self.video, self.imported[frame.index][0])
        if not self.enabled:
            # Per-pixel alpha: global alpha off
            changes.append((self.graphics['id'], self.graphics['props']['g_alpha_en'][0], 0))
            self.enabled = True
        self.queued = frame
        self.pending = self.flipper.submit(self.drm.commit, changes)
        self.back = 1 - self.back

    def __exit__(self, *_):
        self.flipper.shutdown(wait=True)
        drm = self.drm
        # Removing a framebuffer that is on screen turns its plane off: do this before the
        # camera buffers are freed
        for fb, handle in self.imported.values():
            drm.lib.drmModeRmFB(drm.fd, fb)
            drm.lib.drmIoctl(drm.fd, IOCTL_GEM_CLOSE, C.byref(GemClose(handle=handle)))
        for canvas in self.canvases:
            canvas.pixels = None    # let the mapping close
        for fb, handle, mapping in self.buffers:
            drm.lib.drmModeRmFB(drm.fd, fb)
            mapping.close()
            drm.lib.drmIoctl(drm.fd, IOCTL_DESTROY_DUMB, C.byref(DestroyDumb(handle=handle)))
        if self.mode_blob:
            drm.lib.drmModeDestroyPropertyBlob(drm.fd, self.mode_blob)
        drm.close()
