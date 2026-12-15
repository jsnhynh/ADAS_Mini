#!/usr/bin/env python3
"""Run on the KV260 before trusting the hardware overlay. Stop other camera and HDMI programs.

    sudo python3 probe_planes.py          checks, nothing is shown
    sudo python3 probe_planes.py --show   also 20 s of camera with test boxes on HDMI

Prints PASS or FAIL per assumption that overlay_planes.py and v4l2_capture.py make.
"""
import argparse
import mmap
import time
import zlib

import kv260cam
import overlay_planes as op
import v4l2_capture as vc

failures = []


def check(ok, what):
    print(('PASS  ' if ok else 'FAIL  ') + what)
    if not ok:
        failures.append(what)
    return ok


def name(code):
    return code.to_bytes(4, 'little').decode(errors='replace')


def probe_planes(drm):
    planes = drm.planes()
    for plane in planes:
        print(f"plane {plane['id']}: formats {[name(f) for f in plane['formats']]}")
        print('    properties', {key: value for key, (_, value) in plane['props'].items()})
    video = [p for p in planes if p['props']['type'][1] == op.PLANE_OVERLAY]
    graphics = [p for p in planes if p['props']['type'][1] == op.PLANE_PRIMARY]
    check(any(op.VIDEO_FORMAT in p['formats'] for p in video),
          'video (overlay) plane takes BG24, the camera bytes R,G,B')
    check(any(op.GRAPHICS_FORMAT in p['formats'] for p in graphics),
          'graphics (primary) plane takes AR24')
    check(any('g_alpha_en' in p['props'] for p in graphics),
          'graphics plane has g_alpha_en (global alpha can be switched off)')
    connector, mode, _, _ = drm.connector(kv260cam.WIDTH, kv260cam.HEIGHT)
    check(True, f'connector {connector} has {mode.name.decode()} at {mode.vrefresh} Hz')


def probe_camera(drm):
    with vc.DmabufCamera() as camera:
        check(True, f'both streams run; VIDIOC_EXPBUF worked on {camera.full.path}')
        print(f'    pitch {camera.full.pitch} bytes')
        pairs = camera.pairs()
        held, _ = next(pairs)
        fb, handle = drm.import_dmabuf(held.dmabuf_fd, held.width, held.height, held.pitch)
        check(True, 'DisplayPort imported a camera DMABUF as a BG24 framebuffer')
        drm.lib.drmModeRmFB(drm.fd, fb)
        drm.lib.drmIoctl(drm.fd, op.IOCTL_GEM_CLOSE, op.C.byref(op.GemClose(handle=handle)))

        # Does the VDMA leave a buffer alone while we hold it? The display relies on this
        view = mmap.mmap(held.dmabuf_fd, held.pitch * held.height, mmap.MAP_SHARED, mmap.PROT_READ)
        changed = 0
        before = zlib.crc32(view)
        start = time.monotonic()
        stamps = []
        for count, (frame, _) in enumerate(pairs, 1):
            stamps.append(frame.timestamp)
            frame.release()
            now = zlib.crc32(view)
            changed += now != before
            before = now
            if count == 90:
                break
        seconds = time.monotonic() - start
        view.close()
        check(changed == 0, f'a held buffer is not overwritten ({changed} changes in 90 frames)')
        print(f'    {len(stamps) / seconds:.1f} pairs/s (includes checksum time)')


def show(seconds=20):
    boxes = [((100, 150, 500, 450), (0, 255, 0), 'green test 20 m'),
             ((640, 250, 900, 500), (255, 255, 0), 'yellow test 8 m'),
             ((950, 400, 1200, 650), (255, 0, 0), 'red test 3 m')]
    print(f'{seconds} s on HDMI. Expect: live camera, three boxes with labels, camera visible')
    print('inside the boxes, red box really red, no flicker or tearing.')
    with vc.DmabufCamera() as camera, op.OverlayPlanes() as planes:
        end = time.monotonic() + seconds
        for count, (frame, _) in enumerate(camera.pairs()):
            shift = count % 60    # moving boxes show whether clearing works
            planes.draw_boxes([((x1 + shift, y1, x2 + shift, y2), colour, text)
                               for (x1, y1, x2, y2), colour, text in boxes])
            planes.show(frame)
            if time.monotonic() > end:
                break


def main():
    parser = argparse.ArgumentParser(description='Probe the KV260 for the hardware overlay')
    parser.add_argument('--show', action='store_true', help='also show camera and test boxes')
    arguments = parser.parse_args()
    kv260cam.load_fpga()

    drm = op.Drm()
    try:
        probe_planes(drm)
        probe_camera(drm)
    finally:
        drm.close()
    if arguments.show:
        show()
    print(f'{len(failures)} failed')
    raise SystemExit(1 if failures else 0)


if __name__ == '__main__':
    main()
