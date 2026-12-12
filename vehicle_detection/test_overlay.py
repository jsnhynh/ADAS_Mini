"""Tests that need no board: drawing, clearing, buffer ownership and frame pairing.

    python -m unittest test_overlay      (in this folder; needs numpy and OpenCV)

They use fakes for the DRM device and the cameras, so they say nothing about the hardware.
"""
import mmap
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))    # kv260cam
import overlay_planes as op    # noqa: E402
import v4l2_capture as vc      # noqa: E402

RED, GREEN = (255, 0, 0), (0, 255, 0)
BOX = ((100, 200, 300, 320), RED, 'car 12 m')


def canvas(width=640, height=480):
    return op.Canvas(np.full((height, width, 4), 7, np.uint8))


class CanvasTest(unittest.TestCase):
    def test_starts_transparent(self):
        self.assertFalse(canvas().pixels.any())

    def test_box_edges_are_opaque_bgra_and_inside_is_clear(self):
        c = canvas()
        c.draw([BOX])
        for y, x in ((200, 150), (320, 150), (260, 100), (260, 300)):
            self.assertEqual(tuple(c.pixels[y, x]), (0, 0, 255, 255), (y, x))
        self.assertFalse(c.pixels[205:315, 105:295].any())

    def test_label_has_opaque_black_text_on_box_colour(self):
        c = canvas()
        c.draw([BOX])
        x1, y1, x2, y2 = c.painted[-1]    # the label strip
        self.assertEqual((x1, y2), (100, 201))
        strip = c.pixels[y1:y2, x1:x2]
        self.assertTrue((strip[..., 3] == 255).all())    # never see-through
        self.assertGreater((strip[..., 2] < 64).sum(), 50)    # dark letters
        self.assertEqual(tuple(strip[0, 0]), (0, 0, 255, 255))

    def test_next_draw_clears_everything_painted(self):
        c = canvas()
        c.draw([BOX, ((10, 5, 60, 40), GREEN, 'bus 30 m')])
        c.draw([])
        self.assertFalse(c.pixels.any())
        self.assertEqual(c.painted, [])

    def test_clearing_touches_only_what_was_painted(self):
        c = canvas()
        c.draw([BOX])
        c.pixels[260, 200] = 9    # inside the box, never painted
        c.draw([])
        self.assertEqual(tuple(c.pixels[260, 200]), (9, 9, 9, 9))

    def test_all_changes_are_inside_painted_rectangles(self):
        c = canvas()
        c.draw([BOX, ((600, 0, 700, 600), GREEN, 'truck 100 m')])
        inside = np.zeros(c.pixels.shape[:2], bool)
        for x1, y1, x2, y2 in c.painted:
            inside[y1:y2, x1:x2] = True
        self.assertFalse(c.pixels[~inside].any())

    def test_boxes_off_screen_are_clipped(self):
        c = canvas()
        c.draw([((-50, -50, 20, 20), RED, 'car 1 m'), ((630, 470, 900, 900), RED, 'x'),
                ((700, 500, 800, 600), RED, 'gone')])
        for x1, y1, x2, y2 in c.painted:
            self.assertTrue(0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 480)


class FakeLib:
    def drmModeRmFB(self, *_):
        return 0

    def drmIoctl(self, *_):
        return 0

    def drmModeDestroyPropertyBlob(self, *_):
        return 0


class FakeDrm:
    """Records commits instead of showing them."""
    lib, fd = FakeLib(), -1

    def __init__(self):
        self.commits = []

    def import_dmabuf(self, fd, *_):
        return 100 + fd, fd

    def commit(self, changes):
        self.commits.append(changes)

    def close(self):
        pass


class FakeFrame:
    width, height, pitch = 64, 48, 192

    def __init__(self, index, log):
        self.index = self.dmabuf_fd = index
        self.log = log

    def release(self):
        self.log.append(self.index)


class FakePlanes(op.OverlayPlanes):
    def __enter__(self):
        # The real __enter__ with a stand-in device and anonymous mappings for the buffers
        real = op.Drm
        op.Drm = FakeDrm
        try:
            return super().__enter__()
        finally:
            op.Drm = real

    def _set_up(self):
        names = ['FB_ID', 'CRTC_ID', 'SRC_X', 'SRC_Y', 'SRC_W', 'SRC_H', 'CRTC_X', 'CRTC_Y',
                 'CRTC_W', 'CRTC_H', 'g_alpha_en']
        props = {name: (i, 0) for i, name in enumerate(names)}
        self.crtc = 40
        self.video = {'id': 1, 'props': props}
        self.graphics = {'id': 2, 'props': props}
        for fb in (11, 12):
            mapping = mmap.mmap(-1, 64 * 48 * 4)
            self.buffers.append((fb, fb, mapping))
            self.canvases.append(op.Canvas(
                np.frombuffer(mapping, np.uint8).reshape(48, 64, 4)))


class FlipTest(unittest.TestCase):
    def test_frame_is_released_only_after_a_later_flip_finished(self):
        released = []
        with FakePlanes(64, 48) as planes:
            for index in range(5):
                planes.draw_boxes([((5, 20, 30, 40), RED, 'a')])
                planes.show(FakeFrame(index, released))
                # index is being flipped to, index - 1 may still be on screen
                self.assertEqual(released, list(range(index - 1)))

    def test_graphics_buffers_alternate_and_alpha_is_set_once(self):
        with FakePlanes(64, 48) as planes:
            for index in range(4):
                planes.draw_boxes([])
                planes.show(FakeFrame(index, []))
            planes._finish_flip()
            commits = planes.drm.commits
        graphics_fbs = [dict(((o, p), v) for o, p, v in c)[(2, 0)] for c in commits]
        self.assertEqual(graphics_fbs, [11, 12, 11, 12])
        alpha_settings = [c for commit in commits for c in commit if c[1] == 10]
        self.assertEqual(alpha_settings, [(2, 10, 0)])


class FakeDevice:
    """Frames finishing at given times; each newest() call sees what is ready."""

    def __init__(self, stamps_ms):
        self.waiting = [(i, int(t * 1e6)) for i, t in enumerate(stamps_ms)]
        self.returned = []

    def queue(self, index):
        self.returned.append(index)

    def newest(self, current, timeout):
        if current is None:
            if not self.waiting:
                raise TimeoutError
            return self.waiting.pop(0)
        return current


class PairTest(unittest.TestCase):
    def test_matching_frames_are_paired(self):
        a, b = vc.pick_pair(FakeDevice([100]), FakeDevice([103]))
        self.assertEqual((a[0], b[0]), (0, 0))

    def test_stale_frame_is_given_back_for_the_next(self):
        full = FakeDevice([66, 100])
        a, b = vc.pick_pair(full, FakeDevice([101]))
        self.assertEqual((a[0], b[0]), (1, 0))
        self.assertEqual(full.returned, [0])

    def test_stopped_stream_times_out(self):
        with self.assertRaises(TimeoutError):
            vc.pick_pair(FakeDevice([100]), FakeDevice([]))


if __name__ == '__main__':
    unittest.main()
