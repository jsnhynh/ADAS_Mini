#!/usr/bin/env python3
"""KV260 vehicle detection: camera -> DPU -> boxes with distance -> HDMI

    sudo python3 detect.py      (Ctrl+C stops)
    sudo kv260-detect           (the same, on the detection SD image)

Each vehicle gets a box and a label such as "car 12 m 2.4 s": distance, then time to collision
when it is closing in. Box colour: green far, yellow nearer, red close or about to be reached.

Model: OFA-YOLO (YOLOv5 style, 50 % pruned, trained on COCO) from the AMD Vitis AI 3.5 Model Zoo
(pt_OFA-yolo_0.5_3.5.zip). Exported for a 512 x 288 input and compiled for our DPU
(vivado/dpu_arch.json) into model.xmodel. License: MODEL-LICENSE.
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import kv260cam

MODEL = Path(__file__).resolve().parent / 'model.xmodel'
INPUT_WIDTH, INPUT_HEIGHT = 512, 288    # model input: the 1280 x 720 frame, scaled down

# COCO class number -> name. The model knows 80 classes; we keep these
VEHICLES = {1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}

# The model outputs 3 grids, with cells 8, 16 and 32 input pixels wide. Each cell guesses
# 3 boxes, each starting from one of these sizes (width, height in input pixels)
ANCHORS = {
    8: [(10, 13), (16, 30), (33, 23)],
    16: [(30, 61), (62, 45), (59, 119)],
    32: [(116, 90), (156, 198), (373, 326)],
}

# Box filters
MIN_SCORE = 0.3       # weakest box kept: only keeps a known vehicle going
NEW_SCORE = 0.5       # score needed to start a new vehicle
MAX_OVERLAP = 0.45    # of boxes overlapping more than this, keep only the best
MAX_ASPECT = 4        # a box wider than 4 x its height is not one vehicle

# Tracking, for steadier boxes
SMOOTHING = 0.4       # how far a box moves toward each new detection. 1 = no smoothing
SAME_VEHICLE = 0.3    # overlap needed to match a detection to a known vehicle
SHOW_AFTER = 2        # frames a vehicle must be seen before its box is drawn
KEEP_FOR = 3          # frames a missed vehicle keeps its box

# Distance from box width: distance = FOCAL_PX * real width / box width.
# FOCAL_PX suits the dashcam video on the monitor, as the Pcam sees it. Set it again if the
# camera, monitor or video change. Expect +-30 %
FOCAL_PX = 445
WIDTH_M = {'bicycle': 0.6, 'car': 1.8, 'motorcycle': 0.8, 'bus': 2.55, 'truck': 2.5}
FAR_M = 10            # green beyond this
NEAR_M = 5            # red closer than this, yellow between

# Time to collision (TTC), from how fast a box grows. Needs no calibration
TTC_FRAMES = 40       # box widths used, about 1.5 s
TTC_MIN_FRAMES = 20   # widths needed before a TTC is shown
TTC_SHOW = 10         # seconds: show the TTC below this
WARN_TTC = 3.0        # seconds: a vehicle ahead turns at least yellow
DANGER_TTC = 1.5      # seconds: a vehicle ahead turns red

# Colours are R,G,B: frames are R,G,B
GREEN = (0, 255, 0)
YELLOW = (255, 255, 0)
RED = (255, 0, 0)
BLACK = (0, 0, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ---------------------------------------------------------------- finding vehicles

class Detector:
    """Runs the model on the DPU and returns vehicle boxes."""

    def __init__(self):
        import vart    # Vitis AI runtime: only on the board
        import xir

        # Load the model and take its DPU part. Keep self.graph: the runner uses it
        self.graph = xir.Graph.deserialize(str(MODEL))
        dpu_part = None
        for part in self.graph.get_root_subgraph().toposort_child_subgraph():
            if part.has_attr('device') and part.get_attr('device') == 'DPU':
                dpu_part = part
                break
        self.runner = vart.Runner.create_runner(dpu_part, 'run')

        # The DPU works in int8. Each tensor has a scale: 2 ** fix_point.
        # Input lookup table: pixel 0..255 -> 0..1 -> int8
        fix_point = self.runner.get_input_tensors()[0].get_attr('fix_point')
        table = np.arange(256) / 255 * 2.0 ** fix_point
        self.to_int8 = np.clip(np.rint(table), -128, 127).astype(np.int8)

        # Buffers for the DPU's three output grids, and their scales
        self.outputs = []
        self.scales = []
        for tensor in self.runner.get_output_tensors():
            self.outputs.append(np.empty(tuple(tensor.dims), np.int8))
            self.scales.append(2.0 ** -tensor.get_attr('fix_point'))

    def prepare(self, frame):
        """Frame -> model input: 512 x 288, int8."""
        small = cv2.resize(frame, (INPUT_WIDTH, INPUT_HEIGHT))
        small = cv2.LUT(small, self.to_int8)
        return small[np.newaxis]    # a batch of 1: 1 x 288 x 512 x 3

    def run(self, model_input):
        """Runs the DPU on a prepared input. Returns the vehicles, best first:
        [(name, score, (x1, y1, x2, y2)), ...] in frame pixels."""
        job = self.runner.execute_async([model_input], self.outputs)
        self.runner.wait(job)    # other threads run meanwhile

        boxes = []
        scores = []
        classes = []
        for output, scale in zip(self.outputs, self.scales):
            grid_boxes, grid_scores, grid_classes = decode(output[0], scale)
            boxes.append(grid_boxes)
            scores.append(grid_scores)
            classes.append(grid_classes)
        return pick_boxes(np.concatenate(boxes), np.concatenate(scores), np.concatenate(classes))


def sigmoid(x):
    """Any number -> 0..1."""
    return 1 / (1 + np.exp(-x))


def decode(grid, scale):
    """Candidate boxes in one output grid.

    grid: rows x cols x 255 int8. Per cell, 3 guesses of 85 numbers:
    box x, y, w, h, objectness ("something is here"), then 80 class scores.
    Returns boxes (x1, y1, x2, y2 in model input pixels), scores, classes (index into VEHICLES)."""
    rows, cols = grid.shape[0], grid.shape[1]
    cell = INPUT_WIDTH // cols    # 8, 16 or 32 pixels
    grid = grid.reshape(rows, cols, 3, 85)

    # Only guesses with objectness >= MIN_SCORE can pass (score = objectness x class score)
    objectness = sigmoid(grid[:, :, :, 4].astype(np.float32) * scale)
    row, col, guess = np.nonzero(objectness >= MIN_SCORE)
    values = sigmoid(grid[row, col, guess].astype(np.float32) * scale)    # their 85 numbers, 0..1

    # Score = objectness x best vehicle class score
    class_scores = values[:, 5:]
    vehicle_scores = class_scores[:, list(VEHICLES)]
    classes = vehicle_scores.argmax(axis=1)
    scores = values[:, 4] * vehicle_scores.max(axis=1)

    # Box, YOLOv5 style: the centre moves up to a cell from its cell, the size up to 4 x its anchor
    anchor = np.array(ANCHORS[cell], np.float32)[guess]
    centre_x = (col + 2 * values[:, 0] - 0.5) * cell
    centre_y = (row + 2 * values[:, 1] - 0.5) * cell
    width = anchor[:, 0] * (2 * values[:, 2]) ** 2
    height = anchor[:, 1] * (2 * values[:, 3]) ** 2
    boxes = np.stack([centre_x - width / 2, centre_y - height / 2,
                      centre_x + width / 2, centre_y + height / 2], axis=1)
    return boxes, scores, classes


def pick_boxes(boxes, scores, classes):
    """Candidates -> vehicles: [(name, score, box), ...], best first, in frame pixels.
    Drops flat boxes and duplicates."""
    # Model input pixels -> frame pixels, kept inside the frame
    sx = kv260cam.WIDTH / INPUT_WIDTH
    sy = kv260cam.HEIGHT / INPUT_HEIGHT
    boxes = boxes * [sx, sy, sx, sy]
    boxes = np.clip(boxes, 0, [kv260cam.WIDTH - 1, kv260cam.HEIGHT - 1] * 2)

    # Drop empty boxes and boxes too flat to be one vehicle
    nms_boxes = []    # (x, y, width, height), for OpenCV
    nms_scores = []
    nms_index = []
    for i in range(len(scores)):
        x1, y1, x2, y2 = boxes[i]
        width = x2 - x1
        height = y2 - y1
        if width <= 0 or height <= 0 or width > MAX_ASPECT * height:
            continue
        nms_boxes.append([float(x1), float(y1), float(width), float(height)])
        nms_scores.append(float(scores[i]))
        nms_index.append(i)

    # Of overlapping boxes keep the best, whatever the class: the model
    # sometimes calls one vehicle both car and truck
    kept = cv2.dnn.NMSBoxes(nms_boxes, nms_scores, MIN_SCORE, MAX_OVERLAP)

    names = list(VEHICLES.values())
    found = []
    for k in np.reshape(kept, -1):
        i = nms_index[k]
        found.append((names[classes[i]], float(scores[i]), tuple(boxes[i])))
    found.sort(key=lambda f: f[1], reverse=True)    # best score first
    return found


# ---------------------------------------------------------------- following vehicles

class Vehicle:
    """A vehicle followed from frame to frame."""

    def __init__(self, name, box):
        self.name = name    # from its first detection
        self.box = box      # (x1, y1, x2, y2), smoothed
        self.seen = 1       # frames it was detected in
        self.missed = 0     # frames since it was last detected
        self.times = []     # detection times and detected box widths, for the TTC
        self.widths = []


class Tracker:
    """Steadier boxes. Each detection is matched to the known vehicle it overlaps most,
    whose box then moves only part of the way toward it. A missed vehicle keeps its box
    for a few frames, so boxes don't flicker."""

    def __init__(self):
        self.vehicles = []

    def update(self, found):
        """This frame's detections (best first) -> the vehicles to draw."""
        now = time.monotonic()
        unmatched = list(self.vehicles)

        for name, score, box in found:
            vehicle = best_match(unmatched, box)
            if vehicle is not None:
                unmatched.remove(vehicle)
                vehicle.box = smooth(vehicle.box, box)
                vehicle.seen += 1
                vehicle.missed = 0
            elif score >= NEW_SCORE:
                vehicle = Vehicle(name, box)
                self.vehicles.append(vehicle)
            else:
                continue    # weak detection: only keeps a known vehicle going

            # Remember the detected width, for the TTC. Last TTC_FRAMES only
            vehicle.times.append(now)
            vehicle.widths.append(box[2] - box[0])
            if len(vehicle.widths) > TTC_FRAMES:
                vehicle.times.pop(0)
                vehicle.widths.pop(0)

        # Not detected this frame: forget it after KEEP_FOR frames
        for vehicle in unmatched:
            vehicle.missed += 1
            if vehicle.missed > KEEP_FOR:
                self.vehicles.remove(vehicle)

        shown = []
        for vehicle in self.vehicles:
            if vehicle.seen >= SHOW_AFTER:
                shown.append(vehicle)
        return shown


def best_match(vehicles, box):
    """The vehicle overlapping box most, if by at least SAME_VEHICLE. Else None."""
    best = None
    best_overlap = SAME_VEHICLE
    for vehicle in vehicles:
        amount = overlap(vehicle.box, box)
        if amount >= best_overlap:
            best = vehicle
            best_overlap = amount
    return best


def overlap(a, b):
    """Overlap of two boxes (x1, y1, x2, y2): shared area / total area. 0 = apart, 1 = same."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return shared / (area_a + area_b - shared)


def smooth(old, new):
    """Box old, moved SMOOTHING of the way toward box new."""
    moved = []
    for old_edge, new_edge in zip(old, new):
        moved.append(old_edge + SMOOTHING * (new_edge - old_edge))
    return tuple(moved)


# ---------------------------------------------------------------- distance, warning, drawing

def time_to_collision(vehicle):
    """Seconds until we reach the vehicle at the current closing speed, or None.

    A box's width grows as the vehicle gets closer: growing 10 % per second means about 10 s
    to go. Growth rate = slope of a straight line through log(width) over time."""
    if len(vehicle.widths) < TTC_MIN_FRAMES:
        return None
    times = np.array(vehicle.times) - vehicle.times[0]
    growth = np.polyfit(times, np.log(vehicle.widths), 1)[0]    # per second
    if growth <= 0.01:
        return None    # not closing in
    return 1 / growth


def label_and_colour(vehicle):
    """Label such as 'car 12 m 2.4 s', and the box colour."""
    box = vehicle.box
    distance = FOCAL_PX * WIDTH_M[vehicle.name] / max(box[2] - box[0], 1)
    text = f'{vehicle.name} {distance:.0f} m'

    if distance > FAR_M:
        colour = GREEN
    elif distance > NEAR_M:
        colour = YELLOW
    else:
        colour = RED

    # Collision warning, for vehicles ahead: box centre in the middle third of the frame
    ttc = time_to_collision(vehicle)
    if ttc is not None and ttc < TTC_SHOW:
        text = text + f' {ttc:.1f} s'
        centre = (box[0] + box[2]) / 2
        ahead = kv260cam.WIDTH / 3 < centre < kv260cam.WIDTH * 2 / 3
        if ahead and ttc < DANGER_TTC:
            colour = RED
        elif ahead and ttc < WARN_TTC and colour == GREEN:
            colour = YELLOW
    return text, colour


def draw(frame, box, text, colour):
    """Box, with its label on a strip of the same colour above it."""
    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)

    (text_width, text_height), baseline = cv2.getTextSize(text, FONT, 0.55, 1)
    strip_height = text_height + baseline + 4
    top = max(y1 - strip_height, 0)    # above the box, or at the top of the frame
    cv2.rectangle(frame, (x1, top), (x1 + text_width + 6, top + strip_height), colour, -1)    # -1: filled
    cv2.putText(frame, text, (x1 + 3, top + text_height + 2), FONT, 0.55, BLACK, 1, cv2.LINE_AA)


# ---------------------------------------------------------------- main loop

def main():
    if os.geteuid() != 0:
        sys.exit('Run with sudo: the DPU and camera need root.')
    kv260cam.load_fpga()    # the bitstream holds the DPU too
    detector = Detector()
    tracker = Tracker()

    # A second thread runs the DPU on one frame while this one prepares the next frame and
    # draws the last: about 27 fps instead of 22. The picture shows one frame late
    with kv260cam.Camera() as camera, kv260cam.Hdmi() as hdmi, ThreadPoolExecutor(1) as dpu_thread:
        print('Vehicle detection on HDMI, Ctrl+C stops.')
        frames = camera.frames()
        frame = next(frames)
        job = dpu_thread.submit(detector.run, detector.prepare(frame))
        count = 0
        start = time.monotonic()

        for next_frame in frames:
            model_input = detector.prepare(next_frame)
            found = job.result()                                  # vehicles in frame: waits for the DPU
            job = dpu_thread.submit(detector.run, model_input)    # DPU starts on next_frame

            for vehicle in tracker.update(found):
                text, colour = label_and_colour(vehicle)
                draw(frame, vehicle.box, text, colour)
            hdmi.show(frame)
            frame = next_frame

            count += 1
            if count % 30 == 0:
                print(f'{count / (time.monotonic() - start):.1f} fps')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
