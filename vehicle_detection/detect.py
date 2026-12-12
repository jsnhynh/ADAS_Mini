#!/usr/bin/env python3
"""KV260 vehicle detection: camera -> DPU -> boxes with distance -> HDMI

    sudo python3 detect.py                  (Ctrl+C stops)
    sudo python3 detect.py --cpu-overlay    (boxes drawn into the frame by the CPU, as before)
    sudo python3 detect.py --classes person,bicycle,car    (any of the 80 COCO classes)
    python3 detect.py --list-classes        (their names)
    sudo python3 detect.py --model 1        (the 1-class model in models/; --model 5 likewise)
    sudo python3 detect.py --model models/my.xmodel --names car,bus    (any other model file)

A custom model must have the same kind of output as the default one (3 grids, 3 boxes per cell).
If it was trained with other anchors, put them in a text file next to it (my.anchors, see
load_anchors), or its boxes come out the wrong size. Its number of classes is read from the model. Their names come from --names, or
from a text file next to the model (my.names, one name per line, in training order). Without
either they are called object (one class) or class0, class1, ...
    sudo kv260-detect                       (the same, on the detection SD image)

By default the camera goes to the DisplayPort's video plane untouched, and boxes go on its
graphics plane (overlay_planes.py). Contrast comes from the FPGA (kv260cam.HARDWARE_TONE);
that picture gets no saturation boost.

Each vehicle gets a box and a label such as "car 12 m 2.4 s": distance, then time to collision
when it is closing in. Box colour: green far, yellow nearer, red close or about to be reached.

Model: OFA-YOLO (YOLOv5 style, 50 % pruned, trained on COCO) from the AMD Vitis AI 3.5 Model Zoo
(pt_OFA-yolo_0.5_3.5.zip). Exported for a 512 x 288 input and compiled for our DPU
(vivado/dpu_arch.json) into model.xmodel. License: MODEL-LICENSE.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import kv260cam

MODEL = Path(__file__).resolve().parent / 'model.xmodel'
INPUT_WIDTH, INPUT_HEIGHT = kv260cam.SMALL_WIDTH, kv260cam.SMALL_HEIGHT    # model input, scaled in the FPGA

# The model's 80 COCO classes, in its output order
COCO = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
        'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
        'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
        'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
        'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
        'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
        'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
        'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
        'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
        'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
        'toothbrush']

# Class number in the model's output -> name: the classes kept. Set from the model and
# --classes. The values below suit the default COCO model
VEHICLES = {1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}
CLASSES = dict(VEHICLES)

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
WIDTH_M = {'bicycle': 0.6, 'car': 1.8, 'motorcycle': 0.8, 'bus': 2.55, 'truck': 2.5,
           'person': 0.5}    # classes not listed get no distance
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

    def __init__(self, model=MODEL):
        import vart    # Vitis AI runtime: only on the board
        import xir

        # Load the model and take its DPU part. Keep self.graph: the runner uses it
        self.graph = xir.Graph.deserialize(str(model))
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

        # Each cell has 3 guesses of 5 numbers plus one score per class
        self.class_count = self.outputs[0].shape[-1] // 3 - 5

    def prepare(self, small):
        """Hardware-scaled frame (288 x 512 x 3) -> model input, int8."""
        return cv2.LUT(small, self.to_int8)[np.newaxis]    # a batch of 1: 1 x 288 x 512 x 3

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

    grid: rows x cols x (3 * (5 + classes)) int8. Per cell, 3 guesses of 5 + classes numbers:
    box x, y, w, h, objectness ("something is here"), then one score per class (80 for COCO).
    Returns boxes (x1, y1, x2, y2 in model input pixels), scores, classes (index into CLASSES)."""
    rows, cols = grid.shape[0], grid.shape[1]
    cell = INPUT_WIDTH // cols    # 8, 16 or 32 pixels
    grid = grid.reshape(rows, cols, 3, grid.shape[2] // 3)

    # Only guesses with objectness >= MIN_SCORE can pass (score = objectness x class score)
    objectness = sigmoid(grid[:, :, :, 4].astype(np.float32) * scale)
    row, col, guess = np.nonzero(objectness >= MIN_SCORE)
    values = sigmoid(grid[row, col, guess].astype(np.float32) * scale)    # their numbers, 0..1

    # Score = objectness x best score among the kept classes
    class_scores = values[:, 5:]
    vehicle_scores = class_scores[:, list(CLASSES)]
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

    names = list(CLASSES.values())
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
    """Label such as 'car 12 m 2.4 s', and the box colour. Classes without a known width
    (WIDTH_M) get no distance: just the name, and a green box unless the TTC says otherwise."""
    box = vehicle.box
    if vehicle.name not in WIDTH_M:
        distance = None
        text = vehicle.name
    else:
        distance = FOCAL_PX * WIDTH_M[vehicle.name] / max(box[2] - box[0], 1)
        text = f'{vehicle.name} {distance:.0f} m'

    if distance is None or distance > FAR_M:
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


# ---------------------------------------------------------------- main loops

class FrameRate:
    """Prints the frame rate, and the time spent drawing and showing, every 30 frames."""

    def __init__(self):
        self.count = 0
        self.display_seconds = 0.0
        self.start = time.monotonic()

    def frame(self, display_seconds):
        self.count += 1
        self.display_seconds += display_seconds
        if self.count % 30 == 0:
            fps = self.count / (time.monotonic() - self.start)
            print(f'{fps:.1f} fps, draw + show {1000 * self.display_seconds / 30:.1f} ms')
            self.display_seconds = 0.0


def run_planes(detector, tracker, dpu_thread):
    """Camera on the video plane, boxes on the graphics plane. The CPU never sees the picture."""
    from overlay_planes import OverlayPlanes
    from v4l2_capture import DmabufCamera

    # Order matters: the display lets go of the camera buffers before the camera frees them
    with DmabufCamera() as camera, OverlayPlanes(kv260cam.WIDTH, kv260cam.HEIGHT) as planes:
        print('Vehicle detection on HDMI (hardware overlay), Ctrl+C stops.')
        pairs = camera.pairs()
        frame, small = next(pairs)
        job = dpu_thread.submit(detector.run, detector.prepare(small))
        rate = FrameRate()

        for next_frame, next_small in pairs:
            model_input = detector.prepare(next_small)
            found = job.result()                                  # vehicles in frame: waits for the DPU
            job = dpu_thread.submit(detector.run, model_input)    # DPU starts on next_frame

            boxes = []
            for vehicle in tracker.update(found):
                text, colour = label_and_colour(vehicle)
                boxes.append((vehicle.box, colour, text))
            started = time.monotonic()
            planes.draw_boxes(boxes)
            planes.show(frame)    # includes waiting for the previous flip
            rate.frame(time.monotonic() - started)
            frame = next_frame


def run_cpu_overlay(detector, tracker, dpu_thread):
    """Boxes drawn into the colour-fixed frame, which is piped to the player."""
    with kv260cam.Camera() as camera, kv260cam.Hdmi() as hdmi:
        print('Vehicle detection on HDMI (CPU overlay), Ctrl+C stops.')
        pairs = camera.pairs()    # (full frame to draw on, small copy for the model)
        frame, small = next(pairs)
        job = dpu_thread.submit(detector.run, detector.prepare(small))
        rate = FrameRate()

        for next_frame, next_small in pairs:
            model_input = detector.prepare(next_small)
            found = job.result()                                  # vehicles in frame: waits for the DPU
            job = dpu_thread.submit(detector.run, model_input)    # DPU starts on next_frame

            vehicles = tracker.update(found)
            started = time.monotonic()
            for vehicle in vehicles:
                text, colour = label_and_colour(vehicle)
                draw(frame, vehicle.box, text, colour)
            hdmi.show(frame)    # returns at once: the pipe write is on another thread
            rate.frame(time.monotonic() - started)
            frame = next_frame


def model_names(count, given, model):
    """Names of a model's `count` classes, in output order: --names, else the .names file next
    to the model, else COCO for 80 classes, else placeholders. ValueError on a wrong number."""
    names_file = Path(model).with_suffix('.names')
    if given:
        names, source = given.split(','), '--names'
    elif names_file.exists():
        names, source = names_file.read_text().splitlines(), names_file.name
    elif count == len(COCO):
        return list(COCO)
    elif count == 1:
        return ['object']
    else:
        return [f'class{i}' for i in range(count)]
    names = [clean_name(n) for n in names if n.strip()]
    if len(names) != count:
        raise ValueError(f'{source} has {len(names)} names, the model has {count} classes')
    return names


def find_model(spec):
    """--model value -> file: None is the default model, a number N is the one *_Ncls*.xmodel in
    models/, anything else is a path. ValueError if there is no such file."""
    if spec is None:
        path = MODEL
    elif spec.isdigit():
        folder = MODEL.parent / 'models'
        found = sorted(folder.glob(f'*_{int(spec)}cls*.xmodel'))
        if len(found) != 1:
            names = ', '.join(p.name for p in found) or 'none'
            raise ValueError(f'--model {spec} needs exactly one *_{int(spec)}cls*.xmodel in '
                             f'{folder}, found: {names}')
        path = found[0]
    else:
        path = Path(spec)
    if not path.is_file():
        raise ValueError(f'No model file {path}')
    return path


def load_anchors(model):
    """The anchors a model was trained with, into ANCHORS. From the .anchors file next to it: 18
    numbers, width,height of 3 anchors for cell size 8, then 16, then 32, in model input
    (512 x 288) pixels. Commas, spaces, brackets and # comments are ignored. Without the file
    ANCHORS stays as it is (the default model's). Returns where they came from."""
    path = Path(model).with_suffix('.anchors')
    if not path.exists():
        return 'default anchors'
    lines = [line.split('#')[0] for line in path.read_text().splitlines()]
    text = ' '.join(lines)
    for character in '[](),':
        text = text.replace(character, ' ')
    numbers = [float(n) for n in text.split()]
    if len(numbers) != 18 or min(numbers) <= 0:
        raise ValueError(f'{path.name}: needs 18 positive numbers, has {len(numbers)}')
    pairs = list(zip(numbers[0::2], numbers[1::2]))
    ANCHORS.update({8: pairs[0:3], 16: pairs[3:6], 32: pairs[6:9]})
    return path.name


def clean_name(name):
    return name.strip().replace('_', ' ').lower()


def set_classes(spec=None, names=COCO):
    """Which of the model's classes to keep, into CLASSES. names: all its class names, in output
    order. spec: 'person,bicycle', 'vehicles' or 'all'; None means vehicles for a COCO model and
    every class for any other. ValueError for unknown names."""
    vehicles = [n for n in VEHICLES.values() if n in names]
    if spec is None:
        spec = 'vehicles' if list(names) == COCO else 'all'
    chosen = {}
    for name in [clean_name(n) for n in spec.split(',') if n.strip()]:
        if name == 'all':
            chosen.update(enumerate(names))
        elif name == 'vehicles' and vehicles:
            chosen.update((names.index(n), n) for n in vehicles)
        elif name in names:
            chosen[names.index(name)] = name
        else:
            raise ValueError(f'unknown class {name!r}; this model has: {", ".join(names)}')
    if not chosen:
        raise ValueError('no classes given')
    CLASSES.clear()
    CLASSES.update(sorted(chosen.items()))


def main():
    parser = argparse.ArgumentParser(description='KV260 vehicle detection')
    parser.add_argument('--cpu-overlay', action='store_true',
                        help='draw boxes into the camera frame on the CPU (the old display path)')
    parser.add_argument('--model',
                        help='1 or 5: that many classes, from models/. Or an .xmodel path. '
                             'Default: model.xmodel (80 COCO classes)')
    parser.add_argument('--names',
                        help="the model's class names, comma-separated, in training order")
    parser.add_argument('--classes',
                        help='which classes to show, e.g. person,bicycle,car (use _ or quotes '
                             'for spaces: stop_sign). Also: all, vehicles. Default: vehicles '
                             'for a COCO model, all for any other')
    parser.add_argument('--list-classes', action='store_true',
                        help='print the COCO class names')
    arguments = parser.parse_args()
    if arguments.list_classes:
        print(', '.join(COCO))
        return
    try:
        model = find_model(arguments.model)
    except ValueError as error:
        sys.exit(str(error))
    if os.geteuid() != 0:
        sys.exit('Run with sudo: the DPU and camera need root.')
    kv260cam.load_fpga()    # the bitstream holds the DPU too
    detector = Detector(model)
    try:
        names = model_names(detector.class_count, arguments.names, model)
        set_classes(arguments.classes, names)
        anchors = load_anchors(model)
    except ValueError as error:
        sys.exit(str(error))
    print(f'{model.name}: showing {", ".join(CLASSES.values())} ({anchors})')
    tracker = Tracker()

    # A second thread runs the DPU on one frame while this one prepares the next frame and
    # shows the last. The picture shows one frame late, so boxes match the frame they are on
    run = run_cpu_overlay if arguments.cpu_overlay else run_planes
    with ThreadPoolExecutor(1) as dpu_thread:
        run(detector, tracker, dpu_thread)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
