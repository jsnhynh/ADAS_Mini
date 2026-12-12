# Hardware downscaling, and what to do about the box overlay

## Data path with the downscaler

```mermaid
flowchart LR
    CAM[Pcam 5C] --> CSI[CSI-2 RX] --> DM[Demosaic] --> GM[Gamma LUT] --> SUB[Subset conv.] --> BC{Broadcaster}
    BC --> V0[VDMA camera] -->|HP2, 1280x720| DDR[(DDR)]
    BC --> SC[VPSS scaler] --> V1[VDMA scaled] -->|HP3, 512x288| DDR
    GPIO[AXI GPIO ch.2 bit 2] -.reset.-> SC
    DDR -->|full: camera_capture output 0| DRAW[CPU: colour fix, draw boxes] --> DP[DisplayPort]
    DDR -->|small: camera_capture output 1| PREP[CPU: tone curve, int8 LUT] --> DPU[DPU B4096]
```

| Block | Address | Interrupt (SPI) |
|---|---|---|
| vdma_scaled | 0x8106_0000 | 93 |
| vpss_scaler | 0x8108_0000 | none |

Things to know:

- The broadcaster stalls if either output stalls, and the kernel starts the pipeline only when
  both video devices are streaming. Software must always open both.
- The two streams are paired by read order, not by timestamp, so they can be one frame apart.
- The scaler uses a 6-tap polyphase filter. The old `cv2.resize` was bilinear, so the model sees
  slightly different pixels. Detection quality needs checking on the board.
- The small stream gets the tone curve but not the saturation boost (`SMALL_SATURATE` in
  `kv260cam.py`). With the full colour fix on it, the CPU saving cancels out. Two single-thread
  runs on a development PC (not the board): resize removed 0.55 to 1.07 ms, full colour fix on
  512x288 would add 0.70 to 1.15 ms, tone curve alone adds 0.18 ms. Colour fix on the full frame
  (unchanged) is 4 to 6 ms, far more than the resize. Measure on the board.

## The other bottleneck: drawing the overlay

Idea A below is now implemented (`vehicle_detection/overlay_planes.py`), untested on hardware.
It keeps the camera picture off the CPU by dropping the software colour fix from that path.
See `overlay_planes_test_plan.md`.

Boxes and labels are drawn into the full frame, so every 1280x720 frame (2.7 MB, about 83 MB/s
at 30 fps) is colour-fixed by the CPU, drawn on, written down a pipe to `gst-launch-1.0` and
copied to the display. `cv2.rectangle` and `cv2.putText` are probably a small part of that; the
cost is that the CPU carries the picture at all. This is from reading the code. Profile it on the
board first: time `colour_fix`, `draw` and `Hdmi._send` separately.

### Idea A (recommended first): use the DisplayPort's two hardware layers

The ZynqMP DisplayPort controller can blend a video layer and a graphics layer itself.

1. Video layer: show camera buffers straight from the VDMA (DMABUF, no copy into Python).
2. Graphics layer: a 1280x720 ARGB buffer, transparent except for boxes and labels. The CPU
   only clears the old boxes and draws the new ones.

No new FPGA logic, and labels with text stay easy. To check on the board: which planes and
formats `modetest -M xlnx -p` reports, and whether per-pixel alpha works.

### Idea B: draw boxes in the FPGA

A small RTL or HLS block on the broadcaster's full-size output, before `vdma_camera`:

- AXI4-Lite registers: up to 16 boxes (x1, y1, x2, y2, colour, enable), double-buffered and
  swapped at start of frame so a box never tears.
- It counts x and y from TUSER (start of frame) and TLAST (end of line), and replaces a pixel
  when it lies on the border of an enabled box.
- Cost is a few comparators per box, no frame buffer, and well under a line of added latency.
- Text is the hard part (a glyph ROM and a character buffer). Start with coloured boxes only,
  or leave labels to the graphics layer of idea A.
- Boxes are drawn on newer frames than the one they were detected in, so fast objects lead
  their boxes by a frame or two.

### What both ideas depend on

Neither removes the CPU from the picture path while `colour_fix` runs in software. The tone curve
and saturation have to move into the FPGA (a per-channel LUT plus a 3x3 colour matrix) or into
the camera sensor's own settings.

### Suggested order

1. Profile.
2. Move colour correction into hardware.
3. Idea A.
4. Idea B if the project wants custom logic, or if boxes should not depend on software timing.
