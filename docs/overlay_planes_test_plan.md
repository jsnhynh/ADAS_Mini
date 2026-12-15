# Board test plan: hardware overlay

Nothing here has run on a KV260 yet.

## Before you start

The board needs the bitstream, overlay (`.dtbo`) and kernel **with the hardware downscaler**
(`/dev/video0` and `/dev/video1`). The files in `firmware/` are still the old ones. Check:

```sh
ls /dev/video0 /dev/video1
```

Copy `kv260cam.py` and the `vehicle_detection` folder to the board, keeping them side by side as
in the repository, then:

```sh
cd ~/ADAS_Mini/vehicle_detection
export PYTHONPATH=$HOME/ADAS_Mini     # use this kv260cam.py, not the installed one
```

`sudo` drops `PYTHONPATH`, so the commands below pass it through with `env`.

## 1. Planes, formats, alpha

```sh
modetest -M xlnx -p
```

The driver is `xlnx` on this kernel (not `zynqmp-dpsub`). Expect an overlay plane listing `BG24`,
and a primary plane listing `AR24` with `alpha` and `g_alpha_en` properties.

## 2. Camera format, DMABUF, buffer safety

```sh
sudo env PYTHONPATH=$PYTHONPATH python3 probe_planes.py
v4l2-ctl -d $(media-ctl -e "camera_capture output 0") --get-fmt-video    # full-size stream
```

All lines should say PASS. If one fails:

| Failure | Meaning and next step |
|---|---|
| no BG24 on the video plane | Try RG24 (red and blue swap), or swap the channel order in the subset converter (bitstream change). |
| EXPBUF or import fails | Zero-copy is not available as written. Use `--cpu-overlay` and keep the error text. |
| a held buffer is overwritten | The VDMA reuses frame stores, so the picture may tear. Needs a driver or VDMA setting change, or a copy per frame. |

## 3. Visual check of alpha and clearing

```sh
sudo env PYTHONPATH=$PYTHONPATH python3 probe_planes.py --show
```

Camera visible inside and around the boxes, no trails behind the moving boxes, black label text,
colours as named. A black screen with boxes, or boxes only, means alpha or plane order is wrong.

## 4. Frame rate and CPU, before and after

Use the same recorded video on a monitor for both runs. Run one, wait about 30 s, then take the
`top` sample from a second terminal.

```sh
sudo env PYTHONPATH=$PYTHONPATH python3 detect.py --cpu-overlay
```

```sh
top -b -H -d 10 -n 2 | head -80
```

```sh
sudo env PYTHONPATH=$PYTHONPATH python3 detect.py
```

```sh
top -b -H -d 10 -n 2 | head -80
```

Record for each: the printed fps, total CPU from the second `top` sample, and for the old path
also the `gst-launch-1.0` process. The printed "draw + show" time is not comparable between the
two: the old path hands the pipe write to another thread, the new one includes waiting for the
screen's refresh.

## 5. Things to watch

- Tearing in the picture or the boxes.
- Boxes lagging or leading the vehicles.
- Detection quality compared with before (the detector's input has no saturation boost).
- Stop with Ctrl+C and start again several times; then `dmesg | tail -50` for DMA or DRM errors.
- The console comes back after exit.
