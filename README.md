# ADAS_Mini

## KV260 + Pcam 5C camera pipeline + DPU B4096 (Vitis AI 3.5). Vivado and PetaLinux 2023.1.

**Downloads:**

Vivado 2023.1

PetaLinux Tools 2023.1 (Ubuntu 22.04) for the SD image and the overlay

Kria KV260 Starter Kit BSP 2023.1 (.bsp file, on AMD's PetaLinux 2023.1 downloads page) for the SD image

device-tree-compiler (sudo apt install device-tree-compiler) for the overlay

balenaEtcher to flash the SD card

**kv260cam.py:** camera and HDMI tool, runs on the KV260.

**firmware:** bitstream and overlay, copied to the board.

**overlay:** overlay source, tells Linux what is in the FPGA (addresses, drivers, camera) and which bitstream to load.

**vivado:** Vivado project, DPU IP, .xsa, dpu_arch.json.

**petalinux:** PetaLinux changes for the SD image.

## Using

**Flash petalinux-sdimage.wic to the SD card with balenaEtcher. Plug Camera and HDMI. Log in as petalinux.**

sudo kv260-cam (live HDMI, Ctrl+C stops; the first run loads bitstream)


## Rebuilding

Vivado builds the hardware. PetaLinux builds Linux and the SD image. The overlay tells Linux how to use the FPGA hardware and camera.

### FPGA

Only rebuild the FPGA if the hardware changes. Use Vivado 2023.1.

1. Open **vivado/kv260_vision/kv260_vision.xpr** and generate bitstream.
2. Copy **kv260_vision.runs/impl_1/system_wrapper.bin** to **firmware/system_wrapper.bin**.
3. Export hardware with the bitstream to **vivado/system_wrapper.xsa**.
4. Copy the generated DPU **arch.json** to **vivado/dpu_arch.json**.

### PetaLinux

Use Ubuntu 22.04 or WSL2, PetaLinux 2023.1, and the KV260 Starter Kit BSP 2023.1.

```sh
export REPO="/path/to/ADAS_Mini"
export PETALINUX_INSTALL="/path/to/petalinux/2023.1"
export BSP_FILE="/path/to/xilinx-kv260-starterkit-2023.1.bsp"
source "$PETALINUX_INSTALL/settings.sh"
```

First time, create new project and copy in the repository settings:

```sh
mkdir -p ~/work/kv260-handover
cd ~/work/kv260-handover
petalinux-create -t project -s "$BSP_FILE"
cd xilinx-kv260-starterkit-2023.1
cp -a "$REPO/petalinux/project-spec/." project-spec/
```

Import the XSA and build the base device tree:

```sh
petalinux-config --get-hw-description="$REPO/vivado" --silentconfig
petalinux-build -c device-tree
```

If the hardware changes, update **overlay/pl.dtsi** from the generated device tree and redo the edits listed at the top of the file. Check **overlay/camera-pipeline.dtsi** too.

Compile and check the overlay:

```sh
dtc -@ -I dts -O dtb -i "$REPO/overlay" \
    -o "$REPO/firmware/kv260-vision.dtbo" "$REPO/overlay/pl.dtsi"
fdtoverlay -i images/linux/system.dtb -o /tmp/kv260-merged.dtb \
    "$REPO/firmware/kv260-vision.dtbo"
```

Copy the firmware and script into the recipe, then build the SD image:

```sh
mkdir -p project-spec/meta-user/recipes-apps/kv260-vision/files
cp "$REPO/firmware/system_wrapper.bin" \
   "$REPO/firmware/kv260-vision.dtbo" \
   "$REPO/kv260cam.py" \
   project-spec/meta-user/recipes-apps/kv260-vision/files/
petalinux-build
petalinux-package --wic --images-dir images/linux --disk-name mmcblk1 \
    --bootfiles "ramdisk.cpio.gz.u-boot,boot.scr,Image,system.dtb,system-zynqmp-sck-kv-g-revB.dtb"
```

Output is **images/linux/petalinux-sdimage.wic**. Flash it.

### Test on the KV260

Boot and log in. Start the camera and stop it with Ctrl+C:

```sh
sudo kv260-cam
```

