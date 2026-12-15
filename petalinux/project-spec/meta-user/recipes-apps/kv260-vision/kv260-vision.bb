SUMMARY = "KV260 vision: FPGA firmware (camera pipeline + DPU B4096), overlay, kv260-cam tool"
DESCRIPTION = "Installs kv260-cam / the kv260cam Python module and the FPGA firmware in \
/lib/firmware/xilinx/kv260-vision. kv260-cam programs the FPGA on first use after boot. dfx-mgr is masked \
because it would load the stock starter-kit app at boot (and loading/unloading apps through it \
crashes this kernel)."
LICENSE = "CLOSED"
SRC_URI = "file://kv260cam.py file://system_wrapper.bin file://kv260-vision.dtbo"
S = "${WORKDIR}"
inherit python3-dir
# ctypes, fcntl, mmap, libdrm: vehicle_detection's hardware overlay (overlay_planes.py)
RDEPENDS:${PN} = "python3-core python3-numpy python3-ctypes python3-fcntl python3-mmap libdrm v4l-utils media-ctl i2c-tools"
do_configure[noexec] = "1"
do_compile[noexec] = "1"
do_install() {
    install -d ${D}${bindir} ${D}${PYTHON_SITEPACKAGES_DIR} ${D}${nonarch_base_libdir}/firmware/xilinx/kv260-vision
    install -m 0755 ${WORKDIR}/kv260cam.py ${D}${bindir}/kv260-cam
    install -m 0644 ${WORKDIR}/kv260cam.py ${D}${PYTHON_SITEPACKAGES_DIR}/kv260cam.py
    install -m 0644 ${WORKDIR}/system_wrapper.bin ${WORKDIR}/kv260-vision.dtbo \
        ${D}${nonarch_base_libdir}/firmware/xilinx/kv260-vision/
    install -d ${D}${sysconfdir}/systemd/system
    ln -sf /dev/null ${D}${sysconfdir}/systemd/system/dfx-mgr.service
}
FILES:${PN} = "${bindir}/kv260-cam ${PYTHON_SITEPACKAGES_DIR}/kv260cam.py \
    ${nonarch_base_libdir}/firmware/xilinx/kv260-vision ${sysconfdir}/systemd/system/dfx-mgr.service"
