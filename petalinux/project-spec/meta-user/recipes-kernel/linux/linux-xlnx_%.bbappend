FILESEXTRAPATHS:prepend := "${THISDIR}/${PN}:"

SRC_URI:append = " file://bsp.cfg"
KERNEL_FEATURES:append = " bsp.cfg"

# Persistent camera driver requirements
SRC_URI:append = " file://camera-support.cfg"

# Vivado-flow DPUCZDX8G driver (Vitis AI runtime)
SRC_URI:append = " file://dpu.cfg"
