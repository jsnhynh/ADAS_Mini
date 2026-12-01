# Pcam enable
set_property PACKAGE_PIN F11 [get_ports {pcam_enable_tri_o[0]}]
set_property IOSTANDARD LVCMOS33 [get_ports {pcam_enable_tri_o[0]}]

# Camera I2C clock
set_property PACKAGE_PIN G11 [get_ports pcam_iic_scl_io]
set_property IOSTANDARD LVCMOS33 [get_ports pcam_iic_scl_io]

# Camera I2C data
set_property PACKAGE_PIN F10 [get_ports pcam_iic_sda_io]
set_property IOSTANDARD LVCMOS33 [get_ports pcam_iic_sda_io]