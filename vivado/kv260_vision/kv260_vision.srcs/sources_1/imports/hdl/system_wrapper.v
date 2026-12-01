//Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.
//Copyright 2022-2023 Advanced Micro Devices, Inc. All Rights Reserved.
//--------------------------------------------------------------------------------
//Tool Version: Vivado v.2023.1 (win64) Build 3865809 Sun May  7 15:05:29 MDT 2023
//Date        : Mon Nov 30 14:23:28 2026
//Host        : Station running 64-bit major release  (build 9200)
//Command     : generate_target system_wrapper.bd
//Design      : system_wrapper
//Purpose     : IP block netlist
//--------------------------------------------------------------------------------
`timescale 1 ps / 1 ps

module system_wrapper
   (mipi_phy_if_0_clk_n,
    mipi_phy_if_0_clk_p,
    mipi_phy_if_0_data_n,
    mipi_phy_if_0_data_p,
    pcam_enable_tri_o,
    pcam_iic_scl_io,
    pcam_iic_sda_io);
  input mipi_phy_if_0_clk_n;
  input mipi_phy_if_0_clk_p;
  input [1:0]mipi_phy_if_0_data_n;
  input [1:0]mipi_phy_if_0_data_p;
  output [0:0]pcam_enable_tri_o;
  inout pcam_iic_scl_io;
  inout pcam_iic_sda_io;

  wire mipi_phy_if_0_clk_n;
  wire mipi_phy_if_0_clk_p;
  wire [1:0]mipi_phy_if_0_data_n;
  wire [1:0]mipi_phy_if_0_data_p;
  wire [0:0]pcam_enable_tri_o;
  wire pcam_iic_scl_i;
  wire pcam_iic_scl_io;
  wire pcam_iic_scl_o;
  wire pcam_iic_scl_t;
  wire pcam_iic_sda_i;
  wire pcam_iic_sda_io;
  wire pcam_iic_sda_o;
  wire pcam_iic_sda_t;

  IOBUF pcam_iic_scl_iobuf
       (.I(pcam_iic_scl_o),
        .IO(pcam_iic_scl_io),
        .O(pcam_iic_scl_i),
        .T(pcam_iic_scl_t));
  IOBUF pcam_iic_sda_iobuf
       (.I(pcam_iic_sda_o),
        .IO(pcam_iic_sda_io),
        .O(pcam_iic_sda_i),
        .T(pcam_iic_sda_t));
  system system_i
       (.mipi_phy_if_0_clk_n(mipi_phy_if_0_clk_n),
        .mipi_phy_if_0_clk_p(mipi_phy_if_0_clk_p),
        .mipi_phy_if_0_data_n(mipi_phy_if_0_data_n),
        .mipi_phy_if_0_data_p(mipi_phy_if_0_data_p),
        .pcam_enable_tri_o(pcam_enable_tri_o),
        .pcam_iic_scl_i(pcam_iic_scl_i),
        .pcam_iic_scl_o(pcam_iic_scl_o),
        .pcam_iic_scl_t(pcam_iic_scl_t),
        .pcam_iic_sda_i(pcam_iic_sda_i),
        .pcam_iic_sda_o(pcam_iic_sda_o),
        .pcam_iic_sda_t(pcam_iic_sda_t));
endmodule
