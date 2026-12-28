set here [file dirname [file normalize [info script]]]
set build_dir [file join $here build]
set src [file join $here src]
set name epv32_pynq
set clock_mhz 12.500
set design [lindex $argv 1]
if {[llength $argv] > 2} {
    set clock_mhz [lindex $argv 2]
}
set jobs 4
if {[llength $argv] > 3} {
    set jobs [lindex $argv 3]
}
set_param board.repoPaths [list [file normalize [lindex $argv 0]]]
create_project $name $build_dir -part xc7z020clg400-1 -force
set_property board_part tul.com.tw:pynq-z2:part0:1.0 [current_project]
add_files -norecurse [glob -directory $src *.v *.vh *.mem]
set_property include_dirs [list $src] [current_fileset]
create_bd_design $name

set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 processing_system7_0]
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 -config {make_external "FIXED_IO, DDR" apply_board_preset "1" Master "Disable" Slave "Disable"} $ps
set_property -dict [list CONFIG.PCW_USE_M_AXI_GP0 {1} CONFIG.PCW_EN_CLK0_PORT {1} CONFIG.PCW_EN_RST0_PORT {1} CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ $clock_mhz] $ps

set bridge [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 axi_interconnect_0]
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $bridge
set reset [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 processor_reset]
set gpio [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_gpio:2.0 epv_control]
set_property -dict [list CONFIG.C_GPIO_WIDTH {32} CONFIG.C_ALL_OUTPUTS {1} CONFIG.C_IS_DUAL {1} CONFIG.C_GPIO2_WIDTH {32} CONFIG.C_ALL_INPUTS_2 {1}] $gpio
set epv [create_bd_cell -type module -reference epv32_pynq_top epv32]
set_property -dict [list CONFIG.FIRMWARE_LO [file join $src firmware_lo.mem] CONFIG.FIRMWARE_HI [file join $src firmware_hi.mem]] $epv
if {$design in {kws cifar-live}} {
  set_property CONFIG.HOST_FEATURES 1 $epv
}
if {$design eq "fallback-software"} {
  set_property CONFIG.EPV_ENABLE 0 $epv
}

connect_bd_intf_net [get_bd_intf_pins $ps/M_AXI_GP0] [get_bd_intf_pins $bridge/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins $bridge/M00_AXI] [get_bd_intf_pins $gpio/S_AXI]
connect_bd_net [get_bd_pins $ps/FCLK_CLK0] [get_bd_pins $ps/M_AXI_GP0_ACLK] [get_bd_pins $bridge/ACLK] [get_bd_pins $bridge/S00_ACLK] [get_bd_pins $bridge/M00_ACLK] [get_bd_pins $reset/slowest_sync_clk] [get_bd_pins $gpio/s_axi_aclk] [get_bd_pins $epv/clk]
connect_bd_net [get_bd_pins $ps/FCLK_RESET0_N] [get_bd_pins $reset/ext_reset_in]
connect_bd_net [get_bd_pins $reset/interconnect_aresetn] [get_bd_pins $bridge/ARESETN]
connect_bd_net [get_bd_pins $reset/peripheral_aresetn] [get_bd_pins $bridge/S00_ARESETN] [get_bd_pins $bridge/M00_ARESETN] [get_bd_pins $gpio/s_axi_aresetn] [get_bd_pins $epv/axi_reset_n]
connect_bd_net [get_bd_pins $gpio/gpio_io_o] [get_bd_pins $epv/host_control]
connect_bd_net [get_bd_pins $epv/host_status] [get_bd_pins $gpio/gpio2_io_i]
connect_bd_net [get_bd_pins $epv/led0] [create_bd_port -dir O led0]
if {$design in {cifar-axi32 cifar-continuous cifar-adaptive shared shared-suffix}} {
  set_property CONFIG.HOST_FEATURES 2 $epv
  if {$design eq "cifar-continuous"} {
    set_property CONFIG.HOST_FEATURES 3 $epv
  }
  if {$design eq "cifar-adaptive"} {
    set_property CONFIG.HOST_FEATURES 4 $epv
  }
  if {$design eq "shared"} {
    set_property -dict [list CONFIG.HOST_FEATURES 5 CONFIG.HOST_ADDR_WIDTH 16] $epv
  }
  if {$design eq "shared-suffix"} {
    set_property -dict [list CONFIG.HOST_FEATURES 6 CONFIG.HOST_ADDR_WIDTH 16] $epv
  }
  set_property CONFIG.NUM_MI 2 $bridge
  set image_input [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_bram_ctrl:4.1 epv_input]
  set_property -dict [list CONFIG.PROTOCOL AXI4LITE CONFIG.SINGLE_PORT_BRAM 1 CONFIG.DATA_WIDTH 32] $image_input
  connect_bd_intf_net [get_bd_intf_pins $bridge/M01_AXI] [get_bd_intf_pins $image_input/S_AXI]
  connect_bd_net [get_bd_pins $ps/FCLK_CLK0] [get_bd_pins $bridge/M01_ACLK] [get_bd_pins $image_input/s_axi_aclk]
  connect_bd_net [get_bd_pins $reset/peripheral_aresetn] [get_bd_pins $bridge/M01_ARESETN] [get_bd_pins $image_input/s_axi_aresetn]
  foreach {bram_pin epv_pin} {
    bram_en_a     host_input_enable
    bram_addr_a   host_input_addr
    bram_we_a     host_input_we
    bram_wrdata_a host_input_data
    bram_rddata_a host_input_read
  } {
    connect_bd_net [get_bd_pins $image_input/$bram_pin] [get_bd_pins $epv/$epv_pin]
  }
  set input_range [expr {$design in {shared shared-suffix} ? "64K" : "4K"}]
  assign_bd_address -offset 0x40000000 -range $input_range \
    -target_address_space [get_bd_addr_spaces $ps/Data] [get_bd_addr_segs $image_input/S_AXI/Mem0]
}
assign_bd_address
validate_bd_design
save_bd_design

set bd [get_files ${name}.bd]
add_files -norecurse [make_wrapper -files $bd -top]
add_files -fileset constrs_1 [file join $here epv32_pynq.xdc]
set_property top ${name}_wrapper [current_fileset]
launch_runs impl_1 -to_step write_bitstream -jobs $jobs
wait_on_run impl_1

set impl_dir [file join $build_dir ${name}.runs impl_1]
file copy -force [file join $impl_dir ${name}_wrapper.bit] [file join $here ${name}.bit]
file copy -force [file join $build_dir ${name}.gen sources_1 bd $name hw_handoff ${name}.hwh] [file join $here ${name}.hwh]
foreach report {timing_summary_routed.rpt utilization_placed.rpt} {
  file copy -force [file join $impl_dir ${name}_wrapper_$report] [file join $here $report]
}
