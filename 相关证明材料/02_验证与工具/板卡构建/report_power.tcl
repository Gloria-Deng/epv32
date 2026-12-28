set checkpoint [lindex $argv 0]
set output [lindex $argv 1]
open_checkpoint $checkpoint
report_power -file $output
close_design
