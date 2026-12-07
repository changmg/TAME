# Run from: hardware/rtl/w8a8s_accum20b_ax/
# Functional simulation of the 8x8 array with Icarus Verilog (iverilog, vvp).
# Copy-paste the desired command(s) to your terminal.

# Exact array (Table I "Exact"): PE.v default branch, module Mult_8_8_signed
# from Mult_8_8_signed_WT_CL.v. Any mismatch with exact products fails.
iverilog -o tb/Systolic_array_func_check.vvp ../multipliers/Mult_8_8_signed_WT_CL.v PE.v Systolic_array.v tb/Systolic_array_func_check_tb.v && vvp tb/Systolic_array_func_check.vvp

# AxM arrays (Table I rows), bit-exact LUT mode: +LUT=<file> makes the golden
# model AM(activation, weight) from the same product table that TAME uses
# (axms/mul8s_<AxM>_lut.txt; activation = multiplier port A), and any
# mismatch fails.
for m in 1KV9 1KVP 1KVQ 1L2H 1KX5; do
  iverilog -o tb/Systolic_array_func_check_${m}.vvp -DUSE_mul8s_$m ../multipliers/mul8s_$m.v PE.v Systolic_array.v tb/Systolic_array_func_check_tb.v && vvp tb/Systolic_array_func_check_${m}.vvp +LUT=../../../axms/mul8s_${m}_lut.txt | tail -1
done
