`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Module Name: PE (Signed, AxM-selectable)
// Description: Signed processing element for weight-stationary systolic array.
//              Performs signed 8b x 8b multiply-accumulate with 20b accumulation.
//              The multiplier is selected at compile time via `define: one of
//              the five approximate multipliers (AxMs) of the paper's Table I,
//              EvoApprox8b circuits in ../multipliers/mul8s_<AxM>.v:
//                -DUSE_mul8s_1KV9
//                -DUSE_mul8s_1KVP
//                -DUSE_mul8s_1KVQ
//                -DUSE_mul8s_1KX5
//                -DUSE_mul8s_1L2H
//              No define = exact multiplier (default, Table I "Exact"): module
//              Mult_8_8_signed in ../multipliers/Mult_8_8_signed_WT_CL.v
//              (GenMul; Wallace tree, carry-lookahead adder).
//              Operand order: the activation (left_i) drives multiplier port A
//              and the weight port B, so the PE computes AM(activation, weight),
//              the product that TAME's LUTs (tame/axms/*_lut.txt, row = port A)
//              and the paper's accuracy results use. Most AxMs are not
//              commutative (1KVP, 1KVQ, 1KX5), so this order matters.
//////////////////////////////////////////////////////////////////////////////////

module PE #(parameter MULT_WIDTH = 8,
            ACCUM_WIDTH = 20) (
    clk,
    reset_n,
    enable,
    down_o,
    right_o,
    left_i,
    weight,
    up_i
);

input clk,reset_n,enable;
output reg signed [ACCUM_WIDTH-1:0] down_o;
output reg signed [MULT_WIDTH-1:0] right_o;
input signed [MULT_WIDTH-1:0] weight;
input signed [MULT_WIDTH-1:0] left_i;
input signed [ACCUM_WIDTH-1:0] up_i;

wire signed [MULT_WIDTH*2-1:0] mult_res;

`ifdef USE_mul8s_1KV9
mul8s_1KV9 mult_inst(.A(left_i), .B(weight), .O(mult_res));
`elsif USE_mul8s_1KVP
mul8s_1KVP mult_inst(.A(left_i), .B(weight), .O(mult_res));
`elsif USE_mul8s_1KVQ
mul8s_1KVQ mult_inst(.A(left_i), .B(weight), .O(mult_res));
`elsif USE_mul8s_1KX5
mul8s_1KX5 mult_inst(.A(left_i), .B(weight), .O(mult_res));
`elsif USE_mul8s_1L2H
mul8s_1L2H mult_inst(.A(left_i), .B(weight), .O(mult_res));
`else
// Default: exact multiplier (Mult_8_8_signed_WT_CL.v)
Mult_8_8_signed mult_inst(.IN1(left_i), .IN2(weight), .Out(mult_res));
`endif

always@(posedge clk or negedge reset_n) begin

    if (!reset_n) begin
        down_o <= 0;
        right_o <= 0;
    end
    else if (enable) begin
        down_o <= $signed({{(ACCUM_WIDTH - MULT_WIDTH*2){mult_res[MULT_WIDTH*2-1]}}, mult_res}) + up_i;
        right_o <= left_i;
    end
    else begin
        right_o <= right_o;
        down_o <= down_o;
    end
end

endmodule
