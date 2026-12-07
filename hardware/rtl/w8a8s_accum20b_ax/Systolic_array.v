`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Module Name: Systolic_array (Signed, with partial-sum init)
// Description: 8x8 signed weight-stationary systolic array.
//              Computes one tile of a GEMM:
//                result_o[m] = psum_init_i[m] + sum_n(AM(act[n], w[n][m]))
//              (AM = the multiplier; activation on port A, see PE.v)
//              Signed 8b weights x signed 8b activations, 20b accumulation.
//              psum_init_i[m] is fed at the top of column m as the initial
//              partial sum. For tiled GEMM the external controller sets:
//                - First tile:  psum_init_i[m] = B_m (integer bias)
//                - Other tiles: psum_init_i[m] = accumulated result from prev tile
//////////////////////////////////////////////////////////////////////////////////

module Systolic_array(clk,reset_n,enable,weight_i,input_i,psum_init_i,result_o);

parameter ARRAY_SIZE = 8;
parameter MULT_WIDTH = 8;
parameter ACCUM_WIDTH = 20;

input clk,reset_n,enable;
input [MULT_WIDTH*ARRAY_SIZE*ARRAY_SIZE-1:0] weight_i;
input [MULT_WIDTH*ARRAY_SIZE-1:0] input_i;
input [ACCUM_WIDTH*ARRAY_SIZE-1:0] psum_init_i;
output [ACCUM_WIDTH*ARRAY_SIZE-1:0] result_o;

wire[ACCUM_WIDTH-1:0] up_w[0:ARRAY_SIZE-1][0:ARRAY_SIZE-1];
wire[ACCUM_WIDTH-1:0] down_w[0:ARRAY_SIZE-1][0:ARRAY_SIZE-1];
wire[MULT_WIDTH-1:0] left_w[0:ARRAY_SIZE-1][0:ARRAY_SIZE-1];
wire[MULT_WIDTH-1:0] right_w[0:ARRAY_SIZE-1][0:ARRAY_SIZE-1];

genvar i,j;
generate
for (i = 0; i < ARRAY_SIZE; i = i + 1) begin : gen_left
    assign left_w[i][0] = input_i[ i*MULT_WIDTH + MULT_WIDTH-1 : i*MULT_WIDTH];
end
endgenerate

generate
for (i = 0; i < ARRAY_SIZE; i = i + 1) begin : gen_up
    assign up_w[0][i] = psum_init_i[i * ACCUM_WIDTH +: ACCUM_WIDTH];
end
endgenerate

generate
for (i = 0; i < ARRAY_SIZE; i = i + 1) begin : gen_result
    assign result_o[i * ACCUM_WIDTH + ACCUM_WIDTH - 1 : i * ACCUM_WIDTH] = down_w[ARRAY_SIZE - 1][i];
end
endgenerate

generate
for (i = 0; i < ARRAY_SIZE; i = i + 1) begin : gen_row
    for (j = 0; j < ARRAY_SIZE; j = j + 1) begin : gen_col
        PE #(.MULT_WIDTH(MULT_WIDTH), .ACCUM_WIDTH(ACCUM_WIDTH)) pe_inst(
            .clk(clk),
            .reset_n(reset_n),
            .enable(enable),
            .down_o(down_w[i][j]),
            .right_o(right_w[i][j]),
            .left_i(left_w[i][j]),
            .weight(weight_i[(i * ARRAY_SIZE + j) * MULT_WIDTH + MULT_WIDTH - 1 : (i * ARRAY_SIZE + j) * MULT_WIDTH]),
            .up_i(up_w[i][j])
        );

        if (i > 0) begin : gen_up_conn
            assign up_w[i][j] = down_w[i - 1][j];
        end

        if (j > 0) begin : gen_left_conn
            assign left_w[i][j] = right_w[i][j - 1];
        end
    end
end
endgenerate

endmodule
