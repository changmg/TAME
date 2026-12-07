`timescale 1ns / 1ps
// Functional check of the 8x8 signed systolic array (Systolic_array.v).
// Golden model: exact products by default; with +LUT=<file>, the AxM products
// AM(activation, weight) from a TAME LUT (tame/axms/mul8s_<AxM>_lut.txt).
// Any mismatch fails. Build and run commands: run_sim.sh.

module Systolic_array_func_check_tb();

parameter ARRAY_SIZE = 8;
parameter MULT_WIDTH = 8;
parameter ACCUM_WIDTH = 20;
parameter PIPELINE_LATENCY = 2 * ARRAY_SIZE - 1;
parameter SETTLE_EXTRA = 0;

parameter period = 10.0;
parameter half_period = period / 2;
parameter STREAM_LENGTH = 200;

reg clk, reset_n, enable;
reg [MULT_WIDTH*ARRAY_SIZE*ARRAY_SIZE-1:0] weight_i;
reg [MULT_WIDTH*ARRAY_SIZE-1:0] input_i;
reg [ACCUM_WIDTH*ARRAY_SIZE-1:0] psum_init_i;
wire [ACCUM_WIDTH*ARRAY_SIZE-1:0] result_o;

// Golden results: exact products, or AxM products from a LUT (+LUT=<file>)
reg signed [ACCUM_WIDTH-1:0] expected [0:ARRAY_SIZE-1];

// Activation history for streaming golden model
reg [MULT_WIDTH*ARRAY_SIZE-1:0] act_history [0:STREAM_LENGTH-1];

integer error_count;
integer test_count;
integer pass_count;
integer i, j, k;

reg [255:0] test_name;

// Optional LUT golden model, enabled with the plusarg +LUT=<file>: the AxM's
// product table tame/axms/mul8s_<AxM>_lut.txt, the same table the TAME
// software uses. Each data line "a b product" gives AM(a, b) with a on
// multiplier port A. Every golden PE product is then AM(activation, weight),
// so the check also covers the operand order (activation on port A).
reg signed [2*MULT_WIDTH-1:0] am_lut [0:(1 << (2*MULT_WIDTH))-1];
reg use_lut;  // 1 after a +LUT file was loaded
reg [8*256-1:0] lut_path;

// DUT (may use exact or approximate multiplier depending on compile-time define)
Systolic_array #(
    .ARRAY_SIZE(ARRAY_SIZE),
    .MULT_WIDTH(MULT_WIDTH),
    .ACCUM_WIDTH(ACCUM_WIDTH)
) dut (
    .clk(clk),
    .reset_n(reset_n),
    .enable(enable),
    .weight_i(weight_i),
    .input_i(input_i),
    .psum_init_i(psum_init_i),
    .result_o(result_o)
);

// Clock generation
initial clk = 0;
always #half_period clk = ~clk;

// Load the +LUT table, if given; every one of the 2^16 operand pairs must
// appear (lines that are not three integers, i.e. the header, are skipped).
task load_lut;
    integer fd, count, a, b, product, index;
    reg [8*256-1:0] line;
    begin
        use_lut = 0;
        if ($value$plusargs("LUT=%s", lut_path)) begin
            fd = $fopen(lut_path, "r");
            if (fd == 0) begin
                $display("ERROR: cannot open LUT file %0s", lut_path);
                $finish;
            end
            for (index = 0; index < (1 << (2*MULT_WIDTH)); index = index + 1)
                am_lut[index] = 0;
            count = 0;
            while (!$feof(fd)) begin
                line = 0;
                if ($fgets(line, fd) > 0
                        && $sscanf(line, "%d %d %d", a, b, product) == 3) begin
                    am_lut[{a[MULT_WIDTH-1:0], b[MULT_WIDTH-1:0]}] = product;
                    count = count + 1;
                end
            end
            $fclose(fd);
            if (count != (1 << (2*MULT_WIDTH))) begin
                $display("ERROR: LUT %0s has %0d entries, expected %0d",
                         lut_path, count, 1 << (2*MULT_WIDTH));
                $finish;
            end
            use_lut = 1;
        end
    end
endtask

// Golden product of one PE: AM(activation, weight) from the LUT (activation
// on port A), or the exact product without +LUT.
function signed [ACCUM_WIDTH-1:0] golden_product;
    input signed [MULT_WIDTH-1:0] act;
    input signed [MULT_WIDTH-1:0] w;
    begin
        if (use_lut)
            golden_product = am_lut[{act, w}];
        else
            golden_product = act * w;
    end
endfunction

// Golden model: compute expected[j]
//   expected[j] = psum_init[j] + sum_k golden_product(act[k], w[k][j])
// Without +LUT this is the exact (ideal) result, regardless of which
// multiplier the DUT uses; with +LUT it is the AxM's result.
task compute_golden;
    integer gk, gj;
    reg signed [MULT_WIDTH-1:0] w_val;
    reg signed [MULT_WIDTH-1:0] a_val;
    reg signed [ACCUM_WIDTH-1:0] acc;
    begin
        for (gj = 0; gj < ARRAY_SIZE; gj = gj + 1) begin
            acc = $signed(psum_init_i[gj * ACCUM_WIDTH +: ACCUM_WIDTH]);
            for (gk = 0; gk < ARRAY_SIZE; gk = gk + 1) begin
                w_val = weight_i[(gk * ARRAY_SIZE + gj) * MULT_WIDTH +: MULT_WIDTH];
                a_val = input_i[gk * MULT_WIDTH +: MULT_WIDTH];
                acc = acc + golden_product(a_val, w_val);
            end
            expected[gj] = acc;
        end
    end
endtask

// Check results against the golden model: any mismatch is a FAIL.
task check_results;
    reg signed [ACCUM_WIDTH-1:0] actual;
    integer cj;
    integer test_pass;
    begin
        test_pass = 1;
        for (cj = 0; cj < ARRAY_SIZE; cj = cj + 1) begin
            actual = result_o[cj * ACCUM_WIDTH +: ACCUM_WIDTH];
            if (actual !== expected[cj]) begin
                $display("  FAIL col %0d: expected %0d (0x%05x), got %0d (0x%05x)",
                         cj, expected[cj], expected[cj], actual, actual);
                test_pass = 0;
            end
        end
        if (test_pass) begin
            $display("[PASS] %0s", test_name);
            pass_count = pass_count + 1;
        end else begin
            $display("[FAIL] %0s", test_name);
            error_count = error_count + 1;
        end
        test_count = test_count + 1;
    end
endtask

// Reset the array
task do_reset;
    begin
        reset_n = 0;
        enable = 1;
        repeat (3) @(posedge clk);
        reset_n = 1;
        repeat (3) @(posedge clk);
    end
endtask

// Apply inputs, wait for pipeline, check
task apply_and_check;
    begin
        do_reset;
        compute_golden;
        repeat (PIPELINE_LATENCY + SETTLE_EXTRA) @(posedge clk);
        check_results;
    end
endtask

// Helper: set all weights to the same 8-bit value
task set_all_weights;
    input [MULT_WIDTH-1:0] val;
    integer si, sj;
    begin
        for (si = 0; si < ARRAY_SIZE; si = si + 1)
            for (sj = 0; sj < ARRAY_SIZE; sj = sj + 1)
                weight_i[(si * ARRAY_SIZE + sj) * MULT_WIDTH +: MULT_WIDTH] = val;
    end
endtask

// Helper: set all activations to the same 8-bit value
task set_all_activations;
    input [MULT_WIDTH-1:0] val;
    integer si;
    begin
        for (si = 0; si < ARRAY_SIZE; si = si + 1)
            input_i[si * MULT_WIDTH +: MULT_WIDTH] = val;
    end
endtask

// Helper: set all psum_init to the same value
task set_all_psum_init;
    input signed [ACCUM_WIDTH-1:0] val;
    integer si;
    begin
        for (si = 0; si < ARRAY_SIZE; si = si + 1)
            psum_init_i[si * ACCUM_WIDTH +: ACCUM_WIDTH] = val;
    end
endtask

// Streaming test: activations change every cycle, cycle-accurate golden model
//
// Timing derivation:
//   PE[k][j] at posedge T sees left_i = A[T-j][k]
//   result_o[j] after posedge T = psum_init[j] + sum_{m=0}^{7} mult(A[T-7+m-j][m], w[m][j])
//   Valid when T >= 2*ARRAY_SIZE - 2 = 14.
//
// Checks that the DUT output matches the golden model exactly.
task streaming_test;
    integer t, m, col, act_idx;
    reg signed [MULT_WIDTH-1:0] w_val;
    reg signed [MULT_WIDTH-1:0] a_val;
    reg signed [ACCUM_WIDTH-1:0] acc;
    reg signed [ACCUM_WIDTH-1:0] actual;
    reg [MULT_WIDTH*ARRAY_SIZE-1:0] act_tmp;
    integer stream_errors;
    integer check_start;
    begin
        stream_errors = 0;
        check_start = 2 * ARRAY_SIZE - 2; // 14

        // Reset and set random constant weights, random psum_init
        do_reset;
        for (j = 0; j < ARRAY_SIZE * ARRAY_SIZE; j = j + 1)
            weight_i[j * MULT_WIDTH +: MULT_WIDTH] = $random;
        for (j = 0; j < ARRAY_SIZE; j = j + 1)
            psum_init_i[j * ACCUM_WIDTH +: ACCUM_WIDTH] = $random % (1 << (ACCUM_WIDTH - 1));

        for (t = 0; t < STREAM_LENGTH; t = t + 1) begin
            // Apply new activations at negedge (setup time before posedge)
            @(negedge clk);
            for (j = 0; j < ARRAY_SIZE; j = j + 1)
                input_i[j * MULT_WIDTH +: MULT_WIDTH] = $random;
            act_history[t] = input_i;

            // Posedge: DUT captures act_history[t]. Wait for outputs to settle.
            @(posedge clk);
            #1;

            // Check once pipeline is full
            if (t >= check_start) begin
                for (col = 0; col < ARRAY_SIZE; col = col + 1) begin
                    // Golden model (exact, or AxM products from the LUT)
                    acc = $signed(psum_init_i[col * ACCUM_WIDTH +: ACCUM_WIDTH]);
                    for (m = 0; m < ARRAY_SIZE; m = m + 1) begin
                        act_idx = t - (ARRAY_SIZE - 1) + m - col;
                        w_val = weight_i[(m * ARRAY_SIZE + col) * MULT_WIDTH +: MULT_WIDTH];
                        act_tmp = act_history[act_idx];
                        a_val = act_tmp[m * MULT_WIDTH +: MULT_WIDTH];
                        acc = acc + golden_product(a_val, w_val);
                    end
                    actual = result_o[col * ACCUM_WIDTH +: ACCUM_WIDTH];
                    if (actual !== acc) begin
                        $display("  STREAM FAIL cycle=%0d col=%0d: expected %0d (0x%05x), got %0d (0x%05x)",
                                 t, col, acc, acc, actual, actual);
                        stream_errors = stream_errors + 1;
                    end
                end
            end
        end

        if (stream_errors == 0) begin
            $display("[PASS] Streaming test (%0d cycles, %0d checked)",
                     STREAM_LENGTH, STREAM_LENGTH - check_start);
            pass_count = pass_count + 1;
        end else begin
            $display("[FAIL] Streaming test: %0d mismatches", stream_errors);
            error_count = error_count + 1;
        end
        test_count = test_count + 1;
    end
endtask

// Main test sequence
initial begin
    error_count = 0;
    test_count = 0;
    pass_count = 0;
    weight_i = 0;
    input_i = 0;
    psum_init_i = 0;
    reset_n = 1;
    enable = 0;
    repeat (3) @(posedge clk);
    load_lut;

    $display("========================================");
    $display("Signed Systolic Array + Psum Init Testbench");
    $display("ARRAY_SIZE=%0d, MULT_WIDTH=%0d, ACCUM_WIDTH=%0d",
             ARRAY_SIZE, MULT_WIDTH, ACCUM_WIDTH);
    if (use_lut)
        $display("Mode: LUT golden AM(activation, weight) from %0s (any mismatch is a failure)",
                 lut_path);
    else
        $display("Mode: EXACT (any mismatch is a failure)");
    $display("========================================");

    // -------------------------------------------------------
    // Test 1: All zeros (psum_init=0, weights=0, activations=0)
    // -------------------------------------------------------
    test_name = "All zeros";
    set_all_weights(8'd0);
    set_all_activations(8'd0);
    set_all_psum_init(0);
    apply_and_check;

    // -------------------------------------------------------
    // Test 2: Psum init passthrough (weights=0, psum_init=42)
    //   result[j] = 42 for all j (no multiplication involved)
    // -------------------------------------------------------
    test_name = "Psum passthrough (w=0, p=42)";
    set_all_weights(8'd0);
    set_all_activations(8'd10);
    set_all_psum_init(42);
    apply_and_check;

    // -------------------------------------------------------
    // Test 3: Negative psum init passthrough (weights=0, psum_init=-100)
    // -------------------------------------------------------
    test_name = "Neg psum passthrough (w=0, p=-100)";
    set_all_weights(8'd0);
    set_all_activations(8'd5);
    set_all_psum_init(-100);
    apply_and_check;

    // -------------------------------------------------------
    // Test 4: Per-channel psum_init, weights=0
    // -------------------------------------------------------
    test_name = "Per-channel psum passthrough";
    set_all_weights(8'd0);
    set_all_activations(8'd1);
    for (i = 0; i < ARRAY_SIZE; i = i + 1)
        psum_init_i[i * ACCUM_WIDTH +: ACCUM_WIDTH] = (i + 1) * 10; // 10,20,...,80
    apply_and_check;

    // -------------------------------------------------------
    // Test 5: Zero psum_init, identity weights (baseline behavior)
    // -------------------------------------------------------
    test_name = "Zero psum, identity weights";
    weight_i = 0;
    set_all_psum_init(0);
    for (i = 0; i < ARRAY_SIZE; i = i + 1)
        weight_i[(i * ARRAY_SIZE + i) * MULT_WIDTH +: MULT_WIDTH] = 8'd1;
    for (i = 0; i < ARRAY_SIZE; i = i + 1)
        input_i[i * MULT_WIDTH +: MULT_WIDTH] = i + 1;
    apply_and_check;

    // -------------------------------------------------------
    // Test 6: Zero psum_init, all weights=1, all activations=1
    // -------------------------------------------------------
    test_name = "Zero psum, all ones";
    set_all_weights(8'd1);
    set_all_activations(8'd1);
    set_all_psum_init(0);
    apply_and_check;

    // -------------------------------------------------------
    // Test 7: Psum_init + all ones
    //   result[j] = 100 + 8 * (1 * 1) = 108
    // -------------------------------------------------------
    test_name = "Psum=100 + all ones";
    set_all_weights(8'd1);
    set_all_activations(8'd1);
    set_all_psum_init(100);
    apply_and_check;

    // -------------------------------------------------------
    // Test 8: Zero psum_init, max positive (127 x 127)
    // -------------------------------------------------------
    test_name = "Zero psum, max pos 127x127";
    set_all_weights(8'h7F);
    set_all_activations(8'h7F);
    set_all_psum_init(0);
    apply_and_check;

    // -------------------------------------------------------
    // Test 9: Psum_init + max positive
    // -------------------------------------------------------
    test_name = "Psum=1000 + max pos 127x127";
    set_all_weights(8'h7F);
    set_all_activations(8'h7F);
    set_all_psum_init(1000);
    apply_and_check;

    // -------------------------------------------------------
    // Test 10: Negative psum_init + negative weights
    // -------------------------------------------------------
    test_name = "Psum=-500, neg w=-1, pos a=127";
    set_all_weights(8'hFF); // -1
    set_all_activations(8'h7F); // 127
    set_all_psum_init(-500);
    apply_and_check;

    // -------------------------------------------------------
    // Test 11: 2x2 top-left region with psum_init, hand-verifiable
    // -------------------------------------------------------
    //   w[0][0]= 2, w[0][1]=-3, w[1][0]= 4, w[1][1]=-1
    //   a[0]= 5, a[1]=-3,  psum[0]= 7, psum[1]= 20
    //
    //   Exact:
    //     result[0] = 7 + 2*5 + 4*(-3)       = 7 + 10 - 12  = 5
    //     result[1] = 20 + (-3)*5 + (-1)*(-3) = 20 - 15 + 3  = 8
    //     result[2..7] = psum_init[2..7] = 0
    test_name = "2x2 + psum_init, hand-verifiable";
    weight_i = 0;
    input_i = 0;
    psum_init_i = 0;
    weight_i[(0 * ARRAY_SIZE + 0) * MULT_WIDTH +: MULT_WIDTH] = 8'h02; // w[0][0] =  2
    weight_i[(0 * ARRAY_SIZE + 1) * MULT_WIDTH +: MULT_WIDTH] = 8'hFD; // w[0][1] = -3
    weight_i[(1 * ARRAY_SIZE + 0) * MULT_WIDTH +: MULT_WIDTH] = 8'h04; // w[1][0] =  4
    weight_i[(1 * ARRAY_SIZE + 1) * MULT_WIDTH +: MULT_WIDTH] = 8'hFF; // w[1][1] = -1
    input_i[0 * MULT_WIDTH +: MULT_WIDTH] = 8'h05;                     // a[0]    =  5
    input_i[1 * MULT_WIDTH +: MULT_WIDTH] = 8'hFD;                     // a[1]    = -3
    psum_init_i[0 * ACCUM_WIDTH +: ACCUM_WIDTH] = 20'd7;   // psum_init[0] = 7
    psum_init_i[1 * ACCUM_WIDTH +: ACCUM_WIDTH] = 20'd20;  // psum_init[1] = 20
    $display("  Weights:     w[0][0]=%0d, w[0][1]=%0d, w[1][0]=%0d, w[1][1]=%0d",
             $signed(weight_i[(0*ARRAY_SIZE+0)*MULT_WIDTH +: MULT_WIDTH]),
             $signed(weight_i[(0*ARRAY_SIZE+1)*MULT_WIDTH +: MULT_WIDTH]),
             $signed(weight_i[(1*ARRAY_SIZE+0)*MULT_WIDTH +: MULT_WIDTH]),
             $signed(weight_i[(1*ARRAY_SIZE+1)*MULT_WIDTH +: MULT_WIDTH]));
    $display("  Activations: a[0]=%0d, a[1]=%0d",
             $signed(input_i[0*MULT_WIDTH +: MULT_WIDTH]),
             $signed(input_i[1*MULT_WIDTH +: MULT_WIDTH]));
    $display("  Psum_init:   psum[0]=%0d, psum[1]=%0d",
             $signed(psum_init_i[0*ACCUM_WIDTH +: ACCUM_WIDTH]),
             $signed(psum_init_i[1*ACCUM_WIDTH +: ACCUM_WIDTH]));
    apply_and_check;
    $display("  Results:     result[0]=%0d, result[1]=%0d, result[2]=%0d, ..., result[7]=%0d",
             $signed(result_o[0*ACCUM_WIDTH +: ACCUM_WIDTH]),
             $signed(result_o[1*ACCUM_WIDTH +: ACCUM_WIDTH]),
             $signed(result_o[2*ACCUM_WIDTH +: ACCUM_WIDTH]),
             $signed(result_o[7*ACCUM_WIDTH +: ACCUM_WIDTH]));

    // -------------------------------------------------------
    // Test 12: Right-top 3x3 region, large values, hand-verifiable
    // -------------------------------------------------------
    //   Non-zero weights only at rows 0-2, cols 5-7:
    //
    //        col0  col1  col2  col3  col4 | col5   col6   col7
    //   row0 [  0     0     0     0     0 |  100    -80    127 ]
    //   row1 [  0     0     0     0     0 | -100     60   -128 ]
    //   row2 [  0     0     0     0     0 |   50   -127     90 ]
    //   row3 [  0     0     0     0     0 |    0      0      0 ]
    //    :                                          ...
    //   row7 [  0     0     0     0     0 |    0      0      0 ]
    //
    //   Activations: a[0]=120, a[1]=-100, a[2]=80, a[3]=-60, a[4..7]=0
    //   Psum_init:   [1000, -2000, 500, -300, 100, -150, 800, -999]
    //
    //   Hand calculation:
    //     result[0..4] = psum[0..4] (all weights zero in those columns)
    //       = [1000, -2000, 500, -300, 100]
    //
    //     result[5] = -150 + 100*120 + (-100)*(-100) + 50*80
    //               = -150 + 12000 + 10000 + 4000 = 25850
    //     result[6] = 800 + (-80)*120 + 60*(-100) + (-127)*80
    //               = 800 - 9600 - 6000 - 10160 = -24960
    //     result[7] = -999 + 127*120 + (-128)*(-100) + 90*80
    //               = -999 + 15240 + 12800 + 7200 = 34241
    //
    //   Note: a[3]=-60 is non-zero but w[3][*]=0, so it contributes nothing.
    //
    test_name = "3x3 right-top + psum, hand-verifiable";
    weight_i = 0;
    input_i = 0;
    psum_init_i = 0;
    // Weights: rows 0-2, cols 5-7
    weight_i[(0 * ARRAY_SIZE + 5) * MULT_WIDTH +: MULT_WIDTH] = 8'h64; // w[0][5] =  100
    weight_i[(0 * ARRAY_SIZE + 6) * MULT_WIDTH +: MULT_WIDTH] = 8'hB0; // w[0][6] =  -80
    weight_i[(0 * ARRAY_SIZE + 7) * MULT_WIDTH +: MULT_WIDTH] = 8'h7F; // w[0][7] =  127
    weight_i[(1 * ARRAY_SIZE + 5) * MULT_WIDTH +: MULT_WIDTH] = 8'h9C; // w[1][5] = -100
    weight_i[(1 * ARRAY_SIZE + 6) * MULT_WIDTH +: MULT_WIDTH] = 8'h3C; // w[1][6] =   60
    weight_i[(1 * ARRAY_SIZE + 7) * MULT_WIDTH +: MULT_WIDTH] = 8'h80; // w[1][7] = -128
    weight_i[(2 * ARRAY_SIZE + 5) * MULT_WIDTH +: MULT_WIDTH] = 8'h32; // w[2][5] =   50
    weight_i[(2 * ARRAY_SIZE + 6) * MULT_WIDTH +: MULT_WIDTH] = 8'h81; // w[2][6] = -127
    weight_i[(2 * ARRAY_SIZE + 7) * MULT_WIDTH +: MULT_WIDTH] = 8'h5A; // w[2][7] =   90
    // Activations: first 4 non-zero
    input_i[0 * MULT_WIDTH +: MULT_WIDTH] = 8'h78; // a[0] =  120
    input_i[1 * MULT_WIDTH +: MULT_WIDTH] = 8'h9C; // a[1] = -100
    input_i[2 * MULT_WIDTH +: MULT_WIDTH] = 8'h50; // a[2] =   80
    input_i[3 * MULT_WIDTH +: MULT_WIDTH] = 8'hC4; // a[3] =  -60
    // Psum_init: all non-zero
    psum_init_i[0 * ACCUM_WIDTH +: ACCUM_WIDTH] =  20'sd1000;  // psum[0] =  1000
    psum_init_i[1 * ACCUM_WIDTH +: ACCUM_WIDTH] = -20'sd2000;  // psum[1] = -2000
    psum_init_i[2 * ACCUM_WIDTH +: ACCUM_WIDTH] =  20'sd500;   // psum[2] =  500
    psum_init_i[3 * ACCUM_WIDTH +: ACCUM_WIDTH] = -20'sd300;   // psum[3] = -300
    psum_init_i[4 * ACCUM_WIDTH +: ACCUM_WIDTH] =  20'sd100;   // psum[4] =  100
    psum_init_i[5 * ACCUM_WIDTH +: ACCUM_WIDTH] = -20'sd150;   // psum[5] = -150
    psum_init_i[6 * ACCUM_WIDTH +: ACCUM_WIDTH] =  20'sd800;   // psum[6] =  800
    psum_init_i[7 * ACCUM_WIDTH +: ACCUM_WIDTH] = -20'sd999;   // psum[7] = -999
    $display("  Weights (rows 0-2, cols 5-7):");
    $display("    w[0][5]=%0d, w[0][6]=%0d, w[0][7]=%0d",
             $signed(weight_i[(0*ARRAY_SIZE+5)*MULT_WIDTH +: MULT_WIDTH]),
             $signed(weight_i[(0*ARRAY_SIZE+6)*MULT_WIDTH +: MULT_WIDTH]),
             $signed(weight_i[(0*ARRAY_SIZE+7)*MULT_WIDTH +: MULT_WIDTH]));
    $display("    w[1][5]=%0d, w[1][6]=%0d, w[1][7]=%0d",
             $signed(weight_i[(1*ARRAY_SIZE+5)*MULT_WIDTH +: MULT_WIDTH]),
             $signed(weight_i[(1*ARRAY_SIZE+6)*MULT_WIDTH +: MULT_WIDTH]),
             $signed(weight_i[(1*ARRAY_SIZE+7)*MULT_WIDTH +: MULT_WIDTH]));
    $display("    w[2][5]=%0d, w[2][6]=%0d, w[2][7]=%0d",
             $signed(weight_i[(2*ARRAY_SIZE+5)*MULT_WIDTH +: MULT_WIDTH]),
             $signed(weight_i[(2*ARRAY_SIZE+6)*MULT_WIDTH +: MULT_WIDTH]),
             $signed(weight_i[(2*ARRAY_SIZE+7)*MULT_WIDTH +: MULT_WIDTH]));
    $display("  Activations: a[0]=%0d, a[1]=%0d, a[2]=%0d, a[3]=%0d",
             $signed(input_i[0*MULT_WIDTH +: MULT_WIDTH]),
             $signed(input_i[1*MULT_WIDTH +: MULT_WIDTH]),
             $signed(input_i[2*MULT_WIDTH +: MULT_WIDTH]),
             $signed(input_i[3*MULT_WIDTH +: MULT_WIDTH]));
    $display("  Psum_init:   [%0d, %0d, %0d, %0d, %0d, %0d, %0d, %0d]",
             $signed(psum_init_i[0*ACCUM_WIDTH +: ACCUM_WIDTH]),
             $signed(psum_init_i[1*ACCUM_WIDTH +: ACCUM_WIDTH]),
             $signed(psum_init_i[2*ACCUM_WIDTH +: ACCUM_WIDTH]),
             $signed(psum_init_i[3*ACCUM_WIDTH +: ACCUM_WIDTH]),
             $signed(psum_init_i[4*ACCUM_WIDTH +: ACCUM_WIDTH]),
             $signed(psum_init_i[5*ACCUM_WIDTH +: ACCUM_WIDTH]),
             $signed(psum_init_i[6*ACCUM_WIDTH +: ACCUM_WIDTH]),
             $signed(psum_init_i[7*ACCUM_WIDTH +: ACCUM_WIDTH]));
    apply_and_check;
    $display("  Results:     [%0d, %0d, %0d, %0d, %0d, %0d, %0d, %0d]",
             $signed(result_o[0*ACCUM_WIDTH +: ACCUM_WIDTH]),
             $signed(result_o[1*ACCUM_WIDTH +: ACCUM_WIDTH]),
             $signed(result_o[2*ACCUM_WIDTH +: ACCUM_WIDTH]),
             $signed(result_o[3*ACCUM_WIDTH +: ACCUM_WIDTH]),
             $signed(result_o[4*ACCUM_WIDTH +: ACCUM_WIDTH]),
             $signed(result_o[5*ACCUM_WIDTH +: ACCUM_WIDTH]),
             $signed(result_o[6*ACCUM_WIDTH +: ACCUM_WIDTH]),
             $signed(result_o[7*ACCUM_WIDTH +: ACCUM_WIDTH]));

    // -------------------------------------------------------
    // Test 13: Single PE active per column with psum_init
    // -------------------------------------------------------
    for (k = 0; k < ARRAY_SIZE; k = k + 1) begin
        $sformat(test_name, "Single PE row %0d + psum", k);
        weight_i = 0;
        input_i = 0;
        set_all_psum_init(50);
        for (j = 0; j < ARRAY_SIZE; j = j + 1)
            weight_i[(k * ARRAY_SIZE + j) * MULT_WIDTH +: MULT_WIDTH] = 8'h05; // +5
        input_i[k * MULT_WIDTH +: MULT_WIDTH] = 8'hFB; // -5
        apply_and_check;
    end

    // -------------------------------------------------------
    // Test 13: 100 random tests (random weights, activations, psum_init)
    // -------------------------------------------------------
    $display("----------------------------------------");
    $display("Starting 100 random tests...");
    for (i = 0; i < 100; i = i + 1) begin
        $sformat(test_name, "Random test %0d", i);
        for (j = 0; j < ARRAY_SIZE * ARRAY_SIZE; j = j + 1)
            weight_i[j * MULT_WIDTH +: MULT_WIDTH] = $random;
        for (j = 0; j < ARRAY_SIZE; j = j + 1)
            input_i[j * MULT_WIDTH +: MULT_WIDTH] = $random;
        for (j = 0; j < ARRAY_SIZE; j = j + 1)
            psum_init_i[j * ACCUM_WIDTH +: ACCUM_WIDTH] = $random % (1 << (ACCUM_WIDTH - 1));
        apply_and_check;
    end

    // -------------------------------------------------------
    // Test 14: Streaming (activations change every cycle) with psum_init
    // -------------------------------------------------------
    $display("----------------------------------------");
    $display("Starting streaming test (%0d cycles)...", STREAM_LENGTH);
    streaming_test;

    // -------------------------------------------------------
    // Summary
    // -------------------------------------------------------
    $display("========================================");
    $display("TEST SUMMARY");
    $display("Total tests: %0d", test_count);
    $display("Passed:      %0d", pass_count);
    $display("Failed:      %0d", error_count);
    $display("========================================");
    if (error_count == 0)
        $display("ALL TESTS PASSED");
    else
        $display("SOME TESTS FAILED");
    $finish;
end

endmodule
