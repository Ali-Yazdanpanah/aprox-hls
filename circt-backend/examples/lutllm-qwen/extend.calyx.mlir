module attributes {calyx.entrypoint = "main"} {
  calyx.component @main(%clk: i1 {clk}, %reset: i1 {reset}, %go: i1 {go}) -> (%done: i1 {done}) {
    %mem_1.addr0, %mem_1.clk, %mem_1.reset, %mem_1.content_en, %mem_1.write_en, %mem_1.write_data, %mem_1.read_data, %mem_1.done = calyx.seq_mem @mem_1 <[128] x 64> [7] {external = true} : i7, i1, i1, i1, i1, i64, i64, i1
    %mem_0.addr0, %mem_0.clk, %mem_0.reset, %mem_0.content_en, %mem_0.write_en, %mem_0.write_data, %mem_0.read_data, %mem_0.done = calyx.seq_mem @mem_0 <[128] x 8> [7] {external = true} : i7, i1, i1, i1, i1, i8, i8, i1
    %extend_instance.clk, %extend_instance.reset, %extend_instance.go, %extend_instance.done = calyx.instance @extend_instance of @extend : i1, i1, i1, i1
    calyx.wires {
    }
    calyx.control {
      calyx.seq {
        calyx.seq {
          calyx.invoke @extend_instance[arg_mem_0 = mem_0, arg_mem_1 = mem_1]() -> ()
        }
      }
    }
  } {toplevel}
  calyx.component @extend(%clk: i1 {clk}, %reset: i1 {reset}, %go: i1 {go}) -> (%done: i1 {done}) {
    %c1_i32 = hw.constant 1 : i32
    %true = hw.constant true
    %false = hw.constant false
    %c0_i32 = hw.constant 0 : i32
    %std_slice_1.in, %std_slice_1.out = calyx.std_slice @std_slice_1 : i32, i7
    %std_slice_0.in, %std_slice_0.out = calyx.std_slice @std_slice_0 : i32, i7
    %std_add_0.left, %std_add_0.right, %std_add_0.out = calyx.std_add @std_add_0 : i32, i32, i32
    %std_pad_0.in, %std_pad_0.out = calyx.std_pad @std_pad_0 : i8, i64
    %for_0_induction_var_reg.in, %for_0_induction_var_reg.write_en, %for_0_induction_var_reg.clk, %for_0_induction_var_reg.reset, %for_0_induction_var_reg.out, %for_0_induction_var_reg.done = calyx.register @for_0_induction_var_reg : i32, i1, i1, i1, i32, i1
    %arg_mem_1.addr0, %arg_mem_1.clk, %arg_mem_1.reset, %arg_mem_1.content_en, %arg_mem_1.write_en, %arg_mem_1.write_data, %arg_mem_1.read_data, %arg_mem_1.done = calyx.seq_mem @arg_mem_1 <[128] x 64> [7] : i7, i1, i1, i1, i1, i64, i64, i1
    %arg_mem_0.addr0, %arg_mem_0.clk, %arg_mem_0.reset, %arg_mem_0.content_en, %arg_mem_0.write_en, %arg_mem_0.write_data, %arg_mem_0.read_data, %arg_mem_0.done = calyx.seq_mem @arg_mem_0 <[128] x 8> [7] : i7, i1, i1, i1, i1, i8, i8, i1
    calyx.wires {
      calyx.group @init_for_0_induction_var {
        calyx.assign %for_0_induction_var_reg.in = %c0_i32 : i32
        calyx.assign %for_0_induction_var_reg.write_en = %true : i1
        calyx.group_done %for_0_induction_var_reg.done : i1
      }
      calyx.group @bb0_0 {
        calyx.assign %std_slice_1.in = %for_0_induction_var_reg.out : i32
        calyx.assign %arg_mem_0.addr0 = %std_slice_1.out : i7
        calyx.assign %arg_mem_0.content_en = %true : i1
        calyx.assign %arg_mem_0.write_en = %false : i1
        calyx.group_done %arg_mem_0.done : i1
      }
      calyx.group @bb0_2 {
        calyx.assign %std_slice_0.in = %for_0_induction_var_reg.out : i32
        calyx.assign %arg_mem_1.addr0 = %std_slice_0.out : i7
        calyx.assign %arg_mem_1.write_data = %std_pad_0.out : i64
        calyx.assign %arg_mem_1.write_en = %true : i1
        calyx.assign %arg_mem_1.content_en = %true : i1
        calyx.assign %std_pad_0.in = %arg_mem_0.read_data : i8
        calyx.group_done %arg_mem_1.done : i1
      }
      calyx.group @incr_for_0_induction_var {
        calyx.assign %std_add_0.left = %for_0_induction_var_reg.out : i32
        calyx.assign %std_add_0.right = %c1_i32 : i32
        calyx.assign %for_0_induction_var_reg.in = %std_add_0.out : i32
        calyx.assign %for_0_induction_var_reg.write_en = %true : i1
        calyx.group_done %for_0_induction_var_reg.done : i1
      }
    }
    calyx.control {
      calyx.seq {
        calyx.par {
          calyx.enable @init_for_0_induction_var
        }
        calyx.repeat 128 {
          calyx.seq {
            calyx.seq {
              calyx.enable @bb0_0
              calyx.enable @bb0_2
            }
            calyx.enable @incr_for_0_induction_var
          }
        }
      }
    }
  }
}

