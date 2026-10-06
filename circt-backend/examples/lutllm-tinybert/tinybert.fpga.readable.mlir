// TinyBERT (4L-312D, seq 16) with its 24 encoder Linears in LUT-LLM's exact format, after run.sh: --convert-lutllm-linear-to-fpga + --linalg-to-fpga.
// DUMMY tables (random). Large constants are elided (dense_resource<__elided__>); out/tinybert.fpga.mlir has them.
module {
  func.func @tinybert(%arg0: tensor<1x16xi64>, %arg1: tensor<1x16xi64>) -> tensor<1x312xf32> {
    %cst = arith.constant dense<0.196116135> : tensor<f32>
    %cst_0 = arith.constant dense<0> : tensor<1x16xi64>
    %cst_1 = arith.constant dense<true> : tensor<1x1x16x1xi1>
    %cst_2 = arith.constant dense_resource<__elided__> : tensor<1x16x312xf32>
    %cst_3 = arith.constant dense_resource<__elided__> : tensor<1x16x312xf32>
    %cst_4 = arith.constant dense<true> : tensor<i1>
    %cst_5 = arith.constant dense_resource<torch_tensor_312_torch.float32_38> : tensor<312xf32>
    %cst_6 = arith.constant dense_resource<torch_tensor_312_312_torch.float32> : tensor<312x312xf32>
    %cst_7 = arith.constant dense_resource<torch_tensor_312_torch.float32_37> : tensor<312xf32>
    %cst_8 = arith.constant dense_resource<torch_tensor_312_torch.float32_36> : tensor<312xf32>
    %cst_9 = arith.constant dense_resource<torch_tensor_312_torch.float32_34> : tensor<312xf32>
    %cst_10 = arith.constant dense_resource<torch_tensor_312_torch.float32_33> : tensor<312xf32>
    %cst_11 = arith.constant dense_resource<torch_tensor_312_torch.float32_28> : tensor<312xf32>
    %cst_12 = arith.constant dense_resource<torch_tensor_312_torch.float32_27> : tensor<312xf32>
    %cst_13 = arith.constant dense_resource<torch_tensor_312_torch.float32_25> : tensor<312xf32>
    %cst_14 = arith.constant dense_resource<torch_tensor_312_torch.float32_24> : tensor<312xf32>
    %cst_15 = arith.constant dense_resource<torch_tensor_312_torch.float32_19> : tensor<312xf32>
    %cst_16 = arith.constant dense_resource<torch_tensor_312_torch.float32_18> : tensor<312xf32>
    %cst_17 = arith.constant dense_resource<torch_tensor_312_torch.float32_16> : tensor<312xf32>
    %cst_18 = arith.constant dense_resource<torch_tensor_312_torch.float32_15> : tensor<312xf32>
    %cst_19 = arith.constant dense_resource<torch_tensor_312_torch.float32_10> : tensor<312xf32>
    %cst_20 = arith.constant dense_resource<torch_tensor_312_torch.float32_9> : tensor<312xf32>
    %cst_21 = arith.constant dense_resource<torch_tensor_312_torch.float32_7> : tensor<312xf32>
    %cst_22 = arith.constant dense_resource<torch_tensor_312_torch.float32_6> : tensor<312xf32>
    %cst_23 = arith.constant dense_resource<torch_tensor_312_torch.float32_1> : tensor<312xf32>
    %cst_24 = arith.constant dense_resource<torch_tensor_312_torch.float32> : tensor<312xf32>
    %cst_25 = arith.constant dense_resource<torch_tensor_30522_312_torch.float32> : tensor<30522x312xf32>
    %0 = fpga.embedding %cst_25, %arg0 : (tensor<30522x312xf32>, tensor<1x16xi64>) -> tensor<1x16x312xf32>
    %1 = fpga.add %0, %cst_3 : (tensor<1x16x312xf32>, tensor<1x16x312xf32>) -> tensor<1x16x312xf32>
    %2 = fpga.add %1, %cst_2 : (tensor<1x16x312xf32>, tensor<1x16x312xf32>) -> tensor<1x16x312xf32>
    %3 = fpga.layernorm %2, %cst_24, %cst_23 {epsilon = 9.99999996E-13 : f32} : (tensor<1x16x312xf32>, tensor<312xf32>, tensor<312xf32>) -> tensor<1x16x312xf32>
    %4 = arith.cmpi ne, %arg1, %cst_0 : tensor<1x16xi64>
    %5 = fpga.and %cst_4, %cst_1 : (tensor<i1>, tensor<1x1x16x1xi1>) -> tensor<1x1x16x1xi1>
    %expanded = tensor.expand_shape %4 [[0], [1, 2, 3]] output_shape [1, 1, 1, 16] : tensor<1x16xi1> into tensor<1x1x1x16xi1>
    %6 = fpga.and %5, %expanded : (tensor<1x1x16x1xi1>, tensor<1x1x1x16xi1>) -> tensor<1x1x16x16xi1>
    %collapsed = tensor.collapse_shape %3 [[0, 1], [2]] : tensor<1x16x312xf32> into tensor<16x312xf32>
    %7 = call @lutllm_linear_0(%collapsed) : (tensor<16x312xf32>) -> tensor<16x312xf32>
    %expanded_26 = tensor.expand_shape %7 [[0, 1], [2, 3]] output_shape [1, 16, 12, 26] : tensor<16x312xf32> into tensor<1x16x12x26xf32>
    %8 = fpga.transpose %expanded_26 {permutation = array<i64: 0, 2, 1, 3>} : (tensor<1x16x12x26xf32>) -> tensor<1x12x16x26xf32>
    %9 = call @lutllm_linear_1(%collapsed) : (tensor<16x312xf32>) -> tensor<16x312xf32>
    %expanded_27 = tensor.expand_shape %9 [[0, 1], [2, 3]] output_shape [1, 16, 12, 26] : tensor<16x312xf32> into tensor<1x16x12x26xf32>
    %10 = call @lutllm_linear_2(%collapsed) : (tensor<16x312xf32>) -> tensor<16x312xf32>
    %expanded_28 = tensor.expand_shape %10 [[0, 1], [2, 3]] output_shape [1, 16, 12, 26] : tensor<16x312xf32> into tensor<1x16x12x26xf32>
    %11 = fpga.transpose %expanded_28 {permutation = array<i64: 0, 2, 1, 3>} : (tensor<1x16x12x26xf32>) -> tensor<1x12x16x26xf32>
    %12 = fpga.transpose %expanded_27 {permutation = array<i64: 0, 2, 3, 1>} : (tensor<1x16x12x26xf32>) -> tensor<1x12x26x16xf32>
    %collapsed_29 = tensor.collapse_shape %8 [[0, 1], [2], [3]] : tensor<1x12x16x26xf32> into tensor<12x16x26xf32>
    %collapsed_30 = tensor.collapse_shape %12 [[0, 1], [2], [3]] : tensor<1x12x26x16xf32> into tensor<12x26x16xf32>
    %13 = fpga.batch_matmul %collapsed_29, %collapsed_30 : (tensor<12x16x26xf32>, tensor<12x26x16xf32>) -> tensor<12x16x16xf32>
    %expanded_31 = tensor.expand_shape %13 [[0, 1], [2], [3]] output_shape [1, 12, 16, 16] : tensor<12x16x16xf32> into tensor<1x12x16x16xf32>
    %14 = fpga.mul %expanded_31, %cst : (tensor<1x12x16x16xf32>, tensor<f32>) -> tensor<1x12x16x16xf32>
    %15 = fpga.mask %14, %6 {fill = -3.40282347E+38 : f32} : (tensor<1x12x16x16xf32>, tensor<1x1x16x16xi1>) -> tensor<1x12x16x16xf32>
    %16 = fpga.softmax %15 {dimension = 3 : i64} : tensor<1x12x16x16xf32>
    %collapsed_32 = tensor.collapse_shape %16 [[0, 1], [2], [3]] : tensor<1x12x16x16xf32> into tensor<12x16x16xf32>
    %collapsed_33 = tensor.collapse_shape %11 [[0, 1], [2], [3]] : tensor<1x12x16x26xf32> into tensor<12x16x26xf32>
    %17 = fpga.batch_matmul %collapsed_32, %collapsed_33 : (tensor<12x16x16xf32>, tensor<12x16x26xf32>) -> tensor<12x16x26xf32>
    %expanded_34 = tensor.expand_shape %17 [[0, 1], [2], [3]] output_shape [1, 12, 16, 26] : tensor<12x16x26xf32> into tensor<1x12x16x26xf32>
    %18 = fpga.transpose %expanded_34 {permutation = array<i64: 0, 2, 1, 3>} : (tensor<1x12x16x26xf32>) -> tensor<1x16x12x26xf32>
    %collapsed_35 = tensor.collapse_shape %18 [[0, 1], [2, 3]] : tensor<1x16x12x26xf32> into tensor<16x312xf32>
    %19 = call @lutllm_linear_3(%collapsed_35) : (tensor<16x312xf32>) -> tensor<16x312xf32>
    %expanded_36 = tensor.expand_shape %19 [[0, 1], [2]] output_shape [1, 16, 312] : tensor<16x312xf32> into tensor<1x16x312xf32>
    %20 = fpga.add %expanded_36, %3 : (tensor<1x16x312xf32>, tensor<1x16x312xf32>) -> tensor<1x16x312xf32>
    %21 = fpga.layernorm %20, %cst_22, %cst_21 {epsilon = 9.99999996E-13 : f32} : (tensor<1x16x312xf32>, tensor<312xf32>, tensor<312xf32>) -> tensor<1x16x312xf32>
    %collapsed_37 = tensor.collapse_shape %21 [[0, 1], [2]] : tensor<1x16x312xf32> into tensor<16x312xf32>
    %22 = call @lutllm_linear_4(%collapsed_37) : (tensor<16x312xf32>) -> tensor<16x1200xf32>
    %expanded_38 = tensor.expand_shape %22 [[0, 1], [2]] output_shape [1, 16, 1200] : tensor<16x1200xf32> into tensor<1x16x1200xf32>
    %23 = fpga.gelu %expanded_38 : tensor<1x16x1200xf32>
    %collapsed_39 = tensor.collapse_shape %23 [[0, 1], [2]] : tensor<1x16x1200xf32> into tensor<16x1200xf32>
    %24 = call @lutllm_linear_5(%collapsed_39) : (tensor<16x1200xf32>) -> tensor<16x312xf32>
    %expanded_40 = tensor.expand_shape %24 [[0, 1], [2]] output_shape [1, 16, 312] : tensor<16x312xf32> into tensor<1x16x312xf32>
    %25 = fpga.add %expanded_40, %21 : (tensor<1x16x312xf32>, tensor<1x16x312xf32>) -> tensor<1x16x312xf32>
    %26 = fpga.layernorm %25, %cst_20, %cst_19 {epsilon = 9.99999996E-13 : f32} : (tensor<1x16x312xf32>, tensor<312xf32>, tensor<312xf32>) -> tensor<1x16x312xf32>
    %collapsed_41 = tensor.collapse_shape %26 [[0, 1], [2]] : tensor<1x16x312xf32> into tensor<16x312xf32>
    %27 = call @lutllm_linear_6(%collapsed_41) : (tensor<16x312xf32>) -> tensor<16x312xf32>
    %expanded_42 = tensor.expand_shape %27 [[0, 1], [2, 3]] output_shape [1, 16, 12, 26] : tensor<16x312xf32> into tensor<1x16x12x26xf32>
    %28 = fpga.transpose %expanded_42 {permutation = array<i64: 0, 2, 1, 3>} : (tensor<1x16x12x26xf32>) -> tensor<1x12x16x26xf32>
    %29 = call @lutllm_linear_7(%collapsed_41) : (tensor<16x312xf32>) -> tensor<16x312xf32>
    %expanded_43 = tensor.expand_shape %29 [[0, 1], [2, 3]] output_shape [1, 16, 12, 26] : tensor<16x312xf32> into tensor<1x16x12x26xf32>
    %30 = call @lutllm_linear_8(%collapsed_41) : (tensor<16x312xf32>) -> tensor<16x312xf32>
    %expanded_44 = tensor.expand_shape %30 [[0, 1], [2, 3]] output_shape [1, 16, 12, 26] : tensor<16x312xf32> into tensor<1x16x12x26xf32>
    %31 = fpga.transpose %expanded_44 {permutation = array<i64: 0, 2, 1, 3>} : (tensor<1x16x12x26xf32>) -> tensor<1x12x16x26xf32>
    %32 = fpga.transpose %expanded_43 {permutation = array<i64: 0, 2, 3, 1>} : (tensor<1x16x12x26xf32>) -> tensor<1x12x26x16xf32>
    %collapsed_45 = tensor.collapse_shape %28 [[0, 1], [2], [3]] : tensor<1x12x16x26xf32> into tensor<12x16x26xf32>
    %collapsed_46 = tensor.collapse_shape %32 [[0, 1], [2], [3]] : tensor<1x12x26x16xf32> into tensor<12x26x16xf32>
    %33 = fpga.batch_matmul %collapsed_45, %collapsed_46 : (tensor<12x16x26xf32>, tensor<12x26x16xf32>) -> tensor<12x16x16xf32>
    %expanded_47 = tensor.expand_shape %33 [[0, 1], [2], [3]] output_shape [1, 12, 16, 16] : tensor<12x16x16xf32> into tensor<1x12x16x16xf32>
    %34 = fpga.mul %expanded_47, %cst : (tensor<1x12x16x16xf32>, tensor<f32>) -> tensor<1x12x16x16xf32>
    %35 = fpga.mask %34, %6 {fill = -3.40282347E+38 : f32} : (tensor<1x12x16x16xf32>, tensor<1x1x16x16xi1>) -> tensor<1x12x16x16xf32>
    %36 = fpga.softmax %35 {dimension = 3 : i64} : tensor<1x12x16x16xf32>
    %collapsed_48 = tensor.collapse_shape %36 [[0, 1], [2], [3]] : tensor<1x12x16x16xf32> into tensor<12x16x16xf32>
    %collapsed_49 = tensor.collapse_shape %31 [[0, 1], [2], [3]] : tensor<1x12x16x26xf32> into tensor<12x16x26xf32>
    %37 = fpga.batch_matmul %collapsed_48, %collapsed_49 : (tensor<12x16x16xf32>, tensor<12x16x26xf32>) -> tensor<12x16x26xf32>
    %expanded_50 = tensor.expand_shape %37 [[0, 1], [2], [3]] output_shape [1, 12, 16, 26] : tensor<12x16x26xf32> into tensor<1x12x16x26xf32>
    %38 = fpga.transpose %expanded_50 {permutation = array<i64: 0, 2, 1, 3>} : (tensor<1x12x16x26xf32>) -> tensor<1x16x12x26xf32>
    %collapsed_51 = tensor.collapse_shape %38 [[0, 1], [2, 3]] : tensor<1x16x12x26xf32> into tensor<16x312xf32>
    %39 = call @lutllm_linear_9(%collapsed_51) : (tensor<16x312xf32>) -> tensor<16x312xf32>
    %expanded_52 = tensor.expand_shape %39 [[0, 1], [2]] output_shape [1, 16, 312] : tensor<16x312xf32> into tensor<1x16x312xf32>
    %40 = fpga.add %expanded_52, %26 : (tensor<1x16x312xf32>, tensor<1x16x312xf32>) -> tensor<1x16x312xf32>
    %41 = fpga.layernorm %40, %cst_18, %cst_17 {epsilon = 9.99999996E-13 : f32} : (tensor<1x16x312xf32>, tensor<312xf32>, tensor<312xf32>) -> tensor<1x16x312xf32>
    %collapsed_53 = tensor.collapse_shape %41 [[0, 1], [2]] : tensor<1x16x312xf32> into tensor<16x312xf32>
    %42 = call @lutllm_linear_10(%collapsed_53) : (tensor<16x312xf32>) -> tensor<16x1200xf32>
    %expanded_54 = tensor.expand_shape %42 [[0, 1], [2]] output_shape [1, 16, 1200] : tensor<16x1200xf32> into tensor<1x16x1200xf32>
    %43 = fpga.gelu %expanded_54 : tensor<1x16x1200xf32>
    %collapsed_55 = tensor.collapse_shape %43 [[0, 1], [2]] : tensor<1x16x1200xf32> into tensor<16x1200xf32>
    %44 = call @lutllm_linear_11(%collapsed_55) : (tensor<16x1200xf32>) -> tensor<16x312xf32>
    %expanded_56 = tensor.expand_shape %44 [[0, 1], [2]] output_shape [1, 16, 312] : tensor<16x312xf32> into tensor<1x16x312xf32>
    %45 = fpga.add %expanded_56, %41 : (tensor<1x16x312xf32>, tensor<1x16x312xf32>) -> tensor<1x16x312xf32>
    %46 = fpga.layernorm %45, %cst_16, %cst_15 {epsilon = 9.99999996E-13 : f32} : (tensor<1x16x312xf32>, tensor<312xf32>, tensor<312xf32>) -> tensor<1x16x312xf32>
    %collapsed_57 = tensor.collapse_shape %46 [[0, 1], [2]] : tensor<1x16x312xf32> into tensor<16x312xf32>
    %47 = call @lutllm_linear_12(%collapsed_57) : (tensor<16x312xf32>) -> tensor<16x312xf32>
    %expanded_58 = tensor.expand_shape %47 [[0, 1], [2, 3]] output_shape [1, 16, 12, 26] : tensor<16x312xf32> into tensor<1x16x12x26xf32>
    %48 = fpga.transpose %expanded_58 {permutation = array<i64: 0, 2, 1, 3>} : (tensor<1x16x12x26xf32>) -> tensor<1x12x16x26xf32>
    %49 = call @lutllm_linear_13(%collapsed_57) : (tensor<16x312xf32>) -> tensor<16x312xf32>
    %expanded_59 = tensor.expand_shape %49 [[0, 1], [2, 3]] output_shape [1, 16, 12, 26] : tensor<16x312xf32> into tensor<1x16x12x26xf32>
    %50 = call @lutllm_linear_14(%collapsed_57) : (tensor<16x312xf32>) -> tensor<16x312xf32>
    %expanded_60 = tensor.expand_shape %50 [[0, 1], [2, 3]] output_shape [1, 16, 12, 26] : tensor<16x312xf32> into tensor<1x16x12x26xf32>
    %51 = fpga.transpose %expanded_60 {permutation = array<i64: 0, 2, 1, 3>} : (tensor<1x16x12x26xf32>) -> tensor<1x12x16x26xf32>
    %52 = fpga.transpose %expanded_59 {permutation = array<i64: 0, 2, 3, 1>} : (tensor<1x16x12x26xf32>) -> tensor<1x12x26x16xf32>
    %collapsed_61 = tensor.collapse_shape %48 [[0, 1], [2], [3]] : tensor<1x12x16x26xf32> into tensor<12x16x26xf32>
    %collapsed_62 = tensor.collapse_shape %52 [[0, 1], [2], [3]] : tensor<1x12x26x16xf32> into tensor<12x26x16xf32>
    %53 = fpga.batch_matmul %collapsed_61, %collapsed_62 : (tensor<12x16x26xf32>, tensor<12x26x16xf32>) -> tensor<12x16x16xf32>
    %expanded_63 = tensor.expand_shape %53 [[0, 1], [2], [3]] output_shape [1, 12, 16, 16] : tensor<12x16x16xf32> into tensor<1x12x16x16xf32>
    %54 = fpga.mul %expanded_63, %cst : (tensor<1x12x16x16xf32>, tensor<f32>) -> tensor<1x12x16x16xf32>
    %55 = fpga.mask %54, %6 {fill = -3.40282347E+38 : f32} : (tensor<1x12x16x16xf32>, tensor<1x1x16x16xi1>) -> tensor<1x12x16x16xf32>
    %56 = fpga.softmax %55 {dimension = 3 : i64} : tensor<1x12x16x16xf32>
    %collapsed_64 = tensor.collapse_shape %56 [[0, 1], [2], [3]] : tensor<1x12x16x16xf32> into tensor<12x16x16xf32>
    %collapsed_65 = tensor.collapse_shape %51 [[0, 1], [2], [3]] : tensor<1x12x16x26xf32> into tensor<12x16x26xf32>
    %57 = fpga.batch_matmul %collapsed_64, %collapsed_65 : (tensor<12x16x16xf32>, tensor<12x16x26xf32>) -> tensor<12x16x26xf32>
    %expanded_66 = tensor.expand_shape %57 [[0, 1], [2], [3]] output_shape [1, 12, 16, 26] : tensor<12x16x26xf32> into tensor<1x12x16x26xf32>
    %58 = fpga.transpose %expanded_66 {permutation = array<i64: 0, 2, 1, 3>} : (tensor<1x12x16x26xf32>) -> tensor<1x16x12x26xf32>
    %collapsed_67 = tensor.collapse_shape %58 [[0, 1], [2, 3]] : tensor<1x16x12x26xf32> into tensor<16x312xf32>
    %59 = call @lutllm_linear_15(%collapsed_67) : (tensor<16x312xf32>) -> tensor<16x312xf32>
    %expanded_68 = tensor.expand_shape %59 [[0, 1], [2]] output_shape [1, 16, 312] : tensor<16x312xf32> into tensor<1x16x312xf32>
    %60 = fpga.add %expanded_68, %46 : (tensor<1x16x312xf32>, tensor<1x16x312xf32>) -> tensor<1x16x312xf32>
    %61 = fpga.layernorm %60, %cst_14, %cst_13 {epsilon = 9.99999996E-13 : f32} : (tensor<1x16x312xf32>, tensor<312xf32>, tensor<312xf32>) -> tensor<1x16x312xf32>
    %collapsed_69 = tensor.collapse_shape %61 [[0, 1], [2]] : tensor<1x16x312xf32> into tensor<16x312xf32>
    %62 = call @lutllm_linear_16(%collapsed_69) : (tensor<16x312xf32>) -> tensor<16x1200xf32>
    %expanded_70 = tensor.expand_shape %62 [[0, 1], [2]] output_shape [1, 16, 1200] : tensor<16x1200xf32> into tensor<1x16x1200xf32>
    %63 = fpga.gelu %expanded_70 : tensor<1x16x1200xf32>
    %collapsed_71 = tensor.collapse_shape %63 [[0, 1], [2]] : tensor<1x16x1200xf32> into tensor<16x1200xf32>
    %64 = call @lutllm_linear_17(%collapsed_71) : (tensor<16x1200xf32>) -> tensor<16x312xf32>
    %expanded_72 = tensor.expand_shape %64 [[0, 1], [2]] output_shape [1, 16, 312] : tensor<16x312xf32> into tensor<1x16x312xf32>
    %65 = fpga.add %expanded_72, %61 : (tensor<1x16x312xf32>, tensor<1x16x312xf32>) -> tensor<1x16x312xf32>
    %66 = fpga.layernorm %65, %cst_12, %cst_11 {epsilon = 9.99999996E-13 : f32} : (tensor<1x16x312xf32>, tensor<312xf32>, tensor<312xf32>) -> tensor<1x16x312xf32>
    %collapsed_73 = tensor.collapse_shape %66 [[0, 1], [2]] : tensor<1x16x312xf32> into tensor<16x312xf32>
    %67 = call @lutllm_linear_18(%collapsed_73) : (tensor<16x312xf32>) -> tensor<16x312xf32>
    %expanded_74 = tensor.expand_shape %67 [[0, 1], [2, 3]] output_shape [1, 16, 12, 26] : tensor<16x312xf32> into tensor<1x16x12x26xf32>
    %68 = fpga.transpose %expanded_74 {permutation = array<i64: 0, 2, 1, 3>} : (tensor<1x16x12x26xf32>) -> tensor<1x12x16x26xf32>
    %69 = call @lutllm_linear_19(%collapsed_73) : (tensor<16x312xf32>) -> tensor<16x312xf32>
    %expanded_75 = tensor.expand_shape %69 [[0, 1], [2, 3]] output_shape [1, 16, 12, 26] : tensor<16x312xf32> into tensor<1x16x12x26xf32>
    %70 = call @lutllm_linear_20(%collapsed_73) : (tensor<16x312xf32>) -> tensor<16x312xf32>
    %expanded_76 = tensor.expand_shape %70 [[0, 1], [2, 3]] output_shape [1, 16, 12, 26] : tensor<16x312xf32> into tensor<1x16x12x26xf32>
    %71 = fpga.transpose %expanded_76 {permutation = array<i64: 0, 2, 1, 3>} : (tensor<1x16x12x26xf32>) -> tensor<1x12x16x26xf32>
    %72 = fpga.transpose %expanded_75 {permutation = array<i64: 0, 2, 3, 1>} : (tensor<1x16x12x26xf32>) -> tensor<1x12x26x16xf32>
    %collapsed_77 = tensor.collapse_shape %68 [[0, 1], [2], [3]] : tensor<1x12x16x26xf32> into tensor<12x16x26xf32>
    %collapsed_78 = tensor.collapse_shape %72 [[0, 1], [2], [3]] : tensor<1x12x26x16xf32> into tensor<12x26x16xf32>
    %73 = fpga.batch_matmul %collapsed_77, %collapsed_78 : (tensor<12x16x26xf32>, tensor<12x26x16xf32>) -> tensor<12x16x16xf32>
    %expanded_79 = tensor.expand_shape %73 [[0, 1], [2], [3]] output_shape [1, 12, 16, 16] : tensor<12x16x16xf32> into tensor<1x12x16x16xf32>
    %74 = fpga.mul %expanded_79, %cst : (tensor<1x12x16x16xf32>, tensor<f32>) -> tensor<1x12x16x16xf32>
    %75 = fpga.mask %74, %6 {fill = -3.40282347E+38 : f32} : (tensor<1x12x16x16xf32>, tensor<1x1x16x16xi1>) -> tensor<1x12x16x16xf32>
    %76 = fpga.softmax %75 {dimension = 3 : i64} : tensor<1x12x16x16xf32>
    %collapsed_80 = tensor.collapse_shape %76 [[0, 1], [2], [3]] : tensor<1x12x16x16xf32> into tensor<12x16x16xf32>
    %collapsed_81 = tensor.collapse_shape %71 [[0, 1], [2], [3]] : tensor<1x12x16x26xf32> into tensor<12x16x26xf32>
    %77 = fpga.batch_matmul %collapsed_80, %collapsed_81 : (tensor<12x16x16xf32>, tensor<12x16x26xf32>) -> tensor<12x16x26xf32>
    %expanded_82 = tensor.expand_shape %77 [[0, 1], [2], [3]] output_shape [1, 12, 16, 26] : tensor<12x16x26xf32> into tensor<1x12x16x26xf32>
    %78 = fpga.transpose %expanded_82 {permutation = array<i64: 0, 2, 1, 3>} : (tensor<1x12x16x26xf32>) -> tensor<1x16x12x26xf32>
    %collapsed_83 = tensor.collapse_shape %78 [[0, 1], [2, 3]] : tensor<1x16x12x26xf32> into tensor<16x312xf32>
    %79 = call @lutllm_linear_21(%collapsed_83) : (tensor<16x312xf32>) -> tensor<16x312xf32>
    %expanded_84 = tensor.expand_shape %79 [[0, 1], [2]] output_shape [1, 16, 312] : tensor<16x312xf32> into tensor<1x16x312xf32>
    %80 = fpga.add %expanded_84, %66 : (tensor<1x16x312xf32>, tensor<1x16x312xf32>) -> tensor<1x16x312xf32>
    %81 = fpga.layernorm %80, %cst_10, %cst_9 {epsilon = 9.99999996E-13 : f32} : (tensor<1x16x312xf32>, tensor<312xf32>, tensor<312xf32>) -> tensor<1x16x312xf32>
    %collapsed_85 = tensor.collapse_shape %81 [[0, 1], [2]] : tensor<1x16x312xf32> into tensor<16x312xf32>
    %82 = call @lutllm_linear_22(%collapsed_85) : (tensor<16x312xf32>) -> tensor<16x1200xf32>
    %expanded_86 = tensor.expand_shape %82 [[0, 1], [2]] output_shape [1, 16, 1200] : tensor<16x1200xf32> into tensor<1x16x1200xf32>
    %83 = fpga.gelu %expanded_86 : tensor<1x16x1200xf32>
    %collapsed_87 = tensor.collapse_shape %83 [[0, 1], [2]] : tensor<1x16x1200xf32> into tensor<16x1200xf32>
    %84 = call @lutllm_linear_23(%collapsed_87) : (tensor<16x1200xf32>) -> tensor<16x312xf32>
    %expanded_88 = tensor.expand_shape %84 [[0, 1], [2]] output_shape [1, 16, 312] : tensor<16x312xf32> into tensor<1x16x312xf32>
    %85 = fpga.add %expanded_88, %81 : (tensor<1x16x312xf32>, tensor<1x16x312xf32>) -> tensor<1x16x312xf32>
    %86 = fpga.layernorm %85, %cst_8, %cst_7 {epsilon = 9.99999996E-13 : f32} : (tensor<1x16x312xf32>, tensor<312xf32>, tensor<312xf32>) -> tensor<1x16x312xf32>
    %extracted_slice = tensor.extract_slice %86[0, 0, 0] [1, 1, 312] [1, 1, 1] : tensor<1x16x312xf32> to tensor<1x1x312xf32>
    %collapsed_89 = tensor.collapse_shape %extracted_slice [[0, 1], [2]] : tensor<1x1x312xf32> into tensor<1x312xf32>
    %87 = fpga.transpose %cst_6 {permutation = array<i64: 1, 0>} : (tensor<312x312xf32>) -> tensor<312x312xf32>
    %88 = fpga.matmul %collapsed_89, %87 : (tensor<1x312xf32>, tensor<312x312xf32>) -> tensor<1x312xf32>
    %89 = fpga.add %88, %cst_5 : (tensor<1x312xf32>, tensor<312xf32>) -> tensor<1x312xf32>
    %90 = fpga.tanh %89 : tensor<1x312xf32>
    return %90 : tensor<1x312xf32>
  }
  func.func private @lutllm_linear_0(%arg0: tensor<16x312xf32>) -> tensor<16x312xf32> {
    %cst = arith.constant dense_resource<__elided__> : tensor<312xf32>
    %0 = fpga.centroid_encode %arg0 {codebook = dense_resource<__elided__> : tensor<156x64x2xf32>} : (tensor<16x312xf32>) -> tensor<16x156xi6>
    %1 = fpga.lut_accumulate %0 {assignment = dense_resource<__elided__> : tensor<312x156xi4>, output_group = 512 : i64, products = dense_resource<__elided__> : tensor<156x1x64x16xui8>} : (tensor<16x156xi6>) -> tensor<16x312xi32>
    %2 = fpga.dequantize %1 {scale = 1.000000e-03 : f64, zero_point = 19968 : i64} : (tensor<16x312xi32>) -> tensor<16x312xf32>
    %3 = fpga.add %2, %cst : (tensor<16x312xf32>, tensor<312xf32>) -> tensor<16x312xf32>
    return %3 : tensor<16x312xf32>
  }
  func.func private @lutllm_linear_1(%arg0: tensor<16x312xf32>) -> tensor<16x312xf32> {
    %cst = arith.constant dense_resource<__elided__> : tensor<312xf32>
    %0 = fpga.centroid_encode %arg0 {codebook = dense_resource<__elided__> : tensor<156x64x2xf32>} : (tensor<16x312xf32>) -> tensor<16x156xi6>
    %1 = fpga.lut_accumulate %0 {assignment = dense_resource<__elided__> : tensor<312x156xi4>, output_group = 512 : i64, products = dense_resource<__elided__> : tensor<156x1x64x16xui8>} : (tensor<16x156xi6>) -> tensor<16x312xi32>
    %2 = fpga.dequantize %1 {scale = 1.000000e-03 : f64, zero_point = 19968 : i64} : (tensor<16x312xi32>) -> tensor<16x312xf32>
    %3 = fpga.add %2, %cst : (tensor<16x312xf32>, tensor<312xf32>) -> tensor<16x312xf32>
    return %3 : tensor<16x312xf32>
  }
  func.func private @lutllm_linear_2(%arg0: tensor<16x312xf32>) -> tensor<16x312xf32> {
    %cst = arith.constant dense_resource<__elided__> : tensor<312xf32>
    %0 = fpga.centroid_encode %arg0 {codebook = dense_resource<__elided__> : tensor<156x64x2xf32>} : (tensor<16x312xf32>) -> tensor<16x156xi6>
    %1 = fpga.lut_accumulate %0 {assignment = dense_resource<__elided__> : tensor<312x156xi4>, output_group = 512 : i64, products = dense_resource<__elided__> : tensor<156x1x64x16xui8>} : (tensor<16x156xi6>) -> tensor<16x312xi32>
    %2 = fpga.dequantize %1 {scale = 1.000000e-03 : f64, zero_point = 19968 : i64} : (tensor<16x312xi32>) -> tensor<16x312xf32>
    %3 = fpga.add %2, %cst : (tensor<16x312xf32>, tensor<312xf32>) -> tensor<16x312xf32>
    return %3 : tensor<16x312xf32>
  }
  func.func private @lutllm_linear_3(%arg0: tensor<16x312xf32>) -> tensor<16x312xf32> {
    %cst = arith.constant dense_resource<__elided__> : tensor<312xf32>
    %0 = fpga.centroid_encode %arg0 {codebook = dense_resource<__elided__> : tensor<156x64x2xf32>} : (tensor<16x312xf32>) -> tensor<16x156xi6>
    %1 = fpga.lut_accumulate %0 {assignment = dense_resource<__elided__> : tensor<312x156xi4>, output_group = 512 : i64, products = dense_resource<__elided__> : tensor<156x1x64x16xui8>} : (tensor<16x156xi6>) -> tensor<16x312xi32>
    %2 = fpga.dequantize %1 {scale = 1.000000e-03 : f64, zero_point = 19968 : i64} : (tensor<16x312xi32>) -> tensor<16x312xf32>
    %3 = fpga.add %2, %cst : (tensor<16x312xf32>, tensor<312xf32>) -> tensor<16x312xf32>
    return %3 : tensor<16x312xf32>
  }
  func.func private @lutllm_linear_4(%arg0: tensor<16x312xf32>) -> tensor<16x1200xf32> {
    %cst = arith.constant dense_resource<__elided__> : tensor<1200xf32>
    %0 = fpga.centroid_encode %arg0 {codebook = dense_resource<__elided__> : tensor<156x64x2xf32>} : (tensor<16x312xf32>) -> tensor<16x156xi6>
    %1 = fpga.lut_accumulate %0 {assignment = dense_resource<__elided__> : tensor<1200x156xi4>, output_group = 512 : i64, products = dense_resource<__elided__> : tensor<156x3x64x16xui8>} : (tensor<16x156xi6>) -> tensor<16x1200xi32>
    %2 = fpga.dequantize %1 {scale = 1.000000e-03 : f64, zero_point = 19968 : i64} : (tensor<16x1200xi32>) -> tensor<16x1200xf32>
    %3 = fpga.add %2, %cst : (tensor<16x1200xf32>, tensor<1200xf32>) -> tensor<16x1200xf32>
    return %3 : tensor<16x1200xf32>
  }
  func.func private @lutllm_linear_5(%arg0: tensor<16x1200xf32>) -> tensor<16x312xf32> {
    %cst = arith.constant dense_resource<__elided__> : tensor<312xf32>
    %0 = fpga.centroid_encode %arg0 {codebook = dense_resource<__elided__> : tensor<600x64x2xf32>} : (tensor<16x1200xf32>) -> tensor<16x600xi6>
    %1 = fpga.lut_accumulate %0 {assignment = dense_resource<__elided__> : tensor<312x600xi4>, output_group = 512 : i64, products = dense_resource<__elided__> : tensor<600x1x64x16xui8>} : (tensor<16x600xi6>) -> tensor<16x312xi32>
    %2 = fpga.dequantize %1 {scale = 1.000000e-03 : f64, zero_point = 76800 : i64} : (tensor<16x312xi32>) -> tensor<16x312xf32>
    %3 = fpga.add %2, %cst : (tensor<16x312xf32>, tensor<312xf32>) -> tensor<16x312xf32>
    return %3 : tensor<16x312xf32>
  }
  func.func private @lutllm_linear_6(%arg0: tensor<16x312xf32>) -> tensor<16x312xf32> {
    %cst = arith.constant dense_resource<__elided__> : tensor<312xf32>
    %0 = fpga.centroid_encode %arg0 {codebook = dense_resource<__elided__> : tensor<156x64x2xf32>} : (tensor<16x312xf32>) -> tensor<16x156xi6>
    %1 = fpga.lut_accumulate %0 {assignment = dense_resource<__elided__> : tensor<312x156xi4>, output_group = 512 : i64, products = dense_resource<__elided__> : tensor<156x1x64x16xui8>} : (tensor<16x156xi6>) -> tensor<16x312xi32>
    %2 = fpga.dequantize %1 {scale = 1.000000e-03 : f64, zero_point = 19968 : i64} : (tensor<16x312xi32>) -> tensor<16x312xf32>
    %3 = fpga.add %2, %cst : (tensor<16x312xf32>, tensor<312xf32>) -> tensor<16x312xf32>
    return %3 : tensor<16x312xf32>
  }
  func.func private @lutllm_linear_7(%arg0: tensor<16x312xf32>) -> tensor<16x312xf32> {
    %cst = arith.constant dense_resource<__elided__> : tensor<312xf32>
    %0 = fpga.centroid_encode %arg0 {codebook = dense_resource<__elided__> : tensor<156x64x2xf32>} : (tensor<16x312xf32>) -> tensor<16x156xi6>
    %1 = fpga.lut_accumulate %0 {assignment = dense_resource<__elided__> : tensor<312x156xi4>, output_group = 512 : i64, products = dense_resource<__elided__> : tensor<156x1x64x16xui8>} : (tensor<16x156xi6>) -> tensor<16x312xi32>
    %2 = fpga.dequantize %1 {scale = 1.000000e-03 : f64, zero_point = 19968 : i64} : (tensor<16x312xi32>) -> tensor<16x312xf32>
    %3 = fpga.add %2, %cst : (tensor<16x312xf32>, tensor<312xf32>) -> tensor<16x312xf32>
    return %3 : tensor<16x312xf32>
  }
  func.func private @lutllm_linear_8(%arg0: tensor<16x312xf32>) -> tensor<16x312xf32> {
    %cst = arith.constant dense_resource<__elided__> : tensor<312xf32>
    %0 = fpga.centroid_encode %arg0 {codebook = dense_resource<__elided__> : tensor<156x64x2xf32>} : (tensor<16x312xf32>) -> tensor<16x156xi6>
    %1 = fpga.lut_accumulate %0 {assignment = dense_resource<__elided__> : tensor<312x156xi4>, output_group = 512 : i64, products = dense_resource<__elided__> : tensor<156x1x64x16xui8>} : (tensor<16x156xi6>) -> tensor<16x312xi32>
    %2 = fpga.dequantize %1 {scale = 1.000000e-03 : f64, zero_point = 19968 : i64} : (tensor<16x312xi32>) -> tensor<16x312xf32>
    %3 = fpga.add %2, %cst : (tensor<16x312xf32>, tensor<312xf32>) -> tensor<16x312xf32>
    return %3 : tensor<16x312xf32>
  }
  func.func private @lutllm_linear_9(%arg0: tensor<16x312xf32>) -> tensor<16x312xf32> {
    %cst = arith.constant dense_resource<__elided__> : tensor<312xf32>
    %0 = fpga.centroid_encode %arg0 {codebook = dense_resource<__elided__> : tensor<156x64x2xf32>} : (tensor<16x312xf32>) -> tensor<16x156xi6>
    %1 = fpga.lut_accumulate %0 {assignment = dense_resource<__elided__> : tensor<312x156xi4>, output_group = 512 : i64, products = dense_resource<__elided__> : tensor<156x1x64x16xui8>} : (tensor<16x156xi6>) -> tensor<16x312xi32>
    %2 = fpga.dequantize %1 {scale = 1.000000e-03 : f64, zero_point = 19968 : i64} : (tensor<16x312xi32>) -> tensor<16x312xf32>
    %3 = fpga.add %2, %cst : (tensor<16x312xf32>, tensor<312xf32>) -> tensor<16x312xf32>
    return %3 : tensor<16x312xf32>
  }
  func.func private @lutllm_linear_10(%arg0: tensor<16x312xf32>) -> tensor<16x1200xf32> {
    %cst = arith.constant dense_resource<__elided__> : tensor<1200xf32>
    %0 = fpga.centroid_encode %arg0 {codebook = dense_resource<__elided__> : tensor<156x64x2xf32>} : (tensor<16x312xf32>) -> tensor<16x156xi6>
    %1 = fpga.lut_accumulate %0 {assignment = dense_resource<__elided__> : tensor<1200x156xi4>, output_group = 512 : i64, products = dense_resource<__elided__> : tensor<156x3x64x16xui8>} : (tensor<16x156xi6>) -> tensor<16x1200xi32>
    %2 = fpga.dequantize %1 {scale = 1.000000e-03 : f64, zero_point = 19968 : i64} : (tensor<16x1200xi32>) -> tensor<16x1200xf32>
    %3 = fpga.add %2, %cst : (tensor<16x1200xf32>, tensor<1200xf32>) -> tensor<16x1200xf32>
    return %3 : tensor<16x1200xf32>
  }
  func.func private @lutllm_linear_11(%arg0: tensor<16x1200xf32>) -> tensor<16x312xf32> {
    %cst = arith.constant dense_resource<__elided__> : tensor<312xf32>
    %0 = fpga.centroid_encode %arg0 {codebook = dense_resource<__elided__> : tensor<600x64x2xf32>} : (tensor<16x1200xf32>) -> tensor<16x600xi6>
    %1 = fpga.lut_accumulate %0 {assignment = dense_resource<__elided__> : tensor<312x600xi4>, output_group = 512 : i64, products = dense_resource<__elided__> : tensor<600x1x64x16xui8>} : (tensor<16x600xi6>) -> tensor<16x312xi32>
    %2 = fpga.dequantize %1 {scale = 1.000000e-03 : f64, zero_point = 76800 : i64} : (tensor<16x312xi32>) -> tensor<16x312xf32>
    %3 = fpga.add %2, %cst : (tensor<16x312xf32>, tensor<312xf32>) -> tensor<16x312xf32>
    return %3 : tensor<16x312xf32>
  }
  func.func private @lutllm_linear_12(%arg0: tensor<16x312xf32>) -> tensor<16x312xf32> {
    %cst = arith.constant dense_resource<__elided__> : tensor<312xf32>
    %0 = fpga.centroid_encode %arg0 {codebook = dense_resource<__elided__> : tensor<156x64x2xf32>} : (tensor<16x312xf32>) -> tensor<16x156xi6>
    %1 = fpga.lut_accumulate %0 {assignment = dense_resource<__elided__> : tensor<312x156xi4>, output_group = 512 : i64, products = dense_resource<__elided__> : tensor<156x1x64x16xui8>} : (tensor<16x156xi6>) -> tensor<16x312xi32>
    %2 = fpga.dequantize %1 {scale = 1.000000e-03 : f64, zero_point = 19968 : i64} : (tensor<16x312xi32>) -> tensor<16x312xf32>
    %3 = fpga.add %2, %cst : (tensor<16x312xf32>, tensor<312xf32>) -> tensor<16x312xf32>
    return %3 : tensor<16x312xf32>
  }
  func.func private @lutllm_linear_13(%arg0: tensor<16x312xf32>) -> tensor<16x312xf32> {
    %cst = arith.constant dense_resource<__elided__> : tensor<312xf32>
    %0 = fpga.centroid_encode %arg0 {codebook = dense_resource<__elided__> : tensor<156x64x2xf32>} : (tensor<16x312xf32>) -> tensor<16x156xi6>
    %1 = fpga.lut_accumulate %0 {assignment = dense_resource<__elided__> : tensor<312x156xi4>, output_group = 512 : i64, products = dense_resource<__elided__> : tensor<156x1x64x16xui8>} : (tensor<16x156xi6>) -> tensor<16x312xi32>
    %2 = fpga.dequantize %1 {scale = 1.000000e-03 : f64, zero_point = 19968 : i64} : (tensor<16x312xi32>) -> tensor<16x312xf32>
    %3 = fpga.add %2, %cst : (tensor<16x312xf32>, tensor<312xf32>) -> tensor<16x312xf32>
    return %3 : tensor<16x312xf32>
  }
  func.func private @lutllm_linear_14(%arg0: tensor<16x312xf32>) -> tensor<16x312xf32> {
    %cst = arith.constant dense_resource<__elided__> : tensor<312xf32>
    %0 = fpga.centroid_encode %arg0 {codebook = dense_resource<__elided__> : tensor<156x64x2xf32>} : (tensor<16x312xf32>) -> tensor<16x156xi6>
    %1 = fpga.lut_accumulate %0 {assignment = dense_resource<__elided__> : tensor<312x156xi4>, output_group = 512 : i64, products = dense_resource<__elided__> : tensor<156x1x64x16xui8>} : (tensor<16x156xi6>) -> tensor<16x312xi32>
    %2 = fpga.dequantize %1 {scale = 1.000000e-03 : f64, zero_point = 19968 : i64} : (tensor<16x312xi32>) -> tensor<16x312xf32>
    %3 = fpga.add %2, %cst : (tensor<16x312xf32>, tensor<312xf32>) -> tensor<16x312xf32>
    return %3 : tensor<16x312xf32>
  }
  func.func private @lutllm_linear_15(%arg0: tensor<16x312xf32>) -> tensor<16x312xf32> {
    %cst = arith.constant dense_resource<__elided__> : tensor<312xf32>
    %0 = fpga.centroid_encode %arg0 {codebook = dense_resource<__elided__> : tensor<156x64x2xf32>} : (tensor<16x312xf32>) -> tensor<16x156xi6>
    %1 = fpga.lut_accumulate %0 {assignment = dense_resource<__elided__> : tensor<312x156xi4>, output_group = 512 : i64, products = dense_resource<__elided__> : tensor<156x1x64x16xui8>} : (tensor<16x156xi6>) -> tensor<16x312xi32>
    %2 = fpga.dequantize %1 {scale = 1.000000e-03 : f64, zero_point = 19968 : i64} : (tensor<16x312xi32>) -> tensor<16x312xf32>
    %3 = fpga.add %2, %cst : (tensor<16x312xf32>, tensor<312xf32>) -> tensor<16x312xf32>
    return %3 : tensor<16x312xf32>
  }
  func.func private @lutllm_linear_16(%arg0: tensor<16x312xf32>) -> tensor<16x1200xf32> {
    %cst = arith.constant dense_resource<__elided__> : tensor<1200xf32>
    %0 = fpga.centroid_encode %arg0 {codebook = dense_resource<__elided__> : tensor<156x64x2xf32>} : (tensor<16x312xf32>) -> tensor<16x156xi6>
    %1 = fpga.lut_accumulate %0 {assignment = dense_resource<__elided__> : tensor<1200x156xi4>, output_group = 512 : i64, products = dense_resource<__elided__> : tensor<156x3x64x16xui8>} : (tensor<16x156xi6>) -> tensor<16x1200xi32>
    %2 = fpga.dequantize %1 {scale = 1.000000e-03 : f64, zero_point = 19968 : i64} : (tensor<16x1200xi32>) -> tensor<16x1200xf32>
    %3 = fpga.add %2, %cst : (tensor<16x1200xf32>, tensor<1200xf32>) -> tensor<16x1200xf32>
    return %3 : tensor<16x1200xf32>
  }
  func.func private @lutllm_linear_17(%arg0: tensor<16x1200xf32>) -> tensor<16x312xf32> {
    %cst = arith.constant dense_resource<__elided__> : tensor<312xf32>
    %0 = fpga.centroid_encode %arg0 {codebook = dense_resource<__elided__> : tensor<600x64x2xf32>} : (tensor<16x1200xf32>) -> tensor<16x600xi6>
    %1 = fpga.lut_accumulate %0 {assignment = dense_resource<__elided__> : tensor<312x600xi4>, output_group = 512 : i64, products = dense_resource<__elided__> : tensor<600x1x64x16xui8>} : (tensor<16x600xi6>) -> tensor<16x312xi32>
    %2 = fpga.dequantize %1 {scale = 1.000000e-03 : f64, zero_point = 76800 : i64} : (tensor<16x312xi32>) -> tensor<16x312xf32>
    %3 = fpga.add %2, %cst : (tensor<16x312xf32>, tensor<312xf32>) -> tensor<16x312xf32>
    return %3 : tensor<16x312xf32>
  }
  func.func private @lutllm_linear_18(%arg0: tensor<16x312xf32>) -> tensor<16x312xf32> {
    %cst = arith.constant dense_resource<__elided__> : tensor<312xf32>
    %0 = fpga.centroid_encode %arg0 {codebook = dense_resource<__elided__> : tensor<156x64x2xf32>} : (tensor<16x312xf32>) -> tensor<16x156xi6>
    %1 = fpga.lut_accumulate %0 {assignment = dense_resource<__elided__> : tensor<312x156xi4>, output_group = 512 : i64, products = dense_resource<__elided__> : tensor<156x1x64x16xui8>} : (tensor<16x156xi6>) -> tensor<16x312xi32>
    %2 = fpga.dequantize %1 {scale = 1.000000e-03 : f64, zero_point = 19968 : i64} : (tensor<16x312xi32>) -> tensor<16x312xf32>
    %3 = fpga.add %2, %cst : (tensor<16x312xf32>, tensor<312xf32>) -> tensor<16x312xf32>
    return %3 : tensor<16x312xf32>
  }
  func.func private @lutllm_linear_19(%arg0: tensor<16x312xf32>) -> tensor<16x312xf32> {
    %cst = arith.constant dense_resource<__elided__> : tensor<312xf32>
    %0 = fpga.centroid_encode %arg0 {codebook = dense_resource<__elided__> : tensor<156x64x2xf32>} : (tensor<16x312xf32>) -> tensor<16x156xi6>
    %1 = fpga.lut_accumulate %0 {assignment = dense_resource<__elided__> : tensor<312x156xi4>, output_group = 512 : i64, products = dense_resource<__elided__> : tensor<156x1x64x16xui8>} : (tensor<16x156xi6>) -> tensor<16x312xi32>
    %2 = fpga.dequantize %1 {scale = 1.000000e-03 : f64, zero_point = 19968 : i64} : (tensor<16x312xi32>) -> tensor<16x312xf32>
    %3 = fpga.add %2, %cst : (tensor<16x312xf32>, tensor<312xf32>) -> tensor<16x312xf32>
    return %3 : tensor<16x312xf32>
  }
  func.func private @lutllm_linear_20(%arg0: tensor<16x312xf32>) -> tensor<16x312xf32> {
    %cst = arith.constant dense_resource<__elided__> : tensor<312xf32>
    %0 = fpga.centroid_encode %arg0 {codebook = dense_resource<__elided__> : tensor<156x64x2xf32>} : (tensor<16x312xf32>) -> tensor<16x156xi6>
    %1 = fpga.lut_accumulate %0 {assignment = dense_resource<__elided__> : tensor<312x156xi4>, output_group = 512 : i64, products = dense_resource<__elided__> : tensor<156x1x64x16xui8>} : (tensor<16x156xi6>) -> tensor<16x312xi32>
    %2 = fpga.dequantize %1 {scale = 1.000000e-03 : f64, zero_point = 19968 : i64} : (tensor<16x312xi32>) -> tensor<16x312xf32>
    %3 = fpga.add %2, %cst : (tensor<16x312xf32>, tensor<312xf32>) -> tensor<16x312xf32>
    return %3 : tensor<16x312xf32>
  }
  func.func private @lutllm_linear_21(%arg0: tensor<16x312xf32>) -> tensor<16x312xf32> {
    %cst = arith.constant dense_resource<__elided__> : tensor<312xf32>
    %0 = fpga.centroid_encode %arg0 {codebook = dense_resource<__elided__> : tensor<156x64x2xf32>} : (tensor<16x312xf32>) -> tensor<16x156xi6>
    %1 = fpga.lut_accumulate %0 {assignment = dense_resource<__elided__> : tensor<312x156xi4>, output_group = 512 : i64, products = dense_resource<__elided__> : tensor<156x1x64x16xui8>} : (tensor<16x156xi6>) -> tensor<16x312xi32>
    %2 = fpga.dequantize %1 {scale = 1.000000e-03 : f64, zero_point = 19968 : i64} : (tensor<16x312xi32>) -> tensor<16x312xf32>
    %3 = fpga.add %2, %cst : (tensor<16x312xf32>, tensor<312xf32>) -> tensor<16x312xf32>
    return %3 : tensor<16x312xf32>
  }
  func.func private @lutllm_linear_22(%arg0: tensor<16x312xf32>) -> tensor<16x1200xf32> {
    %cst = arith.constant dense_resource<__elided__> : tensor<1200xf32>
    %0 = fpga.centroid_encode %arg0 {codebook = dense_resource<__elided__> : tensor<156x64x2xf32>} : (tensor<16x312xf32>) -> tensor<16x156xi6>
    %1 = fpga.lut_accumulate %0 {assignment = dense_resource<__elided__> : tensor<1200x156xi4>, output_group = 512 : i64, products = dense_resource<__elided__> : tensor<156x3x64x16xui8>} : (tensor<16x156xi6>) -> tensor<16x1200xi32>
    %2 = fpga.dequantize %1 {scale = 1.000000e-03 : f64, zero_point = 19968 : i64} : (tensor<16x1200xi32>) -> tensor<16x1200xf32>
    %3 = fpga.add %2, %cst : (tensor<16x1200xf32>, tensor<1200xf32>) -> tensor<16x1200xf32>
    return %3 : tensor<16x1200xf32>
  }
  func.func private @lutllm_linear_23(%arg0: tensor<16x1200xf32>) -> tensor<16x312xf32> {
    %cst = arith.constant dense_resource<__elided__> : tensor<312xf32>
    %0 = fpga.centroid_encode %arg0 {codebook = dense_resource<__elided__> : tensor<600x64x2xf32>} : (tensor<16x1200xf32>) -> tensor<16x600xi6>
    %1 = fpga.lut_accumulate %0 {assignment = dense_resource<__elided__> : tensor<312x600xi4>, output_group = 512 : i64, products = dense_resource<__elided__> : tensor<600x1x64x16xui8>} : (tensor<16x600xi6>) -> tensor<16x312xi32>
    %2 = fpga.dequantize %1 {scale = 1.000000e-03 : f64, zero_point = 76800 : i64} : (tensor<16x312xi32>) -> tensor<16x312xf32>
    %3 = fpga.add %2, %cst : (tensor<16x312xf32>, tensor<312xf32>) -> tensor<16x312xf32>
    return %3 : tensor<16x312xf32>
  }
}

{-#

#-}

