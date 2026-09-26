// PASS: --lower-seq-to-sv --canonicalize   (seq.compreg -> sv registers and always blocks)
module {
  hw.module @layer_encoder(in %clk : i1, in %addr : i16, out y : i3) {
    %c1_i2 = hw.constant 1 : i2
    %c-2_i2 = hw.constant -2 : i2
    %false = hw.constant false
    %c0_i2 = hw.constant 0 : i2
    %true = hw.constant true
    %c3_i3 = hw.constant 3 : i3
    %c-4_i3 = hw.constant -4 : i3
    %c2_i3 = hw.constant 2 : i3
    %c1_i3 = hw.constant 1 : i3
    %c-1_i3 = hw.constant -1 : i3
    %c0_i3 = hw.constant 0 : i3
    %c-2_i3 = hw.constant -2 : i3
    %c-3_i3 = hw.constant -3 : i3
    %a = sv.reg sym @a : !hw.inout<i16> 
    %0 = sv.read_inout %a : !hw.inout<i16>
    sv.alwaysff(posedge %clk) {
      sv.passign %a, %addr : i16
    }
    %1 = comb.extract %0 from 10 : (i16) -> i1
    %2 = comb.extract %0 from 11 : (i16) -> i1
    %3 = comb.or %2, %1 : i1
    %4 = comb.extract %0 from 12 : (i16) -> i1
    %5 = comb.and %4, %3 : i1
    %6 = comb.extract %0 from 8 : (i16) -> i1
    %7 = comb.extract %0 from 0 : (i16) -> i1
    %8 = comb.and %7, %6 : i1
    %9 = comb.extract %0 from 9 : (i16) -> i1
    %10 = comb.and %9, %8 : i1
    %11 = comb.mux %10, %c-3_i3, %c-2_i3 : i3
    %12 = comb.extract %0 from 1 : (i16) -> i1
    %13 = comb.and %12, %10 : i1
    %14 = comb.extract %0 from 10 : (i16) -> i1
    %15 = comb.or %14, %13 : i1
    %16 = comb.extract %0 from 2 : (i16) -> i1
    %17 = comb.mux %16, %15, %1 : i1
    %18 = comb.extract %0 from 11 : (i16) -> i1
    %19 = comb.or %18, %17 : i1
    %20 = comb.extract %0 from 3 : (i16) -> i1
    %21 = comb.mux %20, %19, %3 : i1
    %22 = comb.extract %0 from 12 : (i16) -> i1
    %23 = comb.and %22, %21 : i1
    %24 = comb.extract %0 from 4 : (i16) -> i1
    %25 = comb.mux %24, %23, %5 : i1
    %26 = comb.extract %0 from 13 : (i16) -> i1
    %27 = comb.and %26, %25 : i1
    %28 = comb.mux %27, %c-3_i3, %c-2_i3 : i3
    %29 = comb.extract %0 from 0 : (i16) -> i1
    %30 = comb.extract %0 from 1 : (i16) -> i1
    %31 = comb.and %30, %29 : i1
    %32 = comb.extract %0 from 2 : (i16) -> i1
    %33 = comb.or %32, %31 : i1
    %34 = comb.mux %33, %c0_i3, %c-2_i3 : i3
    %35 = comb.extract %0 from 3 : (i16) -> i1
    %36 = comb.or %35, %33 : i1
    %37 = comb.mux %36, %c0_i3, %c-2_i3 : i3
    %38 = comb.extract %0 from 4 : (i16) -> i1
    %39 = comb.or %38, %36 : i1
    %40 = comb.mux %39, %c0_i3, %c-2_i3 : i3
    %41 = comb.extract %0 from 9 : (i16) -> i1
    %42 = comb.extract %0 from 1 : (i16) -> i1
    %43 = comb.or %42, %41, %8 : i1
    %44 = comb.extract %0 from 10 : (i16) -> i1
    %45 = comb.or %44, %43 : i1
    %46 = comb.mux %45, %c-3_i3, %c-2_i3 : i3
    %47 = comb.extract %0 from 8 : (i16) -> i1
    %48 = comb.extract %0 from 0 : (i16) -> i1
    %49 = comb.xor %47, %true : i1
    %50 = comb.or %48, %49 : i1
    %51 = comb.extract %0 from 9 : (i16) -> i1
    %52 = comb.xor %50, %true : i1
    %53 = comb.or %51, %52 : i1
    %54 = comb.mux %53, %c-3_i3, %c0_i3 : i3
    %55 = comb.extract %0 from 9 : (i16) -> i1
    %56 = comb.xor %55, %true : i1
    %57 = comb.or %56, %50 : i1
    %58 = comb.mux %57, %c0_i3, %c-3_i3 : i3
    %59 = comb.extract %0 from 1 : (i16) -> i1
    %60 = comb.mux %59, %58, %54 : i3
    %61 = comb.extract %0 from 10 : (i16) -> i1
    %62 = comb.mux %61, %c-3_i3, %60 : i3
    %63 = comb.extract %0 from 2 : (i16) -> i1
    %64 = comb.mux %63, %62, %46 : i3
    %65 = comb.extract %0 from 11 : (i16) -> i1
    %66 = comb.mux %65, %c-3_i3, %64 : i3
    %67 = comb.extract %0 from 9 : (i16) -> i1
    %68 = comb.and %67, %47 : i1
    %69 = comb.extract %0 from 1 : (i16) -> i1
    %70 = comb.mux %69, %68, %53 : i1
    %71 = comb.extract %0 from 10 : (i16) -> i1
    %72 = comb.and %71, %70 : i1
    %73 = comb.extract %0 from 10 : (i16) -> i1
    %74 = comb.and %73, %68 : i1
    %75 = comb.extract %0 from 2 : (i16) -> i1
    %76 = comb.mux %75, %74, %72 : i1
    %77 = comb.extract %0 from 11 : (i16) -> i1
    %78 = comb.or %77, %76 : i1
    %79 = comb.mux %78, %c-3_i3, %c0_i3 : i3
    %80 = comb.extract %0 from 3 : (i16) -> i1
    %81 = comb.mux %80, %79, %66 : i3
    %82 = comb.extract %0 from 12 : (i16) -> i1
    %83 = comb.mux %82, %81, %37 : i3
    %84 = comb.extract %0 from 11 : (i16) -> i1
    %85 = comb.or %84, %74 : i1
    %86 = comb.mux %85, %c-3_i3, %c0_i3 : i3
    %87 = comb.extract %0 from 1 : (i16) -> i1
    %88 = comb.extract %0 from 10 : (i16) -> i1
    %89 = comb.xor %88, %true : i1
    %90 = comb.extract %0 from 2 : (i16) -> i1
    %91 = comb.or %90, %89, %87, %57 : i1
    %92 = comb.mux %91, %c0_i3, %c-3_i3 : i3
    %93 = comb.extract %0 from 1 : (i16) -> i1
    %94 = comb.xor %93, %true : i1
    %95 = comb.extract %0 from 10 : (i16) -> i1
    %96 = comb.or %95, %94, %53 : i1
    %97 = comb.mux %96, %c-3_i3, %c0_i3 : i3
    %98 = comb.extract %0 from 8 : (i16) -> i1
    %99 = comb.replicate %98 : (i1) -> i3
    %100 = comb.extract %0 from 0 : (i16) -> i1
    %101 = comb.mux %100, %99, %c0_i3 : i3
    %102 = comb.extract %0 from 9 : (i16) -> i1
    %103 = comb.and %102, %100 : i1
    %104 = comb.mux %103, %99, %c0_i3 : i3
    %105 = comb.extract %0 from 1 : (i16) -> i1
    %106 = comb.mux %105, %104, %58 : i3
    %107 = comb.extract %0 from 1 : (i16) -> i1
    %108 = comb.concat %true, %107, %true : i1, i1, i1
    %109 = comb.extract %0 from 10 : (i16) -> i1
    %110 = comb.mux %109, %108, %106 : i3
    %111 = comb.extract %0 from 2 : (i16) -> i1
    %112 = comb.mux %111, %110, %97 : i3
    %113 = comb.extract %0 from 11 : (i16) -> i1
    %114 = comb.mux %113, %112, %92 : i3
    %115 = comb.extract %0 from 3 : (i16) -> i1
    %116 = comb.mux %115, %114, %86 : i3
    %117 = comb.extract %0 from 12 : (i16) -> i1
    %118 = comb.mux %117, %116, %c0_i3 : i3
    %119 = comb.extract %0 from 4 : (i16) -> i1
    %120 = comb.mux %119, %118, %83 : i3
    %121 = comb.extract %0 from 13 : (i16) -> i1
    %122 = comb.mux %121, %120, %40 : i3
    %123 = comb.extract %0 from 5 : (i16) -> i1
    %124 = comb.mux %123, %122, %28 : i3
    %125 = comb.extract %0 from 2 : (i16) -> i1
    %126 = comb.mux %125, %108, %c-3_i3 : i3
    %127 = comb.extract %0 from 8 : (i16) -> i1
    %128 = comb.xor %127, %true : i1
    %129 = comb.concat %true, %128, %true : i1, i1, i1
    %130 = comb.extract %0 from 0 : (i16) -> i1
    %131 = comb.mux %130, %129, %c-3_i3 : i3
    %132 = comb.extract %0 from 9 : (i16) -> i1
    %133 = comb.mux %132, %131, %c-1_i3 : i3
    %134 = comb.extract %0 from 1 : (i16) -> i1
    %135 = comb.mux %134, %133, %c-3_i3 : i3
    %136 = comb.extract %0 from 10 : (i16) -> i1
    %137 = comb.mux %136, %135, %108 : i3
    %138 = comb.extract %0 from 2 : (i16) -> i1
    %139 = comb.mux %138, %137, %c-3_i3 : i3
    %140 = comb.extract %0 from 11 : (i16) -> i1
    %141 = comb.mux %140, %139, %126 : i3
    %142 = comb.extract %0 from 3 : (i16) -> i1
    %143 = comb.extract %0 from 12 : (i16) -> i1
    %144 = comb.xor %142, %true : i1
    %145 = comb.extract %0 from 4 : (i16) -> i1
    %146 = comb.xor %145, %true : i1
    %147 = comb.extract %0 from 13 : (i16) -> i1
    %148 = comb.extract %0 from 5 : (i16) -> i1
    %149 = comb.xor %148, %true : i1
    %150 = comb.or %149, %147, %146, %143, %144 : i1
    %151 = comb.mux %150, %c-3_i3, %141 : i3
    %152 = comb.extract %0 from 14 : (i16) -> i1
    %153 = comb.mux %152, %151, %124 : i3
    %154 = comb.extract %0 from 9 : (i16) -> i1
    %155 = comb.mux %154, %c-1_i3, %101 : i3
    %156 = comb.extract %0 from 1 : (i16) -> i1
    %157 = comb.mux %156, %155, %104 : i3
    %158 = comb.extract %0 from 10 : (i16) -> i1
    %159 = comb.extract %0 from 2 : (i16) -> i1
    %160 = comb.and %159, %158 : i1
    %161 = comb.mux %160, %157, %c0_i3 : i3
    %162 = comb.extract %0 from 11 : (i16) -> i1
    %163 = comb.and %162, %160 : i1
    %164 = comb.mux %163, %157, %c0_i3 : i3
    %165 = comb.extract %0 from 10 : (i16) -> i1
    %166 = comb.extract %0 from 2 : (i16) -> i1
    %167 = comb.or %166, %165 : i1
    %168 = comb.mux %167, %c-1_i3, %157 : i3
    %169 = comb.extract %0 from 11 : (i16) -> i1
    %170 = comb.mux %169, %168, %161 : i3
    %171 = comb.extract %0 from 3 : (i16) -> i1
    %172 = comb.mux %171, %170, %164 : i3
    %173 = comb.extract %0 from 12 : (i16) -> i1
    %174 = comb.extract %0 from 4 : (i16) -> i1
    %175 = comb.and %174, %173 : i1
    %176 = comb.mux %175, %172, %c0_i3 : i3
    %177 = comb.extract %0 from 1 : (i16) -> i1
    %178 = comb.and %177, %103 : i1
    %179 = comb.mux %178, %99, %c0_i3 : i3
    %180 = comb.extract %0 from 10 : (i16) -> i1
    %181 = comb.and %180, %178 : i1
    %182 = comb.mux %181, %99, %c0_i3 : i3
    %183 = comb.extract %0 from 1 : (i16) -> i1
    %184 = comb.or %183, %154 : i1
    %185 = comb.mux %184, %c-1_i3, %101 : i3
    %186 = comb.extract %0 from 10 : (i16) -> i1
    %187 = comb.mux %186, %185, %179 : i3
    %188 = comb.extract %0 from 2 : (i16) -> i1
    %189 = comb.mux %188, %187, %182 : i3
    %190 = comb.extract %0 from 11 : (i16) -> i1
    %191 = comb.extract %0 from 3 : (i16) -> i1
    %192 = comb.and %191, %190 : i1
    %193 = comb.mux %192, %189, %c0_i3 : i3
    %194 = comb.extract %0 from 10 : (i16) -> i1
    %195 = comb.extract %0 from 2 : (i16) -> i1
    %196 = comb.or %195, %194, %184 : i1
    %197 = comb.mux %196, %c-1_i3, %101 : i3
    %198 = comb.extract %0 from 11 : (i16) -> i1
    %199 = comb.mux %198, %197, %189 : i3
    %200 = comb.extract %0 from 11 : (i16) -> i1
    %201 = comb.or %200, %196 : i1
    %202 = comb.mux %201, %c-1_i3, %101 : i3
    %203 = comb.extract %0 from 3 : (i16) -> i1
    %204 = comb.mux %203, %202, %199 : i3
    %205 = comb.extract %0 from 12 : (i16) -> i1
    %206 = comb.mux %205, %204, %193 : i3
    %207 = comb.extract %0 from 0 : (i16) -> i1
    %208 = comb.replicate %207 : (i1) -> i3
    %209 = comb.extract %0 from 9 : (i16) -> i1
    %210 = comb.mux %209, %208, %101 : i3
    %211 = comb.extract %0 from 1 : (i16) -> i1
    %212 = comb.mux %211, %210, %c0_i3 : i3
    %213 = comb.extract %0 from 1 : (i16) -> i1
    %214 = comb.mux %213, %208, %c0_i3 : i3
    %215 = comb.extract %0 from 10 : (i16) -> i1
    %216 = comb.mux %215, %214, %212 : i3
    %217 = comb.extract %0 from 2 : (i16) -> i1
    %218 = comb.mux %217, %c-1_i3, %216 : i3
    %219 = comb.extract %0 from 11 : (i16) -> i1
    %220 = comb.mux %219, %197, %218 : i3
    %221 = comb.extract %0 from 3 : (i16) -> i1
    %222 = comb.extract %0 from 12 : (i16) -> i1
    %223 = comb.or %222, %221 : i1
    %224 = comb.mux %223, %c-1_i3, %220 : i3
    %225 = comb.extract %0 from 4 : (i16) -> i1
    %226 = comb.mux %225, %224, %206 : i3
    %227 = comb.extract %0 from 13 : (i16) -> i1
    %228 = comb.mux %227, %226, %176 : i3
    %229 = comb.extract %0 from 11 : (i16) -> i1
    %230 = comb.extract %0 from 3 : (i16) -> i1
    %231 = comb.or %230, %229, %167 : i1
    %232 = comb.mux %231, %c-1_i3, %157 : i3
    %233 = comb.extract %0 from 12 : (i16) -> i1
    %234 = comb.mux %233, %232, %172 : i3
    %235 = comb.extract %0 from 12 : (i16) -> i1
    %236 = comb.or %235, %231 : i1
    %237 = comb.mux %236, %c-1_i3, %157 : i3
    %238 = comb.extract %0 from 4 : (i16) -> i1
    %239 = comb.mux %238, %237, %234 : i3
    %240 = comb.extract %0 from 13 : (i16) -> i1
    %241 = comb.mux %240, %c-1_i3, %239 : i3
    %242 = comb.extract %0 from 5 : (i16) -> i1
    %243 = comb.mux %242, %241, %228 : i3
    %244 = comb.extract %0 from 9 : (i16) -> i1
    %245 = comb.xor %130, %true : i1
    %246 = comb.or %244, %245 : i1
    %247 = comb.mux %246, %c-3_i3, %129 : i3
    %248 = comb.extract %0 from 1 : (i16) -> i1
    %249 = comb.mux %248, %133, %247 : i3
    %250 = comb.extract %0 from 10 : (i16) -> i1
    %251 = comb.mux %250, %c-3_i3, %249 : i3
    %252 = comb.extract %0 from 10 : (i16) -> i1
    %253 = comb.mux %252, %249, %c-1_i3 : i3
    %254 = comb.extract %0 from 2 : (i16) -> i1
    %255 = comb.mux %254, %253, %251 : i3
    %256 = comb.extract %0 from 11 : (i16) -> i1
    %257 = comb.mux %256, %c-3_i3, %255 : i3
    %258 = comb.extract %0 from 11 : (i16) -> i1
    %259 = comb.mux %258, %255, %c-1_i3 : i3
    %260 = comb.extract %0 from 3 : (i16) -> i1
    %261 = comb.mux %260, %259, %257 : i3
    %262 = comb.extract %0 from 12 : (i16) -> i1
    %263 = comb.extract %0 from 4 : (i16) -> i1
    %264 = comb.xor %262, %true : i1
    %265 = comb.or %263, %264 : i1
    %266 = comb.mux %265, %c-1_i3, %261 : i3
    %267 = comb.extract %0 from 12 : (i16) -> i1
    %268 = comb.extract %0 from 4 : (i16) -> i1
    %269 = comb.xor %268, %true : i1
    %270 = comb.or %269, %267 : i1
    %271 = comb.mux %270, %c-3_i3, %261 : i3
    %272 = comb.extract %0 from 13 : (i16) -> i1
    %273 = comb.mux %272, %271, %266 : i3
    %274 = comb.extract %0 from 13 : (i16) -> i1
    %275 = comb.xor %274, %true : i1
    %276 = comb.or %275, %265 : i1
    %277 = comb.mux %276, %c-1_i3, %261 : i3
    %278 = comb.extract %0 from 5 : (i16) -> i1
    %279 = comb.mux %278, %277, %273 : i3
    %280 = comb.extract %0 from 14 : (i16) -> i1
    %281 = comb.mux %280, %279, %243 : i3
    %282 = comb.extract %0 from 6 : (i16) -> i1
    %283 = comb.mux %282, %281, %153 : i3
    %284 = comb.extract %0 from 8 : (i16) -> i1
    %285 = comb.extract %0 from 0 : (i16) -> i1
    %286 = comb.and %285, %284 : i1
    %287 = comb.extract %0 from 9 : (i16) -> i1
    %288 = comb.extract %0 from 1 : (i16) -> i1
    %289 = comb.and %288, %287, %286 : i1
    %290 = comb.mux %289, %c1_i3, %c2_i3 : i3
    %291 = comb.extract %0 from 10 : (i16) -> i1
    %292 = comb.and %291, %289 : i1
    %293 = comb.extract %0 from 9 : (i16) -> i1
    %294 = comb.extract %0 from 1 : (i16) -> i1
    %295 = comb.or %294, %293, %286 : i1
    %296 = comb.extract %0 from 10 : (i16) -> i1
    %297 = comb.mux %296, %295, %289 : i1
    %298 = comb.extract %0 from 2 : (i16) -> i1
    %299 = comb.mux %298, %297, %292 : i1
    %300 = comb.extract %0 from 11 : (i16) -> i1
    %301 = comb.extract %0 from 3 : (i16) -> i1
    %302 = comb.and %301, %300, %299 : i1
    %303 = comb.extract %0 from 12 : (i16) -> i1
    %304 = comb.and %303, %302 : i1
    %305 = comb.extract %0 from 10 : (i16) -> i1
    %306 = comb.or %305, %295 : i1
    %307 = comb.mux %306, %c1_i3, %c2_i3 : i3
    %308 = comb.extract %0 from 2 : (i16) -> i1
    %309 = comb.or %308, %306 : i1
    %310 = comb.extract %0 from 11 : (i16) -> i1
    %311 = comb.mux %310, %309, %299 : i1
    %312 = comb.extract %0 from 11 : (i16) -> i1
    %313 = comb.or %312, %309 : i1
    %314 = comb.extract %0 from 3 : (i16) -> i1
    %315 = comb.mux %314, %313, %311 : i1
    %316 = comb.extract %0 from 12 : (i16) -> i1
    %317 = comb.mux %316, %315, %302 : i1
    %318 = comb.extract %0 from 4 : (i16) -> i1
    %319 = comb.mux %318, %317, %304 : i1
    %320 = comb.extract %0 from 12 : (i16) -> i1
    %321 = comb.extract %0 from 4 : (i16) -> i1
    %322 = comb.or %321, %320, %315 : i1
    %323 = comb.extract %0 from 13 : (i16) -> i1
    %324 = comb.mux %323, %322, %319 : i1
    %325 = comb.extract %0 from 13 : (i16) -> i1
    %326 = comb.or %325, %322 : i1
    %327 = comb.extract %0 from 5 : (i16) -> i1
    %328 = comb.mux %327, %326, %324 : i1
    %329 = comb.mux %328, %c1_i3, %c2_i3 : i3
    %330 = comb.extract %0 from 10 : (i16) -> i1
    %331 = comb.extract %0 from 11 : (i16) -> i1
    %332 = comb.or %331, %330 : i1
    %333 = comb.extract %0 from 12 : (i16) -> i1
    %334 = comb.and %333, %332 : i1
    %335 = comb.mux %334, %c-2_i3, %c1_i3 : i3
    %336 = comb.extract %0 from 13 : (i16) -> i1
    %337 = comb.and %336, %334 : i1
    %338 = comb.mux %337, %c-2_i3, %c1_i3 : i3
    %339 = comb.extract %0 from 8 : (i16) -> i1
    %340 = comb.xor %339, %true : i1
    %341 = comb.concat %c0_i2, %340 : i2, i1
    %342 = comb.extract %0 from 0 : (i16) -> i1
    %343 = comb.mux %342, %c0_i3, %341 : i3
    %344 = comb.extract %0 from 9 : (i16) -> i1
    %345 = comb.extract %0 from 1 : (i16) -> i1
    %346 = comb.and %345, %344 : i1
    %347 = comb.mux %346, %343, %c1_i3 : i3
    %348 = comb.extract %0 from 10 : (i16) -> i1
    %349 = comb.extract %0 from 2 : (i16) -> i1
    %350 = comb.and %349, %348, %346 : i1
    %351 = comb.mux %350, %343, %c1_i3 : i3
    %352 = comb.extract %0 from 11 : (i16) -> i1
    %353 = comb.extract %0 from 3 : (i16) -> i1
    %354 = comb.and %353, %352, %350 : i1
    %355 = comb.mux %354, %343, %c1_i3 : i3
    %356 = comb.extract %0 from 12 : (i16) -> i1
    %357 = comb.extract %0 from 4 : (i16) -> i1
    %358 = comb.and %357, %356, %354 : i1
    %359 = comb.mux %358, %343, %c1_i3 : i3
    %360 = comb.extract %0 from 8 : (i16) -> i1
    %361 = comb.extract %0 from 0 : (i16) -> i1
    %362 = comb.xor %361, %true : i1
    %363 = comb.or %362, %360 : i1
    %364 = comb.extract %0 from 9 : (i16) -> i1
    %365 = comb.or %364, %363 : i1
    %366 = comb.extract %0 from 1 : (i16) -> i1
    %367 = comb.xor %366, %true : i1
    %368 = comb.or %367, %365 : i1
    %369 = comb.extract %0 from 10 : (i16) -> i1
    %370 = comb.and %369, %368 : i1
    %371 = comb.mux %370, %c-2_i3, %c1_i3 : i3
    %372 = comb.extract %0 from 8 : (i16) -> i1
    %373 = comb.extract %0 from 0 : (i16) -> i1
    %374 = comb.or %373, %372 : i1
    %375 = comb.mux %374, %c0_i3, %c-2_i3 : i3
    %376 = comb.extract %0 from 9 : (i16) -> i1
    %377 = comb.mux %376, %375, %c1_i3 : i3
    %378 = comb.extract %0 from 9 : (i16) -> i1
    %379 = comb.xor %378, %true : i1
    %380 = comb.concat %c0_i2, %379 : i2, i1
    %381 = comb.extract %0 from 1 : (i16) -> i1
    %382 = comb.mux %381, %380, %377 : i3
    %383 = comb.extract %0 from 10 : (i16) -> i1
    %384 = comb.mux %383, %382, %c1_i3 : i3
    %385 = comb.extract %0 from 2 : (i16) -> i1
    %386 = comb.mux %385, %384, %371 : i3
    %387 = comb.extract %0 from 11 : (i16) -> i1
    %388 = comb.mux %387, %34, %386 : i3
    %389 = comb.extract %0 from 9 : (i16) -> i1
    %390 = comb.extract %0 from 1 : (i16) -> i1
    %391 = comb.or %390, %389, %342 : i1
    %392 = comb.mux %391, %c0_i3, %341 : i3
    %393 = comb.extract %0 from 10 : (i16) -> i1
    %394 = comb.mux %393, %392, %347 : i3
    %395 = comb.extract %0 from 10 : (i16) -> i1
    %396 = comb.or %395, %391 : i1
    %397 = comb.mux %396, %c0_i3, %341 : i3
    %398 = comb.extract %0 from 2 : (i16) -> i1
    %399 = comb.mux %398, %397, %394 : i3
    %400 = comb.extract %0 from 11 : (i16) -> i1
    %401 = comb.mux %400, %c0_i3, %399 : i3
    %402 = comb.extract %0 from 3 : (i16) -> i1
    %403 = comb.mux %402, %401, %388 : i3
    %404 = comb.extract %0 from 12 : (i16) -> i1
    %405 = comb.mux %404, %403, %355 : i3
    %406 = comb.extract %0 from 11 : (i16) -> i1
    %407 = comb.mux %406, %399, %351 : i3
    %408 = comb.extract %0 from 3 : (i16) -> i1
    %409 = comb.mux %408, %401, %407 : i3
    %410 = comb.extract %0 from 12 : (i16) -> i1
    %411 = comb.mux %410, %c0_i3, %409 : i3
    %412 = comb.extract %0 from 4 : (i16) -> i1
    %413 = comb.mux %412, %411, %405 : i3
    %414 = comb.extract %0 from 13 : (i16) -> i1
    %415 = comb.mux %414, %413, %359 : i3
    %416 = comb.extract %0 from 5 : (i16) -> i1
    %417 = comb.mux %416, %415, %338 : i3
    %418 = comb.extract %0 from 14 : (i16) -> i1
    %419 = comb.mux %418, %417, %329 : i3
    %420 = comb.extract %0 from 13 : (i16) -> i1
    %421 = comb.and %420, %358 : i1
    %422 = comb.mux %421, %343, %c1_i3 : i3
    %423 = comb.extract %0 from 12 : (i16) -> i1
    %424 = comb.mux %423, %409, %355 : i3
    %425 = comb.extract %0 from 4 : (i16) -> i1
    %426 = comb.mux %425, %411, %424 : i3
    %427 = comb.extract %0 from 13 : (i16) -> i1
    %428 = comb.mux %427, %426, %359 : i3
    %429 = comb.extract %0 from 5 : (i16) -> i1
    %430 = comb.mux %429, %428, %422 : i3
    %431 = comb.extract %0 from 13 : (i16) -> i1
    %432 = comb.mux %431, %c0_i3, %426 : i3
    %433 = comb.extract %0 from 13 : (i16) -> i1
    %434 = comb.and %433, %175 : i1
    %435 = comb.mux %434, %172, %c0_i3 : i3
    %436 = comb.extract %0 from 5 : (i16) -> i1
    %437 = comb.mux %436, %435, %432 : i3
    %438 = comb.extract %0 from 14 : (i16) -> i1
    %439 = comb.mux %438, %437, %430 : i3
    %440 = comb.extract %0 from 6 : (i16) -> i1
    %441 = comb.mux %440, %439, %419 : i3
    %442 = comb.extract %0 from 15 : (i16) -> i1
    %443 = comb.mux %442, %441, %283 : i3
    %444 = comb.extract %0 from 8 : (i16) -> i1
    %445 = comb.xor %444, %true : i1
    %446 = comb.concat %true, %445, %false : i1, i1, i1
    %447 = comb.extract %0 from 0 : (i16) -> i1
    %448 = comb.mux %447, %446, %c-4_i3 : i3
    %449 = comb.extract %0 from 9 : (i16) -> i1
    %450 = comb.xor %447, %true : i1
    %451 = comb.extract %0 from 1 : (i16) -> i1
    %452 = comb.xor %451, %true : i1
    %453 = comb.or %452, %449, %450 : i1
    %454 = comb.mux %453, %c-4_i3, %446 : i3
    %455 = comb.extract %0 from 10 : (i16) -> i1
    %456 = comb.or %455, %453 : i1
    %457 = comb.mux %456, %c-4_i3, %446 : i3
    %458 = comb.extract %0 from 9 : (i16) -> i1
    %459 = comb.mux %458, %448, %c-2_i3 : i3
    %460 = comb.extract %0 from 1 : (i16) -> i1
    %461 = comb.xor %458, %true : i1
    %462 = comb.or %460, %461 : i1
    %463 = comb.mux %462, %c-2_i3, %448 : i3
    %464 = comb.extract %0 from 10 : (i16) -> i1
    %465 = comb.mux %464, %454, %463 : i3
    %466 = comb.extract %0 from 2 : (i16) -> i1
    %467 = comb.mux %466, %465, %457 : i3
    %468 = comb.extract %0 from 11 : (i16) -> i1
    %469 = comb.mux %468, %c-4_i3, %467 : i3
    %470 = comb.extract %0 from 10 : (i16) -> i1
    %471 = comb.xor %470, %true : i1
    %472 = comb.extract %0 from 2 : (i16) -> i1
    %473 = comb.or %472, %471, %462 : i1
    %474 = comb.mux %473, %c-2_i3, %448 : i3
    %475 = comb.extract %0 from 11 : (i16) -> i1
    %476 = comb.mux %475, %467, %474 : i3
    %477 = comb.extract %0 from 3 : (i16) -> i1
    %478 = comb.mux %477, %476, %469 : i3
    %479 = comb.extract %0 from 12 : (i16) -> i1
    %480 = comb.mux %479, %c-4_i3, %478 : i3
    %481 = comb.extract %0 from 11 : (i16) -> i1
    %482 = comb.xor %481, %true : i1
    %483 = comb.or %482, %473 : i1
    %484 = comb.mux %483, %c-2_i3, %448 : i3
    %485 = comb.extract %0 from 3 : (i16) -> i1
    %486 = comb.or %485, %483 : i1
    %487 = comb.mux %486, %c-2_i3, %448 : i3
    %488 = comb.extract %0 from 12 : (i16) -> i1
    %489 = comb.mux %488, %478, %487 : i3
    %490 = comb.extract %0 from 4 : (i16) -> i1
    %491 = comb.mux %490, %489, %480 : i3
    %492 = comb.extract %0 from 13 : (i16) -> i1
    %493 = comb.mux %492, %c-4_i3, %491 : i3
    %494 = comb.extract %0 from 3 : (i16) -> i1
    %495 = comb.mux %494, %484, %476 : i3
    %496 = comb.extract %0 from 12 : (i16) -> i1
    %497 = comb.mux %496, %495, %c-2_i3 : i3
    %498 = comb.extract %0 from 10 : (i16) -> i1
    %499 = comb.and %498, %13 : i1
    %500 = comb.extract %0 from 10 : (i16) -> i1
    %501 = comb.mux %500, %43, %13 : i1
    %502 = comb.extract %0 from 2 : (i16) -> i1
    %503 = comb.mux %502, %501, %499 : i1
    %504 = comb.extract %0 from 11 : (i16) -> i1
    %505 = comb.and %504, %503 : i1
    %506 = comb.extract %0 from 10 : (i16) -> i1
    %507 = comb.and %506, %43 : i1
    %508 = comb.extract %0 from 2 : (i16) -> i1
    %509 = comb.mux %508, %507, %499 : i1
    %510 = comb.extract %0 from 2 : (i16) -> i1
    %511 = comb.or %510, %45 : i1
    %512 = comb.extract %0 from 11 : (i16) -> i1
    %513 = comb.mux %512, %511, %509 : i1
    %514 = comb.extract %0 from 3 : (i16) -> i1
    %515 = comb.mux %514, %513, %505 : i1
    %516 = comb.extract %0 from 12 : (i16) -> i1
    %517 = comb.and %516, %515 : i1
    %518 = comb.mux %517, %c-3_i3, %c-2_i3 : i3
    %519 = comb.extract %0 from 4 : (i16) -> i1
    %520 = comb.mux %519, %518, %497 : i3
    %521 = comb.extract %0 from 13 : (i16) -> i1
    %522 = comb.mux %521, %520, %c-2_i3 : i3
    %523 = comb.extract %0 from 5 : (i16) -> i1
    %524 = comb.mux %523, %522, %493 : i3
    %525 = comb.extract %0 from 8 : (i16) -> i1
    %526 = comb.concat %c-2_i2, %525 : i2, i1
    %527 = comb.extract %0 from 0 : (i16) -> i1
    %528 = comb.mux %527, %526, %c-4_i3 : i3
    %529 = comb.extract %0 from 9 : (i16) -> i1
    %530 = comb.and %529, %527 : i1
    %531 = comb.mux %530, %526, %c-4_i3 : i3
    %532 = comb.extract %0 from 9 : (i16) -> i1
    %533 = comb.mux %532, %c-3_i3, %528 : i3
    %534 = comb.extract %0 from 1 : (i16) -> i1
    %535 = comb.mux %534, %533, %531 : i3
    %536 = comb.extract %0 from 10 : (i16) -> i1
    %537 = comb.extract %0 from 2 : (i16) -> i1
    %538 = comb.and %537, %536 : i1
    %539 = comb.mux %538, %535, %c-4_i3 : i3
    %540 = comb.extract %0 from 11 : (i16) -> i1
    %541 = comb.extract %0 from 3 : (i16) -> i1
    %542 = comb.extract %0 from 12 : (i16) -> i1
    %543 = comb.extract %0 from 4 : (i16) -> i1
    %544 = comb.extract %0 from 13 : (i16) -> i1
    %545 = comb.and %544, %543, %542, %541, %540, %538 : i1
    %546 = comb.mux %545, %535, %c-4_i3 : i3
    %547 = comb.extract %0 from 1 : (i16) -> i1
    %548 = comb.mux %547, %11, %459 : i3
    %549 = comb.extract %0 from 0 : (i16) -> i1
    %550 = comb.concat %c-2_i2, %549 : i2, i1
    %551 = comb.extract %0 from 1 : (i16) -> i1
    %552 = comb.mux %551, %550, %c-4_i3 : i3
    %553 = comb.extract %0 from 10 : (i16) -> i1
    %554 = comb.mux %553, %552, %548 : i3
    %555 = comb.extract %0 from 2 : (i16) -> i1
    %556 = comb.mux %555, %554, %457 : i3
    %557 = comb.extract %0 from 2 : (i16) -> i1
    %558 = comb.and %557, %551 : i1
    %559 = comb.mux %558, %550, %c-4_i3 : i3
    %560 = comb.extract %0 from 11 : (i16) -> i1
    %561 = comb.mux %560, %559, %556 : i3
    %562 = comb.extract %0 from 3 : (i16) -> i1
    %563 = comb.mux %562, %561, %c-4_i3 : i3
    %564 = comb.extract %0 from 3 : (i16) -> i1
    %565 = comb.and %564, %558 : i1
    %566 = comb.mux %565, %550, %c-4_i3 : i3
    %567 = comb.extract %0 from 12 : (i16) -> i1
    %568 = comb.mux %567, %566, %563 : i3
    %569 = comb.extract %0 from 11 : (i16) -> i1
    %570 = comb.extract %0 from 3 : (i16) -> i1
    %571 = comb.extract %0 from 12 : (i16) -> i1
    %572 = comb.or %571, %570, %569, %511 : i1
    %573 = comb.mux %572, %c-3_i3, %c-2_i3 : i3
    %574 = comb.extract %0 from 4 : (i16) -> i1
    %575 = comb.mux %574, %573, %568 : i3
    %576 = comb.extract %0 from 9 : (i16) -> i1
    %577 = comb.mux %576, %c-3_i3, %550 : i3
    %578 = comb.extract %0 from 1 : (i16) -> i1
    %579 = comb.mux %578, %577, %531 : i3
    %580 = comb.extract %0 from 10 : (i16) -> i1
    %581 = comb.mux %580, %579, %552 : i3
    %582 = comb.extract %0 from 2 : (i16) -> i1
    %583 = comb.mux %582, %581, %c-4_i3 : i3
    %584 = comb.extract %0 from 11 : (i16) -> i1
    %585 = comb.mux %584, %583, %559 : i3
    %586 = comb.extract %0 from 3 : (i16) -> i1
    %587 = comb.mux %586, %585, %c-4_i3 : i3
    %588 = comb.extract %0 from 10 : (i16) -> i1
    %589 = comb.extract %0 from 2 : (i16) -> i1
    %590 = comb.or %589, %588 : i1
    %591 = comb.mux %590, %c-3_i3, %535 : i3
    %592 = comb.extract %0 from 11 : (i16) -> i1
    %593 = comb.mux %592, %591, %539 : i3
    %594 = comb.extract %0 from 11 : (i16) -> i1
    %595 = comb.or %594, %590 : i1
    %596 = comb.mux %595, %c-3_i3, %535 : i3
    %597 = comb.extract %0 from 3 : (i16) -> i1
    %598 = comb.mux %597, %596, %593 : i3
    %599 = comb.extract %0 from 12 : (i16) -> i1
    %600 = comb.mux %599, %598, %587 : i3
    %601 = comb.extract %0 from 4 : (i16) -> i1
    %602 = comb.mux %601, %c-3_i3, %600 : i3
    %603 = comb.extract %0 from 13 : (i16) -> i1
    %604 = comb.mux %603, %602, %575 : i3
    %605 = comb.extract %0 from 5 : (i16) -> i1
    %606 = comb.mux %605, %604, %546 : i3
    %607 = comb.extract %0 from 14 : (i16) -> i1
    %608 = comb.mux %607, %606, %524 : i3
    %609 = comb.extract %0 from 6 : (i16) -> i1
    %610 = comb.mux %609, %608, %c-4_i3 : i3
    %611 = comb.extract %0 from 8 : (i16) -> i1
    %612 = comb.xor %611, %true : i1
    %613 = comb.concat %c1_i2, %612 : i2, i1
    %614 = comb.extract %0 from 0 : (i16) -> i1
    %615 = comb.mux %614, %613, %c3_i3 : i3
    %616 = comb.extract %0 from 9 : (i16) -> i1
    %617 = comb.and %616, %614 : i1
    %618 = comb.mux %617, %613, %c3_i3 : i3
    %619 = comb.extract %0 from 9 : (i16) -> i1
    %620 = comb.mux %619, %c2_i3, %615 : i3
    %621 = comb.extract %0 from 1 : (i16) -> i1
    %622 = comb.mux %621, %620, %618 : i3
    %623 = comb.extract %0 from 10 : (i16) -> i1
    %624 = comb.mux %623, %622, %c3_i3 : i3
    %625 = comb.extract %0 from 10 : (i16) -> i1
    %626 = comb.mux %625, %c2_i3, %622 : i3
    %627 = comb.extract %0 from 2 : (i16) -> i1
    %628 = comb.mux %627, %626, %624 : i3
    %629 = comb.extract %0 from 11 : (i16) -> i1
    %630 = comb.extract %0 from 3 : (i16) -> i1
    %631 = comb.and %630, %629 : i1
    %632 = comb.mux %631, %628, %c3_i3 : i3
    %633 = comb.extract %0 from 12 : (i16) -> i1
    %634 = comb.extract %0 from 4 : (i16) -> i1
    %635 = comb.and %634, %633, %631 : i1
    %636 = comb.mux %635, %628, %c3_i3 : i3
    %637 = comb.extract %0 from 13 : (i16) -> i1
    %638 = comb.extract %0 from 5 : (i16) -> i1
    %639 = comb.and %638, %637, %635 : i1
    %640 = comb.mux %639, %628, %c3_i3 : i3
    %641 = comb.extract %0 from 8 : (i16) -> i1
    %642 = comb.extract %0 from 9 : (i16) -> i1
    %643 = comb.and %642, %641 : i1
    %644 = comb.mux %643, %c-4_i3, %c3_i3 : i3
    %645 = comb.extract %0 from 10 : (i16) -> i1
    %646 = comb.extract %0 from 11 : (i16) -> i1
    %647 = comb.and %646, %645, %643 : i1
    %648 = comb.mux %647, %c-4_i3, %c3_i3 : i3
    %649 = comb.extract %0 from 1 : (i16) -> i1
    %650 = comb.mux %649, %620, %644 : i3
    %651 = comb.extract %0 from 10 : (i16) -> i1
    %652 = comb.mux %651, %650, %c3_i3 : i3
    %653 = comb.extract %0 from 2 : (i16) -> i1
    %654 = comb.mux %653, %626, %652 : i3
    %655 = comb.extract %0 from 11 : (i16) -> i1
    %656 = comb.mux %655, %654, %c3_i3 : i3
    %657 = comb.extract %0 from 3 : (i16) -> i1
    %658 = comb.mux %657, %656, %648 : i3
    %659 = comb.extract %0 from 8 : (i16) -> i1
    %660 = comb.extract %0 from 0 : (i16) -> i1
    %661 = comb.xor %660, %true : i1
    %662 = comb.extract %0 from 9 : (i16) -> i1
    %663 = comb.extract %0 from 1 : (i16) -> i1
    %664 = comb.xor %663, %true : i1
    %665 = comb.extract %0 from 10 : (i16) -> i1
    %666 = comb.or %665, %664, %662, %661, %659 : i1
    %667 = comb.extract %0 from 9 : (i16) -> i1
    %668 = comb.extract %0 from 10 : (i16) -> i1
    %669 = comb.or %668, %667 : i1
    %670 = comb.mux %669, %c-4_i3, %c2_i3 : i3
    %671 = comb.extract %0 from 2 : (i16) -> i1
    %672 = comb.mux %671, %669, %666 : i1
    %673 = comb.extract %0 from 11 : (i16) -> i1
    %674 = comb.extract %0 from 3 : (i16) -> i1
    %675 = comb.xor %674, %true : i1
    %676 = comb.or %675, %673, %672 : i1
    %677 = comb.mux %676, %c-4_i3, %c2_i3 : i3
    %678 = comb.extract %0 from 12 : (i16) -> i1
    %679 = comb.mux %678, %677, %658 : i3
    %680 = comb.extract %0 from 11 : (i16) -> i1
    %681 = comb.extract %0 from 3 : (i16) -> i1
    %682 = comb.or %681, %680 : i1
    %683 = comb.mux %682, %c2_i3, %628 : i3
    %684 = comb.extract %0 from 11 : (i16) -> i1
    %685 = comb.or %684, %669 : i1
    %686 = comb.mux %685, %c-4_i3, %c2_i3 : i3
    %687 = comb.extract %0 from 12 : (i16) -> i1
    %688 = comb.mux %687, %686, %683 : i3
    %689 = comb.extract %0 from 4 : (i16) -> i1
    %690 = comb.mux %689, %688, %679 : i3
    %691 = comb.extract %0 from 13 : (i16) -> i1
    %692 = comb.mux %691, %690, %636 : i3
    %693 = comb.extract %0 from 12 : (i16) -> i1
    %694 = comb.mux %693, %683, %632 : i3
    %695 = comb.extract %0 from 12 : (i16) -> i1
    %696 = comb.or %695, %682 : i1
    %697 = comb.mux %696, %c2_i3, %628 : i3
    %698 = comb.extract %0 from 4 : (i16) -> i1
    %699 = comb.mux %698, %697, %694 : i3
    %700 = comb.extract %0 from 12 : (i16) -> i1
    %701 = comb.and %700, %685 : i1
    %702 = comb.mux %701, %c-4_i3, %c2_i3 : i3
    %703 = comb.extract %0 from 8 : (i16) -> i1
    %704 = comb.concat %703, %c-2_i2 : i1, i2
    %705 = comb.extract %0 from 0 : (i16) -> i1
    %706 = comb.mux %705, %c-2_i3, %704 : i3
    %707 = comb.extract %0 from 9 : (i16) -> i1
    %708 = comb.extract %0 from 1 : (i16) -> i1
    %709 = comb.and %708, %707 : i1
    %710 = comb.mux %709, %706, %c2_i3 : i3
    %711 = comb.extract %0 from 10 : (i16) -> i1
    %712 = comb.extract %0 from 2 : (i16) -> i1
    %713 = comb.and %712, %711, %709 : i1
    %714 = comb.mux %713, %706, %c2_i3 : i3
    %715 = comb.extract %0 from 11 : (i16) -> i1
    %716 = comb.and %715, %713 : i1
    %717 = comb.mux %716, %706, %c2_i3 : i3
    %718 = comb.extract %0 from 9 : (i16) -> i1
    %719 = comb.extract %0 from 1 : (i16) -> i1
    %720 = comb.or %719, %718, %705 : i1
    %721 = comb.mux %720, %c-2_i3, %704 : i3
    %722 = comb.extract %0 from 10 : (i16) -> i1
    %723 = comb.mux %722, %721, %710 : i3
    %724 = comb.extract %0 from 10 : (i16) -> i1
    %725 = comb.or %724, %720 : i1
    %726 = comb.mux %725, %c-2_i3, %704 : i3
    %727 = comb.extract %0 from 2 : (i16) -> i1
    %728 = comb.mux %727, %726, %723 : i3
    %729 = comb.extract %0 from 11 : (i16) -> i1
    %730 = comb.mux %729, %728, %714 : i3
    %731 = comb.extract %0 from 3 : (i16) -> i1
    %732 = comb.mux %731, %730, %717 : i3
    %733 = comb.extract %0 from 9 : (i16) -> i1
    %734 = comb.mux %733, %448, %706 : i3
    %735 = comb.extract %0 from 1 : (i16) -> i1
    %736 = comb.mux %735, %c-2_i3, %734 : i3
    %737 = comb.extract %0 from 10 : (i16) -> i1
    %738 = comb.mux %737, %454, %736 : i3
    %739 = comb.extract %0 from 2 : (i16) -> i1
    %740 = comb.mux %739, %738, %670 : i3
    %741 = comb.extract %0 from 11 : (i16) -> i1
    %742 = comb.mux %741, %c-4_i3, %740 : i3
    %743 = comb.extract %0 from 3 : (i16) -> i1
    %744 = comb.mux %743, %476, %742 : i3
    %745 = comb.extract %0 from 12 : (i16) -> i1
    %746 = comb.mux %745, %744, %732 : i3
    %747 = comb.extract %0 from 4 : (i16) -> i1
    %748 = comb.mux %747, %746, %702 : i3
    %749 = comb.extract %0 from 13 : (i16) -> i1
    %750 = comb.mux %749, %748, %699 : i3
    %751 = comb.extract %0 from 5 : (i16) -> i1
    %752 = comb.mux %751, %750, %692 : i3
    %753 = comb.extract %0 from 14 : (i16) -> i1
    %754 = comb.mux %753, %752, %640 : i3
    %755 = comb.extract %0 from 0 : (i16) -> i1
    %756 = comb.mux %755, %c2_i3, %613 : i3
    %757 = comb.extract %0 from 9 : (i16) -> i1
    %758 = comb.or %757, %755 : i1
    %759 = comb.mux %758, %c2_i3, %613 : i3
    %760 = comb.extract %0 from 1 : (i16) -> i1
    %761 = comb.extract %0 from 10 : (i16) -> i1
    %762 = comb.and %761, %760 : i1
    %763 = comb.mux %762, %759, %c3_i3 : i3
    %764 = comb.extract %0 from 9 : (i16) -> i1
    %765 = comb.mux %764, %756, %c3_i3 : i3
    %766 = comb.extract %0 from 1 : (i16) -> i1
    %767 = comb.mux %766, %759, %765 : i3
    %768 = comb.extract %0 from 10 : (i16) -> i1
    %769 = comb.mux %768, %c2_i3, %767 : i3
    %770 = comb.extract %0 from 2 : (i16) -> i1
    %771 = comb.mux %770, %769, %763 : i3
    %772 = comb.extract %0 from 11 : (i16) -> i1
    %773 = comb.mux %772, %771, %c3_i3 : i3
    %774 = comb.extract %0 from 10 : (i16) -> i1
    %775 = comb.mux %774, %767, %c3_i3 : i3
    %776 = comb.extract %0 from 2 : (i16) -> i1
    %777 = comb.mux %776, %769, %775 : i3
    %778 = comb.extract %0 from 11 : (i16) -> i1
    %779 = comb.mux %778, %c2_i3, %777 : i3
    %780 = comb.extract %0 from 3 : (i16) -> i1
    %781 = comb.mux %780, %779, %773 : i3
    %782 = comb.extract %0 from 1 : (i16) -> i1
    %783 = comb.xor %782, %true : i1
    %784 = comb.concat %c1_i2, %783 : i2, i1
    %785 = comb.extract %0 from 2 : (i16) -> i1
    %786 = comb.extract %0 from 3 : (i16) -> i1
    %787 = comb.or %786, %785 : i1
    %788 = comb.mux %787, %c2_i3, %784 : i3
    %789 = comb.extract %0 from 12 : (i16) -> i1
    %790 = comb.mux %789, %788, %781 : i3
    %791 = comb.extract %0 from 4 : (i16) -> i1
    %792 = comb.mux %791, %c2_i3, %790 : i3
    %793 = comb.extract %0 from 1 : (i16) -> i1
    %794 = comb.mux %793, %c2_i3, %618 : i3
    %795 = comb.extract %0 from 10 : (i16) -> i1
    %796 = comb.mux %795, %794, %784 : i3
    %797 = comb.extract %0 from 2 : (i16) -> i1
    %798 = comb.extract %0 from 11 : (i16) -> i1
    %799 = comb.extract %0 from 3 : (i16) -> i1
    %800 = comb.or %799, %798, %797 : i1
    %801 = comb.mux %800, %c2_i3, %796 : i3
    %802 = comb.extract %0 from 12 : (i16) -> i1
    %803 = comb.mux %802, %801, %788 : i3
    %804 = comb.extract %0 from 4 : (i16) -> i1
    %805 = comb.mux %804, %c2_i3, %803 : i3
    %806 = comb.extract %0 from 13 : (i16) -> i1
    %807 = comb.mux %806, %805, %792 : i3
    %808 = comb.extract %0 from 2 : (i16) -> i1
    %809 = comb.and %808, %292 : i1
    %810 = comb.mux %809, %c1_i3, %c2_i3 : i3
    %811 = comb.extract %0 from 11 : (i16) -> i1
    %812 = comb.and %811, %809 : i1
    %813 = comb.extract %0 from 9 : (i16) -> i1
    %814 = comb.and %813, %284 : i1
    %815 = comb.extract %0 from 10 : (i16) -> i1
    %816 = comb.or %815, %814 : i1
    %817 = comb.extract %0 from 2 : (i16) -> i1
    %818 = comb.mux %817, %816, %297 : i1
    %819 = comb.extract %0 from 11 : (i16) -> i1
    %820 = comb.and %819, %818 : i1
    %821 = comb.extract %0 from 3 : (i16) -> i1
    %822 = comb.mux %821, %820, %812 : i1
    %823 = comb.extract %0 from 12 : (i16) -> i1
    %824 = comb.and %823, %822 : i1
    %825 = comb.extract %0 from 4 : (i16) -> i1
    %826 = comb.mux %825, %317, %824 : i1
    %827 = comb.extract %0 from 13 : (i16) -> i1
    %828 = comb.and %827, %826 : i1
    %829 = comb.mux %828, %c1_i3, %c2_i3 : i3
    %830 = comb.extract %0 from 5 : (i16) -> i1
    %831 = comb.mux %830, %829, %807 : i3
    %832 = comb.extract %0 from 9 : (i16) -> i1
    %833 = comb.mux %832, %c-2_i3, %704 : i3
    %834 = comb.extract %0 from 9 : (i16) -> i1
    %835 = comb.and %834, %363 : i1
    %836 = comb.mux %835, %c-2_i3, %c1_i3 : i3
    %837 = comb.extract %0 from 1 : (i16) -> i1
    %838 = comb.mux %837, %836, %833 : i3
    %839 = comb.extract %0 from 10 : (i16) -> i1
    %840 = comb.mux %839, %838, %290 : i3
    %841 = comb.extract %0 from 2 : (i16) -> i1
    %842 = comb.mux %841, %307, %840 : i3
    %843 = comb.extract %0 from 11 : (i16) -> i1
    %844 = comb.mux %843, %842, %810 : i3
    %845 = comb.extract %0 from 3 : (i16) -> i1
    %846 = comb.mux %845, %844, %717 : i3
    %847 = comb.extract %0 from 12 : (i16) -> i1
    %848 = comb.mux %847, %846, %c2_i3 : i3
    %849 = comb.extract %0 from 2 : (i16) -> i1
    %850 = comb.mux %849, %306, %297 : i1
    %851 = comb.extract %0 from 11 : (i16) -> i1
    %852 = comb.mux %851, %850, %809 : i1
    %853 = comb.extract %0 from 3 : (i16) -> i1
    %854 = comb.mux %853, %852, %812 : i1
    %855 = comb.extract %0 from 11 : (i16) -> i1
    %856 = comb.extract %0 from 3 : (i16) -> i1
    %857 = comb.or %856, %855, %850 : i1
    %858 = comb.extract %0 from 12 : (i16) -> i1
    %859 = comb.mux %858, %857, %854 : i1
    %860 = comb.mux %859, %c1_i3, %c2_i3 : i3
    %861 = comb.extract %0 from 4 : (i16) -> i1
    %862 = comb.mux %861, %860, %848 : i3
    %863 = comb.extract %0 from 11 : (i16) -> i1
    %864 = comb.mux %863, %c-2_i3, %728 : i3
    %865 = comb.extract %0 from 1 : (i16) -> i1
    %866 = comb.mux %865, %835, %365 : i1
    %867 = comb.extract %0 from 10 : (i16) -> i1
    %868 = comb.extract %0 from 2 : (i16) -> i1
    %869 = comb.xor %868, %true : i1
    %870 = comb.or %869, %867, %866 : i1
    %871 = comb.mux %870, %c-2_i3, %c1_i3 : i3
    %872 = comb.extract %0 from 11 : (i16) -> i1
    %873 = comb.or %872, %870 : i1
    %874 = comb.mux %873, %c-2_i3, %c1_i3 : i3
    %875 = comb.extract %0 from 3 : (i16) -> i1
    %876 = comb.mux %875, %874, %864 : i3
    %877 = comb.extract %0 from 12 : (i16) -> i1
    %878 = comb.mux %877, %487, %876 : i3
    %879 = comb.extract %0 from 10 : (i16) -> i1
    %880 = comb.and %879, %866 : i1
    %881 = comb.extract %0 from 2 : (i16) -> i1
    %882 = comb.xor %880, %true : i1
    %883 = comb.or %881, %882 : i1
    %884 = comb.mux %883, %c1_i3, %c-2_i3 : i3
    %885 = comb.extract %0 from 11 : (i16) -> i1
    %886 = comb.mux %885, %871, %884 : i3
    %887 = comb.extract %0 from 11 : (i16) -> i1
    %888 = comb.xor %887, %true : i1
    %889 = comb.or %888, %883 : i1
    %890 = comb.mux %889, %c1_i3, %c-2_i3 : i3
    %891 = comb.extract %0 from 3 : (i16) -> i1
    %892 = comb.mux %891, %890, %886 : i3
    %893 = comb.extract %0 from 3 : (i16) -> i1
    %894 = comb.xor %893, %true : i1
    %895 = comb.or %894, %873 : i1
    %896 = comb.mux %895, %c-2_i3, %c1_i3 : i3
    %897 = comb.extract %0 from 12 : (i16) -> i1
    %898 = comb.mux %897, %896, %892 : i3
    %899 = comb.extract %0 from 4 : (i16) -> i1
    %900 = comb.mux %899, %898, %878 : i3
    %901 = comb.extract %0 from 13 : (i16) -> i1
    %902 = comb.mux %901, %900, %862 : i3
    %903 = comb.extract %0 from 12 : (i16) -> i1
    %904 = comb.extract %0 from 4 : (i16) -> i1
    %905 = comb.or %904, %903, %857 : i1
    %906 = comb.mux %905, %c1_i3, %c2_i3 : i3
    %907 = comb.extract %0 from 13 : (i16) -> i1
    %908 = comb.mux %907, %335, %906 : i3
    %909 = comb.extract %0 from 5 : (i16) -> i1
    %910 = comb.mux %909, %908, %902 : i3
    %911 = comb.extract %0 from 14 : (i16) -> i1
    %912 = comb.mux %911, %910, %831 : i3
    %913 = comb.extract %0 from 6 : (i16) -> i1
    %914 = comb.mux %913, %912, %754 : i3
    %915 = comb.extract %0 from 15 : (i16) -> i1
    %916 = comb.mux %915, %914, %610 : i3
    %917 = comb.extract %0 from 7 : (i16) -> i1
    %918 = comb.mux %917, %916, %443 : i3
    %y = sv.reg sym @y : !hw.inout<i3> 
    %919 = sv.read_inout %y : !hw.inout<i3>
    sv.alwaysff(posedge %clk) {
      sv.passign %y, %918 : i3
    }
    hw.output %919 : i3
  }
  hw.module @layer(in %clk : i1, in %rst : i1, in %act_we : i1, in %act_waddr : i2, in %act_wdata : i16, in %run : i1, out done : i1, out y_tile : i1, out y : i32) {
    %0 = hw.aggregate_constant [[-14 : i8, 24 : i8, 22 : i8, 40 : i8], [18 : i8, 54 : i8, 22 : i8, -15 : i8], [57 : i8, 36 : i8, 59 : i8, -5 : i8], [-14 : i8, 31 : i8, 13 : i8, -30 : i8], [17 : i8, 3 : i8, 20 : i8, -60 : i8], [-46 : i8, -60 : i8, -57 : i8, -12 : i8], [-10 : i8, -3 : i8, -25 : i8, -51 : i8], [4 : i8, -58 : i8, 43 : i8, -50 : i8]] : !hw.array<8xarray<4xi8>>
    %1 = hw.aggregate_constant [0 : i4, -2 : i4, -5 : i4, -3 : i4, 3 : i4, -6 : i4, -2 : i4, 6 : i4] : !hw.array<8xi4>
    %c1_i3 = hw.constant 1 : i3
    %c1_i2 = hw.constant 1 : i2
    %c-1_i3 = hw.constant -1 : i3
    %c-1_i2 = hw.constant -1 : i2
    %true = hw.constant true
    %c0_i3 = hw.constant 0 : i3
    %c0_i2 = hw.constant 0 : i2
    %false = hw.constant false
    %running = sv.reg sym @running : !hw.inout<i1> 
    %2 = sv.read_inout %running : !hw.inout<i1>
    sv.alwaysff(posedge %clk) {
      sv.passign %running, %12 : i1
    }(syncreset : posedge %rst) {
      sv.passign %running, %false : i1
    }
    %p = sv.reg sym @p : !hw.inout<i2> 
    %3 = sv.read_inout %p : !hw.inout<i2>
    sv.alwaysff(posedge %clk) {
      sv.passign %p, %16 : i2
    }(syncreset : posedge %rst) {
      sv.passign %p, %c0_i2 : i2
    }
    %addr = sv.reg sym @addr : !hw.inout<i3> 
    %4 = sv.read_inout %addr : !hw.inout<i3>
    sv.alwaysff(posedge %clk) {
      sv.passign %addr, %19 : i3
    }(syncreset : posedge %rst) {
      sv.passign %addr, %c0_i3 : i3
    }
    %5 = comb.xor %2, %true : i1
    %6 = comb.and %run, %5 : i1
    %7 = comb.icmp eq %3, %c-1_i2 : i2
    %8 = comb.icmp eq %4, %c-1_i3 : i3
    %9 = comb.and %2, %8 : i1
    %10 = comb.xor %9, %true : i1
    %11 = comb.and %10, %2 : i1
    %12 = comb.or %6, %11 : i1
    %13 = comb.add %3, %c1_i2 : i2
    %14 = comb.mux %7, %c0_i2, %13 : i2
    %15 = comb.mux %2, %14, %3 : i2
    %16 = comb.mux %6, %c0_i2, %15 : i2
    %17 = comb.add %4, %c1_i3 : i3
    %18 = comb.mux %2, %17, %4 : i3
    %19 = comb.mux %6, %c0_i3, %18 : i3
    %v0 = sv.reg sym @v0 : !hw.inout<i1> 
    %20 = sv.read_inout %v0 : !hw.inout<i1>
    sv.alwaysff(posedge %clk) {
      sv.passign %v0, %2 : i1
    }(syncreset : posedge %rst) {
      sv.passign %v0, %false : i1
    }
    %21 = comb.icmp eq %3, %c0_i2 : i2
    %22 = comb.and %2, %21 : i1
    %s0 = sv.reg sym @s0 : !hw.inout<i1> 
    %23 = sv.read_inout %s0 : !hw.inout<i1>
    sv.alwaysff(posedge %clk) {
      sv.passign %s0, %22 : i1
    }(syncreset : posedge %rst) {
      sv.passign %s0, %false : i1
    }
    %24 = comb.and %2, %7 : i1
    %l0 = sv.reg sym @l0 : !hw.inout<i1> 
    %25 = sv.read_inout %l0 : !hw.inout<i1>
    sv.alwaysff(posedge %clk) {
      sv.passign %l0, %24 : i1
    }(syncreset : posedge %rst) {
      sv.passign %l0, %false : i1
    }
    %act_buf = sv.reg : !hw.inout<uarray<4xi16>> 
    sv.alwaysff(posedge %clk) {
      sv.if %act_we {
        %79 = sv.array_index_inout %act_buf[%act_waddr] : !hw.inout<uarray<4xi16>>, i2
        sv.passign %79, %act_wdata : i16
      }
    }(syncreset : posedge %rst) {
    }
    %26 = sv.array_index_inout %act_buf[%3] : !hw.inout<uarray<4xi16>>, i2
    %27 = sv.read_inout %26 : !hw.inout<i16>
    %act_buf_rd0_reg = sv.reg sym @act_buf_rd0_reg : !hw.inout<i16> 
    %28 = sv.read_inout %act_buf_rd0_reg : !hw.inout<i16>
    sv.alwaysff(posedge %clk) {
      sv.passign %act_buf_rd0_reg, %27 : i16
    }
    %29 = hw.array_get %1[%4] : !hw.array<8xi4>, i3
    %w0 = sv.reg sym @w0 : !hw.inout<i4> 
    %30 = sv.read_inout %w0 : !hw.inout<i4>
    sv.alwaysff(posedge %clk) {
      sv.passign %w0, %29 : i4
    }
    %search.y = hw.instance "search" @layer_encoder(clk: %clk: i1, addr: %28: i16) -> (y: i3)
    %31 = hw.array_get %0[%search.y] : !hw.array<8xarray<4xi8>>, i3
    %product_row = sv.reg sym @product_row : !hw.inout<array<4xi8>> 
    %32 = sv.read_inout %product_row : !hw.inout<array<4xi8>>
    sv.alwaysff(posedge %clk) {
      sv.passign %product_row, %31 : !hw.array<4xi8>
    }
    %v1 = sv.reg sym @v1 : !hw.inout<i1> 
    %33 = sv.read_inout %v1 : !hw.inout<i1>
    sv.alwaysff(posedge %clk) {
      sv.passign %v1, %20 : i1
    }(syncreset : posedge %rst) {
      sv.passign %v1, %false : i1
    }
    %s1 = sv.reg sym @s1 : !hw.inout<i1> 
    %34 = sv.read_inout %s1 : !hw.inout<i1>
    sv.alwaysff(posedge %clk) {
      sv.passign %s1, %23 : i1
    }(syncreset : posedge %rst) {
      sv.passign %s1, %false : i1
    }
    %l1 = sv.reg sym @l1 : !hw.inout<i1> 
    %35 = sv.read_inout %l1 : !hw.inout<i1>
    sv.alwaysff(posedge %clk) {
      sv.passign %l1, %25 : i1
    }(syncreset : posedge %rst) {
      sv.passign %l1, %false : i1
    }
    %wd1 = sv.reg sym @wd1 : !hw.inout<i4> 
    %36 = sv.read_inout %wd1 : !hw.inout<i4>
    sv.alwaysff(posedge %clk) {
      sv.passign %wd1, %30 : i4
    }
    %v2 = sv.reg sym @v2 : !hw.inout<i1> 
    %37 = sv.read_inout %v2 : !hw.inout<i1>
    sv.alwaysff(posedge %clk) {
      sv.passign %v2, %33 : i1
    }(syncreset : posedge %rst) {
      sv.passign %v2, %false : i1
    }
    %s2 = sv.reg sym @s2 : !hw.inout<i1> 
    %38 = sv.read_inout %s2 : !hw.inout<i1>
    sv.alwaysff(posedge %clk) {
      sv.passign %s2, %34 : i1
    }(syncreset : posedge %rst) {
      sv.passign %s2, %false : i1
    }
    %l2 = sv.reg sym @l2 : !hw.inout<i1> 
    %39 = sv.read_inout %l2 : !hw.inout<i1>
    sv.alwaysff(posedge %clk) {
      sv.passign %l2, %35 : i1
    }(syncreset : posedge %rst) {
      sv.passign %l2, %false : i1
    }
    %wd2 = sv.reg sym @wd2 : !hw.inout<i4> 
    %40 = sv.read_inout %wd2 : !hw.inout<i4>
    sv.alwaysff(posedge %clk) {
      sv.passign %wd2, %36 : i4
    }
    %v3 = sv.reg sym @v3 : !hw.inout<i1> 
    %41 = sv.read_inout %v3 : !hw.inout<i1>
    sv.alwaysff(posedge %clk) {
      sv.passign %v3, %37 : i1
    }(syncreset : posedge %rst) {
      sv.passign %v3, %false : i1
    }
    %s3 = sv.reg sym @s3 : !hw.inout<i1> 
    %42 = sv.read_inout %s3 : !hw.inout<i1>
    sv.alwaysff(posedge %clk) {
      sv.passign %s3, %38 : i1
    }(syncreset : posedge %rst) {
      sv.passign %s3, %false : i1
    }
    %l3 = sv.reg sym @l3 : !hw.inout<i1> 
    %43 = sv.read_inout %l3 : !hw.inout<i1>
    sv.alwaysff(posedge %clk) {
      sv.passign %l3, %39 : i1
    }(syncreset : posedge %rst) {
      sv.passign %l3, %false : i1
    }
    %wd3 = sv.reg sym @wd3 : !hw.inout<i4> 
    %44 = sv.read_inout %wd3 : !hw.inout<i4>
    sv.alwaysff(posedge %clk) {
      sv.passign %wd3, %40 : i4
    }
    %45 = comb.and %41, %43 : i1
    %46 = comb.extract %44 from 0 : (i4) -> i2
    %47 = hw.array_get %32[%46] : !hw.array<4xi8>, i2
    %48 = comb.extract %47 from 7 : (i8) -> i1
    %49 = comb.replicate %48 : (i1) -> i2
    %50 = comb.concat %49, %47 : i2, i8
    %acc0 = sv.reg sym @acc0 : !hw.inout<i10> 
    %51 = sv.read_inout %acc0 : !hw.inout<i10>
    sv.alwaysff(posedge %clk) {
      sv.passign %acc0, %54 : i10
    }
    %52 = comb.add %51, %50 : i10
    %53 = comb.mux %42, %50, %52 : i10
    %54 = comb.mux %41, %53, %51 : i10
    %y0 = sv.reg sym @y0 : !hw.inout<i10> 
    %55 = sv.read_inout %y0 : !hw.inout<i10>
    sv.alwaysff(posedge %clk) {
      sv.passign %y0, %56 : i10
    }
    %56 = comb.mux %45, %53, %55 : i10
    %57 = comb.extract %55 from 9 : (i10) -> i1
    %58 = comb.replicate %57 : (i1) -> i6
    %59 = comb.extract %44 from 2 : (i4) -> i2
    %60 = hw.array_get %32[%59] : !hw.array<4xi8>, i2
    %61 = comb.extract %60 from 7 : (i8) -> i1
    %62 = comb.replicate %61 : (i1) -> i2
    %63 = comb.concat %62, %60 : i2, i8
    %acc1 = sv.reg sym @acc1 : !hw.inout<i10> 
    %64 = sv.read_inout %acc1 : !hw.inout<i10>
    sv.alwaysff(posedge %clk) {
      sv.passign %acc1, %67 : i10
    }
    %65 = comb.add %64, %63 : i10
    %66 = comb.mux %42, %63, %65 : i10
    %67 = comb.mux %41, %66, %64 : i10
    %y1 = sv.reg sym @y1 : !hw.inout<i10> 
    %68 = sv.read_inout %y1 : !hw.inout<i10>
    sv.alwaysff(posedge %clk) {
      sv.passign %y1, %69 : i10
    }
    %69 = comb.mux %45, %66, %68 : i10
    %70 = comb.extract %68 from 9 : (i10) -> i1
    %71 = comb.replicate %70 : (i1) -> i6
    %72 = comb.concat %71, %68, %58, %55 : i6, i10, i6, i10
    %done = sv.reg sym @done : !hw.inout<i1> 
    %73 = sv.read_inout %done : !hw.inout<i1>
    sv.alwaysff(posedge %clk) {
      sv.passign %done, %45 : i1
    }(syncreset : posedge %rst) {
      sv.passign %done, %false : i1
    }
    %tile = sv.reg sym @tile : !hw.inout<i1> 
    %74 = sv.read_inout %tile : !hw.inout<i1>
    sv.alwaysff(posedge %clk) {
      sv.passign %tile, %78 : i1
    }(syncreset : posedge %rst) {
      sv.passign %tile, %false : i1
    }
    %75 = comb.add %74, %true : i1
    %76 = comb.mux %73, %75, %74 : i1
    %77 = comb.xor %6, %true : i1
    %78 = comb.and %77, %76 : i1
    hw.output %73, %74, %72 : i1, i1, i32
  }
}

