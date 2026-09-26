//===- ConvertTorchLutllmToFPGA.cpp ---------------------------*- C++ -*-===//
//
// PASS CONTRACT
//
//   NAME        convert-torch-lutllm-to-fpga                 SCOPE   module
//   INPUT       Functions traced from PyTorch (torch-mlir, "torch" output) whose
//               body is exactly: torch.vtensor.literal ops holding constants,
//               ONE torch.operator named torch.lutnn.centroid_linear_lutllm or
//               torch.lutnn.centroid_linear_lutllm_i32 (lutc/torch_ops.py), and
//               the return. The torch dialect need not be registered: the ops and
//               the !torch.vtensor<[..],siN> types are read by name (run with
//               --allow-unregistered-dialect, on generic-form IR).
//                 operands: x [1, groups*v], codebook [ca, v],
//                           weight_assignment [N, groups], products [ca, cw]
//                 result:   [1, N]
//   OUTPUT      The same function name, now holding
//                 fpga.centroid_encode ; fpga.lut_accumulate
//               on builtin tensors (the exact IR convert-centroid-linear-lutllm-to-fpga
//               makes from the spec op, built by the same LutllmBuilder).
//   PURPOSE     The front end of the PyTorch -> SystemVerilog flow: what a user
//               writes in PyTorch reaches the fpga dialect without a hand-written
//               spec op in between.
//   LEVEL       function -> function, 1-to-2 ops. The constants are read from the
//               literals (dense or dense_resource) into the ops' attributes.
//   INVARIANT   Tensor values are copied, never recomputed: codebook, assignment
//               and product entries are the literal's, element for element.
//               act_bits / prod_bits / acc_bits are the element widths of x,
//               products and the result.
//   FAILURE     Not the shape above, a literal that is not a constant of an
//               integer type, ranks or sizes that do not agree, an assignment
//               entry outside [0, cw), a value that does not fit its width, an
//               accumulator too narrow for groups * max|product|, or rows != 1
//               (the hw engine takes one row). Each is a diagnostic; the function
//               is left untouched. Functions that hold no such op are ignored.
//   DEPENDENT   fpga, func.
//
//===----------------------------------------------------------------------===//

#include "FPGA/FPGAOps.h"
#include "FPGA/LutllmBuilder.h"
#include "Lutnn/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectResourceBlobManager.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

namespace mlir::lutnn {
#define GEN_PASS_DEF_CONVERTTORCHLUTLLMTOFPGA
#include "Lutnn/Passes.h.inc"
} // namespace mlir::lutnn

namespace {

/// "!torch.vtensor<[1,312],si8>" -> shape {1,312}, signed, width 8.
struct TorchTensorType {
  SmallVector<int64_t> shape;
  unsigned width = 0;
  bool isSigned = true;
};

std::optional<TorchTensorType> parseTorchTensorType(Type type) {
  std::string text;
  llvm::raw_string_ostream(text) << type;
  StringRef s = text;
  if (!s.consume_front("!torch.vtensor<["))
    return std::nullopt;
  auto [dims, rest] = s.split("],");
  TorchTensorType t;
  SmallVector<StringRef> parts;
  dims.split(parts, ',', -1, /*KeepEmpty=*/false);
  for (StringRef d : parts) {
    int64_t v;
    if (d.trim().getAsInteger(10, v) || v <= 0)
      return std::nullopt;
    t.shape.push_back(v);
  }
  rest = rest.ltrim();
  if (rest.consume_front("si"))
    t.isSigned = true;
  else if (rest.consume_front("ui"))
    t.isSigned = false;
  else
    return std::nullopt;
  auto [w, tail] = rest.split('>');
  if (!tail.empty() || w.getAsInteger(10, t.width) || t.width == 0)
    return std::nullopt;
  return t;
}

/// The integer values of a torch.vtensor.literal, in row-major order.
FailureOr<SmallVector<int64_t>> readLiteral(Operation *lit, const TorchTensorType &ty) {
  auto attr = lit->getAttr("value");
  if (!attr)
    return lit->emitError("literal has no 'value'"), failure();
  int64_t count = 1;
  for (int64_t d : ty.shape)
    count *= d;
  unsigned bytes = (ty.width + 7) / 8;
  if (ty.width != 8 && ty.width != 16 && ty.width != 32 && ty.width != 64)
    return lit->emitError("literal element width must be 8, 16, 32 or 64"), failure();

  SmallVector<int64_t> out;
  out.reserve(count);
  auto push = [&](uint64_t raw) {
    APInt w(ty.width, raw);
    out.push_back(ty.isSigned ? w.getSExtValue() : (int64_t)w.getZExtValue());
  };
  if (auto res = dyn_cast<DenseResourceElementsAttr>(attr)) {
    AsmResourceBlob *blob = res.getRawHandle().getBlob();
    if (!blob)
      return lit->emitError("literal's resource has no data"), failure();
    ArrayRef<char> data = blob->getData();
    if ((int64_t)data.size() != count * bytes)
      return lit->emitError("literal's resource size does not match its shape"), failure();
    for (int64_t i = 0; i < count; ++i) {
      uint64_t raw = 0;
      for (unsigned k = 0; k < bytes; ++k)
        raw |= (uint64_t)(uint8_t)data[i * bytes + k] << (8 * k);
      push(raw);
    }
    return out;
  }
  if (auto dense = dyn_cast<DenseIntElementsAttr>(attr)) {
    if (dense.getNumElements() != count)
      return lit->emitError("literal's size does not match its shape"), failure();
    for (APInt v : dense.getValues<APInt>())
      out.push_back(ty.isSigned ? v.getSExtValue() : (int64_t)v.getZExtValue());
    return out;
  }
  return lit->emitError("literal must be a dense or dense_resource integer constant"), failure();
}

class ConvertTorchLutllmToFPGA
    : public lutnn::impl::ConvertTorchLutllmToFPGABase<ConvertTorchLutllmToFPGA> {
public:
  using lutnn::impl::ConvertTorchLutllmToFPGABase<
      ConvertTorchLutllmToFPGA>::ConvertTorchLutllmToFPGABase;

  void runOnOperation() final {
    SmallVector<func::FuncOp> funcs;
    for (auto f : getOperation().getOps<func::FuncOp>())
      funcs.push_back(f);
    for (func::FuncOp f : funcs) {
      Operation *op = findOp(f);
      if (!op)
        continue;
      if (failed(convert(f, op)))
        signalPassFailure();
    }
  }

private:
  static bool isLutllmName(Operation *op) {
    if (op->getName().getStringRef() != "torch.operator")
      return false;
    auto name = op->getAttrOfType<StringAttr>("name");
    return name && (name.getValue() == "torch.lutnn.centroid_linear_lutllm" ||
                    name.getValue() == "torch.lutnn.centroid_linear_lutllm_i32");
  }

  static Operation *findOp(func::FuncOp f) {
    Operation *found = nullptr;
    f.walk([&](Operation *op) {
      if (isLutllmName(op))
        found = op;
    });
    return found;
  }

  LogicalResult convert(func::FuncOp f, Operation *op) {
    if (!f.getBody().hasOneBlock())
      return f.emitError("expected a single-block function");
    Block &body = f.getBody().front();
    for (Operation &o : body) {
      StringRef n = o.getName().getStringRef();
      if (&o != op && n != "torch.vtensor.literal" && !isa<func::ReturnOp>(o))
        return o.emitError("only torch.vtensor.literal, the LUT-LLM op and the return "
                           "are supported in the function");
    }
    if (op->getNumOperands() != 4 || op->getNumResults() != 1)
      return op->emitError("expected 4 operands (x, codebook, weight_assignment, "
                           "products) and one result");
    if (f.getNumArguments() != 1 || op->getOperand(0) != f.getArgument(0))
      return op->emitError("the first operand must be the function's argument");
    auto ret = cast<func::ReturnOp>(body.getTerminator());
    if (ret.getNumOperands() != 1 || ret.getOperand(0) != op->getResult(0))
      return ret.emitError("the function must return the LUT-LLM op's result");

    auto xTy = parseTorchTensorType(op->getOperand(0).getType());
    auto yTy = parseTorchTensorType(op->getResult(0).getType());
    if (!xTy || !yTy || xTy->shape.size() != 2 || yTy->shape.size() != 2)
      return op->emitError("x and the result must be !torch.vtensor<[rows,n],siN>");

    std::optional<TorchTensorType> tys[3];
    SmallVector<int64_t> vals[3];
    for (int i = 0; i < 3; ++i) {
      Value operand = op->getOperand(i + 1);
      Operation *lit = operand.getDefiningOp();
      if (!lit || lit->getName().getStringRef() != "torch.vtensor.literal")
        return op->emitError() << "operand " << i + 1 << " must be a torch.vtensor.literal";
      tys[i] = parseTorchTensorType(operand.getType());
      if (!tys[i] || tys[i]->shape.size() != 2)
        return lit->emitError("expected a rank-2 !torch.vtensor of integers");
      auto v = readLiteral(lit, *tys[i]);
      if (failed(v))
        return failure();
      vals[i] = std::move(*v);
    }

    lutnn::LutllmLayer l;
    l.name = f.getName();
    l.rows = xTy->shape[0];
    l.ca = tys[0]->shape[0];
    l.v = tys[0]->shape[1];
    l.outFeatures = tys[1]->shape[0];
    l.groups = tys[1]->shape[1];
    l.cw = tys[2]->shape[1];
    l.actBits = xTy->width;
    l.prodBits = tys[2]->width;
    l.accBits = yTy->width;
    l.codebook = vals[0];
    l.weightAssign = vals[1];
    l.products = vals[2];

    if (l.rows != 1)
      return op->emitError("rows must be 1: the engine takes one row");
    if (xTy->shape[1] != l.groups * l.v)
      return op->emitError() << "x has " << xTy->shape[1] << " columns but groups * v = "
                             << l.groups * l.v;
    if (tys[2]->shape[0] != l.ca)
      return op->emitError("products must have one row per activation centroid");
    if (yTy->shape[1] != l.outFeatures)
      return op->emitError("the result width must be the number of weight rows");
    if (tys[0]->width != l.actBits)
      return op->emitError("the codebook must have the element type of x");

    auto fits = [](int64_t value, unsigned bits) {
      int64_t lo = -(int64_t(1) << (bits - 1)), hi = (int64_t(1) << (bits - 1)) - 1;
      return value >= lo && value <= hi;
    };
    for (int64_t w : l.weightAssign)
      if (w < 0 || w >= l.cw)
        return op->emitError("weight_assignment entries must be in [0, cw)");
    for (int64_t c : l.codebook)
      if (!fits(c, l.actBits))
        return op->emitError("codebook entries must fit the activation width");
    for (int64_t p : l.products)
      if (!fits(p, l.prodBits))
        return op->emitError("products entries must fit their width");
    int64_t maxAbsSum = l.groups * ((int64_t(1) << (l.prodBits - 1)) - 1);
    if (l.accBits > 63 || !fits(maxAbsSum, l.accBits) || !fits(-maxAbsSum, l.accBits))
      return op->emitError() << "the result width " << l.accBits
                             << " is too narrow: groups*max(|products|) = " << maxAbsSum;

    OpBuilder b(f);
    lutnn::createLutllmFunc(b, f.getLoc(), l);
    f.erase();
    return success();
  }
};

} // namespace
