//===- CentroidLinearSpec.h - the lutnn.centroid_linear_lutllm spec op -----===//
//
// The attribute layout of the (deliberately unregistered) spec op, read and
// validated in one place so every lowering of it accepts exactly the same ops.
// Attribute layout: see ConvertCentroidLinearLutllmToHW.cpp.
//
//===----------------------------------------------------------------------===//
#ifndef LUTNN_CENTROIDLINEARSPEC_H
#define LUTNN_CENTROIDLINEARSPEC_H

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Operation.h"
#include "mlir/Support/LLVM.h"

#include <optional>

namespace mlir::lutnn {

constexpr llvm::StringLiteral kCentroidLinearOpName = "lutnn.centroid_linear_lutllm";

/// Reads and validates every attribute up front -- the same rigor a real
/// ODS verifier would give, just invoked explicitly since this op is
/// unregistered. Emits a real diagnostic and returns failure on anything
/// malformed.
struct CentroidLinearSpec {
  StringRef symName;
  int64_t groups, v, ca, cw, outFeatures, actBits, prodBits, accBits;
  ArrayRef<int64_t> codebook, weightAssign, products;

  static FailureOr<CentroidLinearSpec> read(Operation *op) {
    CentroidLinearSpec s{};
    auto getInt = [&](StringRef name) -> std::optional<int64_t> {
      auto attr = op->getAttrOfType<IntegerAttr>(name);
      if (!attr) {
        op->emitError() << "missing integer attribute '" << name << "'";
        return std::nullopt;
      }
      return attr.getInt();
    };
    auto symNameAttr = op->getAttrOfType<StringAttr>("sym_name");
    if (!symNameAttr)
      return op->emitError("missing 'sym_name' attribute"), failure();
    s.symName = symNameAttr.getValue();

    for (auto &&[name, slot] : {
             std::pair<StringRef, int64_t *>{"groups", &s.groups},
             {"v", &s.v},
             {"ca", &s.ca},
             {"cw", &s.cw},
             {"out_features", &s.outFeatures},
             {"act_bits", &s.actBits},
             {"prod_bits", &s.prodBits},
             {"acc_bits", &s.accBits},
         }) {
      auto val = getInt(name);
      if (!val)
        return failure();
      *slot = *val;
    }
    if (s.groups <= 0 || s.v <= 0 || s.ca <= 0 || s.cw <= 0 ||
        s.outFeatures <= 0 || s.actBits <= 0 || s.prodBits <= 0 ||
        s.accBits <= 0)
      return op->emitError(
                 "groups, v, ca, cw, out_features, act_bits, prod_bits, "
                 "and acc_bits must all be positive"),
             failure();

    auto getArr = [&](StringRef name, int64_t expected) -> LogicalResult {
      auto attr = op->getAttrOfType<DenseI64ArrayAttr>(name);
      if (!attr)
        return op->emitError() << "missing dense i64 array attribute '"
                                << name << "'";
      if ((int64_t)attr.size() != expected)
        return op->emitError()
               << name << " must have " << expected << " entries, got "
               << attr.size();
      return success();
    };
    if (failed(getArr("activation_codebook", s.ca * s.v)) ||
        failed(getArr("weight_assignment", s.outFeatures * s.groups)) ||
        failed(getArr("products", s.ca * s.cw)))
      return failure();
    s.codebook = op->getAttrOfType<DenseI64ArrayAttr>("activation_codebook")
                     .asArrayRef();
    s.weightAssign =
        op->getAttrOfType<DenseI64ArrayAttr>("weight_assignment").asArrayRef();
    s.products =
        op->getAttrOfType<DenseI64ArrayAttr>("products").asArrayRef();

    for (int64_t w : s.weightAssign)
      if (w < 0 || w >= s.cw)
        return op->emitError("weight_assignment entries must be in [0, cw)"),
               failure();

    auto fitsSigned = [](int64_t value, int64_t bits) {
      int64_t lo = -(int64_t(1) << (bits - 1));
      int64_t hi = (int64_t(1) << (bits - 1)) - 1;
      return value >= lo && value <= hi;
    };
    for (int64_t c : s.codebook)
      if (!fitsSigned(c, s.actBits))
        return op->emitError(
                   "activation_codebook entries must fit signed act_bits"),
               failure();
    for (int64_t p : s.products)
      if (!fitsSigned(p, s.prodBits))
        return op->emitError("products entries must fit signed prod_bits"),
               failure();

    int64_t maxAbsSum = s.groups * ((int64_t(1) << (s.prodBits - 1)) - 1);
    if (!fitsSigned(maxAbsSum, s.accBits) || !fitsSigned(-maxAbsSum, s.accBits))
      return op->emitError()
                 << "acc_bits is too narrow: groups*max(|products|) = "
                 << maxAbsSum << " does not fit a signed " << s.accBits
                 << "-bit value",
             failure();

    return s;
  }
};


} // namespace mlir::lutnn

#endif // LUTNN_CENTROIDLINEARSPEC_H
