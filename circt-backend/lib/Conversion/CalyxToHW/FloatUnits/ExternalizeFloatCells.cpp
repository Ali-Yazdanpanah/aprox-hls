//===- ExternalizeFloatCells.cpp - calyx-externalize-float-cells ---------===//
//
// PASS CONTRACT
//
//   NAME        calyx-externalize-float-cells         SCOPE   module
//   INPUT       Calyx components that may hold calyx.ieee754.mul / .add /
//               .intToFp / .fpToIntR cells (NOT .fpToInt: it hardcodes a
//               rounding mode and drops its overflow flag, which is wrong for
//               fpga.quantize; see InstantiateFloatUnits.cpp's NEW UNIT note).
//   OUTPUT      The same components with those cells removed and their ports
//               promoted to component ports: the units become external to the
//               component, the way an external memory is.
//   WHY         CIRCT's --lower-calyx-to-hw converts a fixed list of core
//               primitives and refuses the rest ("couldn't convert to core
//               primitive"); the IEEE-754 cells are meant to be Verilog that
//               lives outside the design (HardFloat, through Calyx's std_mulFN /
//               std_addFN). Promoting the ports lets CIRCT lower everything else
//               unchanged; hw-instantiate-float-units puts the units back.
//
//   PORTS       For a cell named `u`, every port except clk and reset becomes a
//               port of the component named `u_<port>`, with the direction
//               reversed (a cell input, which the design drives, is a component
//               OUTPUT; a cell output, which the design reads, is a component
//               INPUT). The new ports carry no attributes: the cell's `go` and
//               `done` are ordinary signals on the component, not its own. The
//               component's existing ports are unchanged and stay first.
//               clk and reset are not promoted: the wrapper connects the unit's
//               clock and reset itself, so the assignments to them (from
//               calyx-clk-insertion / calyx-reset-insertion, if they ran) are
//               removed with the cell.
//   RECORD      The promoted units are listed in the module attribute
//               `lutnn.float_units` ({component, unit, kind}), which is what
//               hw-instantiate-float-units reads.
//   FAILURE     An IEEE-754 cell other than mul, add, intToFp or fpToIntR:
//               there is no unit for it.
//   LEGALITY    After the pass no IEEE-754 cell remains. Components without such
//               cells are not touched.
//   NOT DONE    Nothing is generated for the units themselves.
//
//===----------------------------------------------------------------------===//
#include "Conversion/CalyxToHW/CalyxToHW.h"

#include "circt/Dialect/Calyx/CalyxOps.h"
#include "mlir/IR/BuiltinOps.h"

using namespace mlir;
using namespace circt;

namespace mlir {
#define GEN_PASS_DEF_CALYXEXTERNALIZEFLOATCELLS
#include "Conversion/Passes.h.inc"
} // namespace mlir

namespace {

/// "mul", "add", "i2f" or "f2i" for a supported IEEE-754 cell.
std::optional<StringRef> floatKind(Operation *op) {
  if (isa<calyx::MulFOpIEEE754>(op))
    return "mul";
  if (isa<calyx::AddFOpIEEE754>(op))
    return "add";
  if (isa<calyx::IntToFpOpIEEE754>(op))
    return "i2f";
  if (isa<calyx::FpToIntROpIEEE754>(op))
    return "f2i";
  return std::nullopt;
}

bool isIeee754Cell(Operation *op) {
  return op->getName().getStringRef().starts_with("calyx.ieee754");
}

calyx::Direction reversed(calyx::Direction d) {
  return d == calyx::Direction::Input ? calyx::Direction::Output
                                      : calyx::Direction::Input;
}

struct CalyxExternalizeFloatCells
    : mlir::impl::CalyxExternalizeFloatCellsBase<CalyxExternalizeFloatCells> {
  using CalyxExternalizeFloatCellsBase::CalyxExternalizeFloatCellsBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *ctx = &getContext();
    OpBuilder builder(ctx);

    SmallVector<Attribute> records;
    if (auto existing = module->getAttrOfType<ArrayAttr>(kFloatUnitsAttr))
      llvm::append_range(records, existing);

    for (auto comp : llvm::make_early_inc_range(module.getOps<calyx::ComponentOp>())) {
      Block *oldBody = comp.getBodyBlock();

      SmallVector<Operation *> cells;
      for (Operation &op : *oldBody) {
        if (!isIeee754Cell(&op))
          continue;
        if (!floatKind(&op)) {
          op.emitError("no external unit for this floating-point cell "
                       "(only calyx.ieee754.mul, .add, .intToFp and .fpToIntR have one)");
          return signalPassFailure();
        }
        cells.push_back(&op);
      }
      if (cells.empty())
        continue;

      // The new component's ports: the old ones, then each cell's promoted ports.
      SmallVector<calyx::PortInfo> ports = comp.getPortInfo();
      // For each cell, the name of each of its ports on the new component, or
      // empty for a port that is not promoted (clk, reset).
      SmallVector<SmallVector<std::string>> promotedName;
      for (Operation *cell : cells) {
        auto iface = cast<calyx::CellInterface>(cell);
        std::string unit = iface.instanceName().str();
        SmallVector<std::string> names;
        for (const calyx::PortInfo &port : iface.getPortInfo()) {
          StringRef name = port.name.getValue();
          if (name == "clk" || name == "reset") {
            names.push_back("");
            continue;
          }
          names.push_back(unit + "_" + name.str());
          ports.push_back(calyx::PortInfo{builder.getStringAttr(unit + "_" + name),
                                          port.type, reversed(port.direction),
                                          DictionaryAttr::get(ctx, {})});
        }
        promotedName.push_back(std::move(names));
        records.push_back(builder.getDictionaryAttr(
            {builder.getNamedAttr("component", comp.getSymNameAttr()),
             builder.getNamedAttr("unit", builder.getStringAttr(unit)),
             builder.getNamedAttr("kind", builder.getStringAttr(*floatKind(cell)))}));
      }

      // A new component with the wider interface, holding the old body.
      builder.setInsertionPoint(comp);
      auto newComp = calyx::ComponentOp::create(builder, comp.getLoc(), comp.getSymNameAttr(), ports);
      Block *newBody = newComp.getBodyBlock();
      newBody->clear(); // the builder's empty wires/control; the old ones move in
      auto argumentOf = [&](calyx::ComponentOp c, StringRef name) -> Value {
        for (auto [i, n] : llvm::enumerate(c.getPortNames()))
          if (cast<StringAttr>(n).getValue() == name)
            return c.getBodyBlock()->getArgument(i);
        llvm_unreachable("component port not found");
      };
      for (auto [i, n] : llvm::enumerate(comp.getPortNames()))
        oldBody->getArgument(i).replaceAllUsesWith(
            argumentOf(newComp, cast<StringAttr>(n).getValue()));
      newBody->getOperations().splice(newBody->end(), oldBody->getOperations());
      for (NamedAttribute attr : comp->getDiscardableAttrs())
        newComp->setAttr(attr.getName(), attr.getValue());

      // Reconnect every use of a cell port to the component port, and drop the
      // assignments to the clock and reset of a cell that no longer exists.
      for (auto [cell, names] : llvm::zip(cells, promotedName)) {
        for (auto [i, name] : llvm::enumerate(names)) {
          Value port = cell->getResult(i);
          if (!name.empty()) {
            port.replaceAllUsesWith(argumentOf(newComp, name));
            continue;
          }
          for (Operation *user : llvm::make_early_inc_range(port.getUsers())) {
            auto assign = dyn_cast<calyx::AssignOp>(user);
            if (!assign || assign.getDest() != port) {
              user->emitError("unexpected use of a floating-point cell's clock or reset");
              return signalPassFailure();
            }
            assign.erase();
          }
        }
        cell->erase();
      }
      comp.erase();
    }

    if (!records.empty())
      module->setAttr(kFloatUnitsAttr, builder.getArrayAttr(records));
  }
};

} // namespace
