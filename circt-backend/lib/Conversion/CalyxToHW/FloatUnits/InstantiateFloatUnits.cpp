//===- InstantiateFloatUnits.cpp - hw-instantiate-float-units -------------===//
//
// PASS CONTRACT
//
//   NAME        hw-instantiate-float-units            SCOPE   module
//   INPUT       hw.modules produced by --lower-calyx-to-hw from components that
//               calyx-externalize-float-cells had promoted units out of, and the
//               module attribute `lutnn.float_units` it wrote.
//   OUTPUT      For each such component `C`: the lowered module renamed `C_core`,
//               and a NEW module `C` with the component's ORIGINAL interface that
//               instantiates `C_core` and its float units and wires them together.
//               Callers, and the design's outside, see the module they expect.
//   UNITS       hw.module.extern `std_mulFN` / `std_addFN` / `std_intToFp` /
//               `std_fpToIntR`, the names of Calyx's library primitives (the last
//               is this project's own: see below). Their ports are those of the
//               Verilog wrappers in Calyx's primitives/float (mulFN.sv, addFN.sv,
//               intToFp.sv):
//                 mul/add  in  clk, reset, go, control[, subOp], left, right,
//                              roundingMode (3 bits: HardFloat's own encoding)
//                          out out, exceptionFlags, done
//                 i2f      in  clk, reset, go, in, signedIn
//                          out out, done
//                 f2i      in  clk, reset, go, signedOut, roundingMode (1 bit:
//                              0 = nearest_even, 1 = away_from_zero), in
//                          out out, overflow, done
//               all data ports 32 bit (f32 or i32). Every wrapper's own `intWidth`/
//               `expWidth`/`sigWidth`/`floatWidth` parameters are left at their
//               defaults (f32, i32): a narrower integer (e.g. fpga.dequantize's
//               accumulator, fpga.quantize's result) is sign/zero-extended up to
//               i32 or truncated down from it by the pattern that builds the
//               group, not by varying the extern's own ports -- this keeps one
//               fixed extern shape per kind, matching how mul/add already work.
//   NEW UNIT    `std_fpToIntR` is NOT a stock Calyx primitive: Calyx's own
//               fpToInt.sv hardcodes roundingMode to round_minMag (truncate) with
//               no port to change it, hardcodes signedOut to 1 regardless of its
//               own signedOut input, and leaves intExceptionFlags unconnected (no
//               overflow signal). fpga.quantize needs a real choice of rounding
//               mode and real saturation, both of which HardFloat's recFNToIN
//               already computes correctly; std_fpToIntR only wires those ports
//               through instead of hardcoding them. Verified in simulation against
//               a real IEEE-754 reference (both rounding modes, exact ties,
//               saturation in both directions, signed and unsigned output) using
//               the actual HardFloat Verilog, fetched for that verification only.
//   WIRING      A unit's inputs come from the core's promoted outputs
//               `<unit>_<port>`, its outputs go to the core's promoted inputs, and
//               its clock and reset are the wrapper's own.
//   NOT DONE    Nothing is generated for the units: mulFN.sv / addFN.sv /
//               intToFp.sv and the HardFloat library they include must be
//               supplied when the design is compiled, same as before. fpToIntR.sv
//               is this project's own and does not exist upstream in Calyx at
//               all yet, so it must be supplied from this project, not fetched.
//               Nothing is simulated here.
//   FAILURE     A recorded component with no hw.module (run after
//               --lower-calyx-to-hw), or a core missing a promoted port.
//   LEGALITY    The attribute is removed once its units are instantiated.
//
//===----------------------------------------------------------------------===//
#include "Conversion/CalyxToHW/CalyxToHW.h"

#include "circt/Dialect/HW/HWDialect.h"
#include "circt/Dialect/HW/HWOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/StringMap.h"

using namespace mlir;
using namespace circt;

namespace mlir {
#define GEN_PASS_DEF_HWINSTANTIATEFLOATUNITS
#include "Conversion/Passes.h.inc"
} // namespace mlir

namespace {

struct Unit {
  std::string name; // instance name, and the prefix of the core's ports
  std::string kind; // "mul", "add", "i2f" (std_intToFp) or "f2i" (std_fpToIntR)
};

/// One port of a float unit: its name on the Verilog wrapper, its width, and its
/// name on the Calyx cell (and so on the core's promoted port) when that differs.
struct UnitPort {
  StringRef name;
  unsigned width;
  StringRef cellName = "";
  StringRef onCell() const { return cellName.empty() ? name : cellName; }
};

/// The wrapper's ports (Calyx primitives/float/{mulFN,addFN,intToFp}.sv, and
/// this project's own fpToIntR.sv -- see the pass's NEW UNIT note above).
SmallVector<UnitPort> unitInputs(StringRef kind) {
  SmallVector<UnitPort> in = {{"clk", 1}, {"reset", 1}, {"go", 1}};
  if (kind == "mul" || kind == "add") {
    in.push_back({"control", 1});
    if (kind == "add")
      in.push_back({"subOp", 1});
    in.push_back({"left", 32});
    in.push_back({"right", 32});
    in.push_back({"roundingMode", 3});
  } else if (kind == "i2f") {
    in.push_back({"in", 32});
    in.push_back({"signedIn", 1});
  } else if (kind == "f2i") {
    in.push_back({"signedOut", 1});
    in.push_back({"roundingMode", 1});
    in.push_back({"in", 32});
  }
  return in;
}
SmallVector<UnitPort> unitOutputs(StringRef kind) {
  if (kind == "i2f")
    return {{"out", 32}, {"done", 1}};
  if (kind == "f2i")
    return {{"out", 32}, {"overflow", 1}, {"done", 1}};
  // mul/add: the wrapper's port is `exceptionFlags`; CIRCT's cell calls it
  // `exceptionalFlags`.
  return {{"out", 32}, {"exceptionFlags", 5, "exceptionalFlags"}, {"done", 1}};
}

std::string externName(StringRef kind) {
  if (kind == "mul")
    return "std_mulFN";
  if (kind == "add")
    return "std_addFN";
  if (kind == "i2f")
    return "std_intToFp";
  if (kind == "f2i")
    return "std_fpToIntR";
  llvm_unreachable("unknown float unit kind");
}

hw::PortInfo port(OpBuilder &b, StringRef name, Type type, hw::ModulePort::Direction dir) {
  return hw::PortInfo{{b.getStringAttr(name), type, dir}};
}

/// The hw.module.extern for a kind of unit, created once.
hw::HWModuleExternOp getOrCreateExtern(ModuleOp module, OpBuilder &b, StringRef kind) {
  std::string name = externName(kind);
  if (auto existing = module.lookupSymbol<hw::HWModuleExternOp>(name))
    return existing;
  SmallVector<hw::PortInfo> ports;
  for (UnitPort p : unitInputs(kind))
    ports.push_back(port(b, p.name, b.getIntegerType(p.width), hw::ModulePort::Direction::Input));
  for (UnitPort p : unitOutputs(kind))
    ports.push_back(port(b, p.name, b.getIntegerType(p.width), hw::ModulePort::Direction::Output));
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(module.getBody());
  return hw::HWModuleExternOp::create(b, module.getLoc(), b.getStringAttr(name), ports);
}

struct HWInstantiateFloatUnits
    : mlir::impl::HWInstantiateFloatUnitsBase<HWInstantiateFloatUnits> {
  using HWInstantiateFloatUnitsBase::HWInstantiateFloatUnitsBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto records = module->getAttrOfType<ArrayAttr>(kFloatUnitsAttr);
    if (!records)
      return;
    OpBuilder b(&getContext());

    // Components in the order they were recorded, each with its units.
    SmallVector<std::string> order;
    llvm::StringMap<SmallVector<Unit>> unitsOf;
    for (Attribute rec : records) {
      auto dict = cast<DictionaryAttr>(rec);
      std::string component = cast<StringAttr>(dict.get("component")).getValue().str();
      if (!unitsOf.count(component))
        order.push_back(component);
      unitsOf[component].push_back({cast<StringAttr>(dict.get("unit")).getValue().str(),
                                    cast<StringAttr>(dict.get("kind")).getValue().str()});
    }

    for (const std::string &name : order) {
      auto core = module.lookupSymbol<hw::HWModuleOp>(name);
      if (!core) {
        module.emitError() << "no hw.module @" << name
                           << " for its float units; run after --lower-calyx-to-hw";
        return signalPassFailure();
      }
      if (failed(wrap(module, b, core, name, unitsOf[name])))
        return signalPassFailure();
    }
    module->removeAttr(kFloatUnitsAttr);
  }

  LogicalResult wrap(ModuleOp module, OpBuilder &b, hw::HWModuleOp core, StringRef name,
                     ArrayRef<Unit> units) {
    Location loc = core.getLoc();

    // The core's ports that are really the units' (`<unit>_<port>`, not clk/reset).
    llvm::StringSet<> promoted;
    for (const Unit &u : units) {
      for (UnitPort p : unitInputs(u.kind))
        if (p.name != "clk" && p.name != "reset")
          promoted.insert(u.name + "_" + p.onCell().str());
      for (UnitPort p : unitOutputs(u.kind))
        promoted.insert(u.name + "_" + p.onCell().str());
    }

    // The wrapper keeps the component's original interface.
    SmallVector<hw::PortInfo> corePorts = core.getPortList();
    SmallVector<hw::PortInfo> wrapperPorts;
    for (const hw::PortInfo &p : corePorts)
      if (!promoted.contains(p.getName()))
        wrapperPorts.push_back(hw::PortInfo{{p.name, p.type, p.dir}});
    for (const Unit &u : units)
      for (UnitPort up : unitInputs(u.kind))
        if (up.name == "clk" || up.name == "reset")
          continue;
        else if (!llvm::any_of(corePorts, [&](const hw::PortInfo &p) {
                   return p.getName() == u.name + "_" + up.onCell().str();
                 }))
          return core.emitError() << "the lowered module has no port '" << u.name << "_"
                                  << up.onCell() << "' for its float unit";

    // The core keeps the lowered logic under a new name; the wrapper takes its.
    SymbolTable::setSymbolName(core, (name + "_core").str());

    b.setInsertionPoint(core);
    hw::HWModuleOp::create(
        b, loc, b.getStringAttr(name), hw::ModulePortInfo(wrapperPorts),
        [&](OpBuilder &bb, hw::HWModulePortAccessor &ports) {
          Value clk = ports.getInput("clk"), reset = ports.getInput("reset");

          // The units first, with placeholder operands: a unit and the core feed
          // each other, so one of them has to exist before the other's inputs do.
          struct Placed {
            hw::InstanceOp inst;
            SmallVector<Operation *> placeholders;
            SmallVector<StringRef> inputNames;
          };
          SmallVector<Placed> placed;
          for (const Unit &u : units) {
            hw::HWModuleExternOp ext = getOrCreateExtern(module, b, u.kind);
            Placed pl;
            SmallVector<Value> operands;
            for (UnitPort up : unitInputs(u.kind)) {
              if (up.name == "clk") { operands.push_back(clk); pl.placeholders.push_back(nullptr); }
              else if (up.name == "reset") { operands.push_back(reset); pl.placeholders.push_back(nullptr); }
              else {
                auto zero = hw::ConstantOp::create(bb, loc, bb.getIntegerType(up.width), 0);
                operands.push_back(zero);
                pl.placeholders.push_back(zero);
              }
              pl.inputNames.push_back(up.name);
            }
            pl.inst = hw::InstanceOp::create(bb, loc, ext, bb.getStringAttr(u.name), operands);
            placed.push_back(std::move(pl));
          }

          // The core: an input is the wrapper's, or a unit's output.
          SmallVector<Value> coreOperands;
          for (const hw::PortInfo &p : corePorts) {
            if (!p.isInput())
              continue;
            if (!promoted.contains(p.getName())) {
              coreOperands.push_back(ports.getInput(p.getName()));
              continue;
            }
            // `<unit>_<port>`: find the unit and its output.
            Value value;
            for (auto [u, pl] : llvm::zip(units, placed))
              for (auto [k, out] : llvm::enumerate(unitOutputs(u.kind)))
                if (p.getName() == u.name + "_" + out.onCell().str())
                  value = pl.inst.getResult(k);
            coreOperands.push_back(value);
          }
          auto coreInst = hw::InstanceOp::create(bb, loc, core, bb.getStringAttr("core"), coreOperands);

          // The core's outputs: the wrapper's, or a unit's input.
          size_t resultIndex = 0;
          for (const hw::PortInfo &p : corePorts) {
            if (!p.isOutput())
              continue;
            Value result = coreInst.getResult(resultIndex++);
            if (!promoted.contains(p.getName())) {
              ports.setOutput(p.getName(), result);
              continue;
            }
            for (auto [u, pl] : llvm::zip(units, placed))
              for (auto [k, inName] : llvm::enumerate(pl.inputNames))
                if (p.getName() == u.name + "_" + inName.str()) {
                  pl.inst->setOperand(k, result);
                  pl.placeholders[k]->erase();
                }
          }
        });
    return success();
  }
};

} // namespace
