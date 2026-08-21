"""The ``lutnn`` dialect: a trained, quantized LUT-based neural network as MLIR.

v1 is deliberately one op. ``lutnn.lut`` is a neuron: a truth table over its few
low-bit inputs. Connectivity is SSA dataflow -- a neuron's sparse fan-in is simply
which prior results are passed as its operands. See ``docs/lutnn-dialect-spec.md``.

The op is a real xDSL IRDL definition with a verifier, so a network built from it
is validated (table size and value range) before it is ever lowered.
"""

from __future__ import annotations

from xdsl.dialects.builtin import DenseArrayBase, IntegerType, i32
from xdsl.ir import Dialect, Operation, SSAValue
from xdsl.irdl import IRDLOperation, attr_def, irdl_op_definition, result_def, var_operand_def
from xdsl.utils.exceptions import VerifyException

__all__ = ["Lutnn", "LutOp"]


@irdl_op_definition
class LutOp(IRDLOperation):
    """``%out = lutnn.lut(%in0, ...) {table = array<i32: ...>} : (iB, ...) -> iW``.

    The address is the concatenation of the inputs with ``inputs[0]`` as the
    least-significant field; ``out = table[address]``.
    """

    name = "lutnn.lut"

    inputs = var_operand_def(IntegerType)
    table = attr_def(DenseArrayBase)
    out = result_def(IntegerType)

    def __init__(
        self,
        inputs: list[SSAValue | Operation],
        table_values: list[int],
        out_width: int,
    ) -> None:
        super().__init__(
            operands=[list(inputs)],
            result_types=[IntegerType(out_width)],
            attributes={"table": DenseArrayBase.from_list(i32, list(table_values))},
        )

    @property
    def addr_bits(self) -> int:
        return sum(t.width.data for t in self.inputs.types)

    @property
    def out_width(self) -> int:
        assert isinstance(self.out.type, IntegerType)
        return self.out.type.width.data

    def table_values(self) -> tuple[int, ...]:
        vals = self.table.get_values()
        return tuple(int(v) for v in vals)

    def verify_(self) -> None:
        if len(self.inputs) == 0:
            raise VerifyException("lutnn.lut needs at least one input")
        expected = 1 << self.addr_bits
        vals = self.table_values()
        if len(vals) != expected:
            raise VerifyException(
                f"lutnn.lut table has {len(vals)} entries, expected {expected} "
                f"for {self.addr_bits} address bits"
            )
        limit = 1 << self.out_width
        for i, v in enumerate(vals):
            if not (0 <= v < limit):
                raise VerifyException(
                    f"lutnn.lut table entry {i} = {v} does not fit unsigned i{self.out_width}"
                )


Lutnn = Dialect("lutnn", [LutOp])
