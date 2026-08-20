"""Input-permutation (the "P" of NPN) equivalence for sharing neuron tables.

Two neuron tables are P-equivalent when one is the other with its input *fields*
permuted. For the neuron model that happens exactly when two neurons share the
same multiset of weights -- a common collision under a small weight alphabet.

Why this is worth a pass of its own: realizing one table from a P-equivalent one
costs only address rewiring (zero gates), yet a structural-hashing synthesizer
(Yosys strash / ABC) will *not* merge them -- permuted-input logic is a different
netlist, not an identical one. So P-sharing can drop below the floor that killed
plain identical-table sharing (which Yosys already did for free).

Scope of this first cut: input **field** permutation only. Input/output negation
(the "N"s in NPN) are a future extension -- they need inverters and a wider
search. Everything here is exact and deterministic.
"""

from __future__ import annotations

from itertools import permutations

__all__ = [
    "apply_field_perm",
    "canonical_table",
    "field_permutations",
    "npn_classes",
    "reindex",
    "transform_to",
]


def field_permutations(fan_in: int) -> list[tuple[int, ...]]:
    """All permutations of the ``fan_in`` input fields."""
    return list(permutations(range(fan_in)))


def apply_field_perm(addr: int, perm: tuple[int, ...], in_bits: int) -> int:
    """Rewire ``addr`` so output field ``i`` takes its bits from source field ``perm[i]``."""
    mask = (1 << in_bits) - 1
    out = 0
    for i, src in enumerate(perm):
        out |= ((addr >> (src * in_bits)) & mask) << (i * in_bits)
    return out


def reindex(table: tuple[int, ...], perm: tuple[int, ...], in_bits: int) -> tuple[int, ...]:
    """The table you get by feeding a ``perm``-rewired address into ``table``."""
    return tuple(table[apply_field_perm(a, perm, in_bits)] for a in range(len(table)))


def canonical_table(table: tuple[int, ...], fan_in: int, in_bits: int) -> tuple[int, ...]:
    """A representative of ``table``'s P-class: the lexicographically smallest reindex."""
    best: tuple[int, ...] | None = None
    for perm in field_permutations(fan_in):
        cand = reindex(table, perm, in_bits)
        if best is None or cand < best:
            best = cand
    assert best is not None
    return best


def transform_to(
    canonical: tuple[int, ...], table: tuple[int, ...], fan_in: int, in_bits: int
) -> tuple[int, ...]:
    """The field permutation ``p`` with ``reindex(canonical, p) == table``.

    Exists whenever ``table`` is in ``canonical``'s P-class (the field-permutation
    address maps form a group, so the orbit is reachable in both directions).
    """
    for perm in field_permutations(fan_in):
        if reindex(canonical, perm, in_bits) == table:
            return perm
    raise ValueError("table is not in the canonical's P-class")


def npn_classes(
    tables: list[tuple[int, ...]], fan_in: int, in_bits: int
) -> dict[tuple[int, ...], list[int]]:
    """Group table indices by P-class, keyed on the canonical representative."""
    classes: dict[tuple[int, ...], list[int]] = {}
    for i, t in enumerate(tables):
        classes.setdefault(canonical_table(t, fan_in, in_bits), []).append(i)
    return classes
