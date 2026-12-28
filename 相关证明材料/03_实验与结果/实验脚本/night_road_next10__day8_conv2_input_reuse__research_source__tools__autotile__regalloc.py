"""Static vector register allocation with liveness, pins, spill/reload and fixed registers."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable


class AllocationError(RuntimeError):
    pass


@dataclass(frozen=True)
class VReg:
    name: str
    fixed: int | None = None


@dataclass
class VecOp:
    text: str
    defs: tuple[VReg, ...] = ()
    uses: tuple[VReg, ...] = ()
    tag: str = ""


@dataclass
class Allocation:
    lines: list[str] = field(default_factory=list)
    spills: int = 0
    reloads: int = 0
    max_live: int = 0
    slots: int = 0
    assignments: dict[str, int] = field(default_factory=dict)
    intervals: dict[str, list[int]] = field(default_factory=dict)


def allocate(ops: Iterable[VecOp], nregs: int = 8, spill_base: str = "spill") -> Allocation:
    """Linear-scan allocation.  A dying input may share the destination register.

    Spills are 16-byte LVB/SVB round trips.  The caller must declare spill_base with
    EPV_SVB_TAIL padding when Allocation.slots is non-zero.
    """
    ops = list(ops)
    if nregs < 2:
        raise AllocationError("at least two vector registers are required")
    constraints: dict[str, int] = {}
    last_use: dict[str, int] = {}
    first_def: dict[str, int] = {}
    for index, op in enumerate(ops):
        for reg in op.uses:
            last_use[reg.name] = index
        for reg in op.defs:
            first_def.setdefault(reg.name, index)
            last_use.setdefault(reg.name, index)
            if reg.fixed is not None:
                if not 0 <= reg.fixed < nregs:
                    raise AllocationError(f"{reg.name}: fixed register v{reg.fixed} outside 0..{nregs-1}")
                old = constraints.get(reg.name)
                if old is not None and old != reg.fixed:
                    raise AllocationError(f"{reg.name}: conflicting fixed registers v{old}/v{reg.fixed}")
                constraints[reg.name] = reg.fixed
    for op in ops:
        for reg in op.uses:
            if reg.name in constraints and reg.fixed not in (None, constraints[reg.name]):
                raise AllocationError(f"{reg.name}: use pin conflicts with definition pin")

    result = Allocation()
    active: dict[int, tuple[VReg, int]] = {}  # physical -> (virtual,next use)
    mapping: dict[str, int] = {}
    slots: dict[str, int] = {}

    def expire(index: int) -> None:
        for physical, (vreg, next_use) in list(active.items()):
            if next_use < index:
                active.pop(physical, None)
                mapping.pop(vreg.name, None)

    def free_regs() -> list[int]:
        return [r for r in range(nregs) if r not in active]

    def spill_value(vreg: VReg, physical: int, index: int) -> None:
        slot = slots.setdefault(vreg.name, len(slots))
        result.lines.append(f"epv_svb({physical}, {slot * 16}, (uint32_t)(uintptr_t){spill_base});")
        result.spills += 1
        active.pop(physical, None)
        mapping.pop(vreg.name, None)

    def make_room(index: int, protected: set[str], preferred: int | None = None) -> int:
        expire(index)
        if preferred is not None:
            occupant = active.get(preferred)
            if occupant and occupant[0].name in protected:
                raise AllocationError(f"fixed v{preferred} is occupied by a live input at op {index}")
            if occupant:
                spill_value(occupant[0], preferred, index)
            if preferred not in active:
                return preferred
        free = free_regs()
        if free:
            return free[0]
        candidates = [(next_use, physical, vreg) for physical, (vreg, next_use)
                      in active.items() if vreg.name not in protected
                       and vreg.name not in constraints and next_use > index]
        if not candidates:
            raise AllocationError(f"vector register pressure at op {index}: no spillable value")
        _, physical, vreg = max(candidates, key=lambda row: (row[0], row[1]))
        spill_value(vreg, physical, index)
        return physical

    for index, op in enumerate(ops):
        expire(index)
        for vreg in op.uses:
            if vreg.name in mapping:
                continue
            physical = make_room(index, {u.name for u in op.uses},
                                 constraints.get(vreg.name))
            result.lines.append(f"epv_lvb({physical}, {slots[vreg.name] * 16}, "
                                f"(uint32_t)(uintptr_t){spill_base});")
            result.reloads += 1
            mapping[vreg.name] = physical
            active[physical] = (vreg, last_use[vreg.name])
        protected = {u.name for u in op.uses}
        replaced_inputs = []
        for vreg in op.defs:
            # A read/modify/write vector op keeps the same virtual value and
            # physical register (including when it is pinned).
            if vreg.name in mapping:
                physical = mapping[vreg.name]
                pin = constraints.get(vreg.name)
                if pin is not None and physical != pin:
                    raise AllocationError(f"{vreg.name}: in-place op cannot honour fixed v{pin}")
                result.assignments.setdefault(vreg.name, physical)
                continue
            # In-place operations are legal: EX reads old VRF and writes on completion.
            dying = [physical for physical, (old, next_use) in active.items()
                     if old.name in protected and next_use == index]
            if dying and constraints.get(vreg.name) is None:
                physical = dying[0]
                old = active[physical][0]
                replaced_inputs.append(old)
            else:
                physical = make_room(index, protected, constraints.get(vreg.name))
            mapping[vreg.name] = physical
            active[physical] = (vreg, last_use[vreg.name])
            result.assignments.setdefault(vreg.name, physical)
        rendered = op.text
        for vreg in op.uses + op.defs:
            if vreg.name not in mapping:
                raise AllocationError(f"internal error: {vreg.name} was not allocated")
            rendered = rendered.replace("{" + vreg.name + "}", str(mapping[vreg.name]))
        result.lines.append(rendered)
        for old in replaced_inputs:
            if old.name not in op.defs:
                mapping.pop(old.name, None)
        result.max_live = max(result.max_live, len(active))
        for vreg in op.uses:
            if last_use[vreg.name] == index and vreg.name not in op.defs:
                physical = mapping.pop(vreg.name, None)
                if physical is not None:
                    active.pop(physical, None)
    result.slots = len(slots)
    result.intervals = {name: [first_def[name], last_use[name]] for name in first_def}
    return result
