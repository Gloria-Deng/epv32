"""Explicit tile-space exploration and a traffic/operation cost model."""
from __future__ import annotations

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
from dataclasses import dataclass, asdict
import math
from typing import Any

from .ir import Graph, Layer, QUANT_KINDS


@dataclass(frozen=True)
class TileConfig:
    ic_tile_blocks: int = 1
    oc_tile: int = 4
    spatial_tile: int = 1
    packing: str = "pixel_major"
    loop_order: str = "k_ic_oc"
    weight_reuse: bool = False
    lane_pack: str = "nhwc16"
    input_tail: str = "gather"
    output_tail: str = "vector"

    def key(self) -> str:
        return "|".join(str(getattr(self, name)) for name in self.__dataclass_fields__)


def _unique(values):
    return sorted(set(values))


def board_convolution(layer: Layer, config: TileConfig, *, packed_rgb: bool, requested: str) -> str:
    if requested == "single" or config.lane_pack != "vmac16" or layer.kind != "conv2d":
        return "single"
    if (layer.stride != (1, 1) or layer.spatial_out[1] % 2 or layer.channels_out % 8
            or any(before or after for before, after in layer.pads)
            or not (packed_rgb or layer.channels_in % 4 == 0)):
        return "single"
    if (requested in ("auto", "wide") and layer.kernel == (3, 3) and layer.spatial_out[1] == 6
            and layer.channels_in == 16):
        return "wide"
    if (requested == "auto" and packed_rgb and layer.kernel == (3, 3)
            and layer.spatial_out[1] in (8, 10)):
        return "wide_rgb"


    if requested in ("auto", "sliding", "wide") and layer.kernel[1] > 1:
        return "sliding"
    return "paired"


def candidates_for(layer: Layer) -> list[TileConfig]:
    if layer.kind == "depthwise":
        if len(layer.spatial_in) == 1 and layer.channels_in % 4 == 0:
            return [TileConfig(weight_reuse=True, lane_pack="depthwise_vmac4")]
        return [TileConfig(lane_pack="depthwise_scalar", output_tail="scalar")]
    if layer.kind in QUANT_KINDS:
        cin_blocks = math.ceil(layer.channels_in / 16)
        ic_options = _unique([1, min(2, cin_blocks), cin_blocks])
        oc_options = [v for v in (1, 2, 4, 8, 16) if v <= max(4, math.ceil(layer.channels_out / 4) * 4)]
        spatial_options = [v for v in (1, 2, 4, 8) if v <= max(1, layer.positions)]
        result = []
        for lane in ("nhwc16", "oc4_ic4"):
            for ic in ic_options:
                for oc in oc_options:
                    for st in spatial_options:
                        for packing in ("pixel_major", "channel_major"):
                            for order in ("k_ic_oc", "oc_k_ic"):
                                reuses = (False, True) if lane == "nhwc16" and layer.positions > 1 and layer.kind != "fc" else (False,)
                                for reuse in reuses:
                                    for input_tail in ("gather", "zero_fill"):
                                        for output_tail in (("vector", "scalar") if lane == "nhwc16" else ("vector",)):
                                            if lane == "oc4_ic4" and (oc != 4 or st != 1 or reuse):
                                                continue


                                            result.append(TileConfig(ic, oc, st, packing, order,
                                                                      reuse, lane, input_tail, output_tail))

        if layer.kind != "fc" and layer.channels_out % 16 == 0 \
                and not any(a or b for a, b in layer.pads):
            result.append(TileConfig(1, 16, 1, "pixel_major", "k_ic_oc", False,
                                     "vmac16", "zero_fill" if layer.channels_in % 4 else "gather", "vector"))
        return result
    spatial_options = [1, 4] if layer.kind == "relu" else [v for v in (1, 2, 4, 8) if v <= max(1, layer.positions)]
    result = []
    for lane in ("nhwc16", "pixels4_channels4"):
        for st in spatial_options:
            if lane == "pixels4_channels4" and st != 4:
                continue
            for packing in ("pixel_major", "channel_major"):
                for tail in ("vector", "scalar"):
                    result.append(TileConfig(1, 4, st, packing, "k_ic_oc", False,
                                             lane, "gather", tail))
    return result


def _tile_sum(total: int, tile: int) -> int:
    return sum(min(tile, total - start) for start in range(0, total, tile))


def estimate(layer: Layer, cfg: TileConfig) -> dict[str, Any]:
    p = layer.positions
    cout = layer.channels_out
    quant = layer.kind in QUANT_KINDS
    if layer.kind == "depthwise":
        taps = math.prod(layer.kernel)
        if cfg.lane_pack == "depthwise_vmac4":
            groups = cout // 4
            valid = sum(0 <= pos * layer.stride[0] + tap - layer.pads[0][0] < layer.spatial_in[0]
                        for pos in range(p) for tap in range(taps))
            macs = valid * groups
            loads = (taps + 1 + p) * groups
            return dict(dot_ops=macs, dot_instruction="vmac4", weight_loads=taps * groups,
                        activation_loads=macs, scalar_pack_values=0, requant_ops=p * groups,
                        scalar_tail_values=0, spill_estimate=0,
                        estimated_cost_units=4 * loads + 3 * macs + 4 * p * groups,
                        weight_traffic_bytes=16 * taps * groups, activation_traffic_bytes=4 * macs)
        macs = p * cout * taps
        return dict(dot_ops=macs, dot_instruction="scalar", weight_loads=macs,
                    activation_loads=macs, scalar_pack_values=0, requant_ops=p * cout,
                    scalar_tail_values=0, spill_estimate=0, estimated_cost_units=3 * macs + 5 * p * cout,
                    weight_traffic_bytes=macs, activation_traffic_bytes=macs)
    if quant:
        k = math.prod(layer.kernel) if layer.kernel else 1
        if cfg.lane_pack == "vmac16":
            oc4, ic4 = math.ceil(cout / 4), math.ceil(layer.channels_in / 4)
            weight_loads = p * oc4 * k * ic4
            dots = weight_loads
            requant_ops = p * oc4


            partial_loads = p * (cout // 16) * k if layer.channels_in % 4 else 0
            packed_values = partial_loads * (layer.channels_in % 4)
            cost = weight_loads + 2 * dots + 3 * requant_ops + 2 * p * cout + packed_values
            return dict(dot_ops=dots, dot_instruction="vmac4", weight_loads=weight_loads,
                        activation_loads=0, scalar_pack_values=packed_values,
                        requant_ops=requant_ops, scalar_tail_values=0,
                        spill_estimate=0, estimated_cost_units=cost,
                        weight_traffic_bytes=weight_loads * 16,
                        activation_traffic_bytes=p * (cout // 16) * k * layer.channels_in)
        if cfg.lane_pack == "oc4_ic4":
            ic4 = math.ceil(layer.channels_in / 4)
            oc4 = math.ceil(cout / 4)
            weight_loads = p * oc4 * k * ic4
            activation_loads = 0
            pack_scalars = p * oc4 * k * ic4 * 16
            dots = p * oc4 * k * ic4
            op = "vmac4"
        else:
            ic = math.ceil(layer.channels_in / 16)
            oc_tiles = math.ceil(cout / cfg.oc_tile)
            spatial_tiles = math.ceil(p / cfg.spatial_tile)
            if cfg.weight_reuse:
                weight_loads = spatial_tiles * oc_tiles * k * ic * _tile_sum(cout, cfg.oc_tile)
                activation_loads = spatial_tiles * oc_tiles * k * ic * _tile_sum(p, cfg.spatial_tile)
            else:
                weight_loads = p * k * ic * cout
                activation_loads = p * k * ic * (_tile_sum(cout, cfg.oc_tile)
                                                 if cfg.loop_order == "oc_k_ic" else oc_tiles)
            pack_scalars = 0
            dots = p * cout * k * layer.channels_in // 16
            op = "vdot8"
        requant_ops = p * math.ceil(cout / 4)
        scalar_tail_values = p * (cout % 4) if cfg.output_tail == "scalar" and cout % 4 else 0
        cost = (4 * weight_loads + 4 * activation_loads + 2 * dots + 3 * requant_ops
                + pack_scalars + 6 * scalar_tail_values + 2 * p * cout)
        return dict(dot_ops=dots, dot_instruction=op, weight_loads=weight_loads,
                    activation_loads=activation_loads, scalar_pack_values=pack_scalars,
                    requant_ops=requant_ops, scalar_tail_values=scalar_tail_values,
                    spill_estimate=0, estimated_cost_units=cost,
                    weight_traffic_bytes=weight_loads * 16,
                    activation_traffic_bytes=activation_loads * 16 + pack_scalars)


    n = math.prod(layer.output_shape)
    if cfg.lane_pack == "pixels4_channels4":
        vectors = math.ceil(n / 16)
        pack_scalars = vectors * 16
        if layer.kind == "maxpool":
            pack_scalars *= math.prod(layer.kernel)
        cost = 2 * vectors + 3 * pack_scalars + 4 * vectors + n
        return dict(dot_ops=0, dot_instruction="", weight_loads=0, activation_loads=vectors,
                    scalar_pack_values=pack_scalars, requant_ops=0, scalar_tail_values=0,
                    spill_estimate=0, estimated_cost_units=cost,
                    weight_traffic_bytes=0, activation_traffic_bytes=pack_scalars)
    vectors = math.ceil(n / 16)
    loads = vectors
    if layer.kind == "maxpool":
        loads *= math.prod(layer.kernel)
    ops = vectors * (math.prod(layer.kernel) if layer.kind == "maxpool" else 1)
    cost = 4 * loads + ops + 4 * vectors + n
    return dict(dot_ops=0, dot_instruction="vmax8" if layer.kind == "maxpool" else "vrelu8",
                weight_loads=0, activation_loads=loads, scalar_pack_values=0,
                requant_ops=0, scalar_tail_values=0, spill_estimate=0,
                estimated_cost_units=cost, weight_traffic_bytes=0,
                activation_traffic_bytes=loads * 16)


def _pareto(rows: list[dict[str, Any]]) -> list[str]:
    objectives = ("estimated_cost_units", "weight_traffic_bytes", "activation_traffic_bytes")
    front = []
    for row in rows:
        dominated = False
        for other in rows:
            if other["id"] == row["id"]:
                continue
            le = all(other[k] <= row[k] for k in objectives)
            lt = any(other[k] < row[k] for k in objectives)
            if le and lt:
                dominated = True
                break
        if not dominated:
            front.append(row["id"])
    return front


def search(graph: Graph) -> dict[str, Any]:
    layers = []
    selected: dict[str, TileConfig] = {}
    total_candidates = 0
    for layer in graph.layers:
        rows = []
        for index, cfg in enumerate(candidates_for(layer)):
            metrics = estimate(layer, cfg)
            rows.append({"id": f"{layer.name}:{index:04d}", "layer": layer.name,
                         "config": asdict(cfg), **metrics,
                         "measured": False,
                         "cost_basis": "STATIC_TRAFFIC_OPERATION_ESTIMATE_NOT_CYCLES"})
        front = _pareto(rows)
        best = min(rows, key=lambda row: (row["estimated_cost_units"],
                                          row["config"]["lane_pack"] != "vmac16", row["id"]))
        cfg = TileConfig(**best["config"])
        selected[layer.name] = cfg
        total_candidates += len(rows)
        layers.append({"layer": layer.name, "kind": layer.kind,
                       "shape_in": list(layer.input_shape), "shape_out": list(layer.output_shape),
                       "candidate_count": len(rows), "selected_id": best["id"],
                       "selected_estimated_cost_units": best["estimated_cost_units"],
                       "pareto_ids": front, "candidates": rows,
                       "padding_and_tail_coverage": {
                           "spatial_padding": [list(p) for p in layer.pads],
                           "pad_value": layer.pad_value,
                           "input_channel_tail": layer.channels_in % 16,
                           "output_channel_tail": layer.channels_out % 4,
                           "svb_tail_bytes": 16,
                       }})
    return {"cost_model": "static traffic/operation units; NOT measured cycles",
            "measured": False, "candidate_count": total_candidates,
            "pareto_objectives": ["estimated_cost_units", "weight_traffic_bytes",
                                  "activation_traffic_bytes"],
            "selected": {name: asdict(cfg) for name, cfg in selected.items()},
            "layers": layers}

def rank_image8_first(*, registers=20):
    options = []
    for w, h in ((3, 3), (6, 2), (2, 6), (6, 3), (3, 6)):
        live = w*h + 2
        if live > registers:
            continue
        tiles = (6 // w) * (6 // h)
        reads = 4 * tiles * 9
        words = 4 * tiles * (w+2) * (h+2)
        options.append(dict(tile=f"{w}x{h}", live=live, reads=reads, input_words=words,
                            estimated_cost_units=6*reads + words + 4*tiles,
                            row_advances=6//w - 1))
    return sorted(options, key=lambda row: (row["estimated_cost_units"], row["row_advances"]))


def rank_image8_tiles(*, buffer=True, registers=20):
    rows = []
    for tile, w, h in [('row',2,1), ('4x2',4,2), ('4x4',4,4)]:
        live = 7 if tile=='row' else w*h+2
        if live > registers:
            continue
        tiles = (4//w)*(4//h)
        if tile=='row':
            order = ((group, tap) for pair in (0,2) for _ in range(tiles)
                     for tap in range(36) for group in (pair,pair+1))
            words = 2*tiles*3*4*4
        else:
            order = ((group, tap*4+q) for group in range(4) for _ in range(tiles)
                     for q in range(4) for tap in range(9))
            words = 4*tiles*(w+2)*(h+2)*4
        active = None
        hits = reads = 0
        seen = set()
        for group, offset in order:
            if group != active:
                seen.clear()
                active = group
            hits += int(buffer and offset in seen)
            seen.add(offset)
            reads += 1
        cycles = reads*6-hits*4
        rows.append(dict(tile=tile,reads=reads,hits=hits,weight_cycles=cycles,
                         input_words=words,live=live,estimated_cost_units=cycles+words+tiles*4))
    return sorted(rows,key=lambda r:r['estimated_cost_units'])
