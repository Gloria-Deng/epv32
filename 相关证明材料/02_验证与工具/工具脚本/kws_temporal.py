"""Integer scoring for the optional pre-pooling keyword branch."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import json
from pathlib import Path

import numpy as np


WINDOW = 18
FILTERS = 4
SCORE_SHIFT = 8
PHASE_CENTRES = tuple(range(13, 28, 2))
PHASE_TAPS = (-4, 0, 4)
PHONE_FIRST = 15
PHONE_SPANS = ((4, 2), (6, 3))


def motion(activations):
    return np.diff(activations[:, -WINDOW:].astype(np.int32), axis=1)


def phase_input(activations):
    positions = np.asarray(PHASE_CENTRES)[:, None] + np.asarray(PHASE_TAPS)
    return activations[:, positions, :].reshape(len(activations), len(positions), -1)


def pool_motion(delta, weights, bias):
    left = delta[:, :-1] @ weights[:, 0, :].T
    right = delta[:, 1:] @ weights[:, 1, :].T
    responses = left + right + bias
    return np.maximum(responses.reshape(-1, 2, 8, FILTERS).max(axis=2), 0).reshape(-1, 2 * FILTERS)

def phone_pool(activations, branch):
    logits = activations.astype(np.int32) @ branch["weights"].T + branch["bias"]
    terminal = logits[:, PHONE_FIRST:, 2]
    positions = np.arange(PHONE_FIRST, logits.shape[1])
    pooled = np.zeros((len(activations), 2), dtype=np.int32)
    for onset, vowel in PHONE_SPANS:
        responses = np.minimum(np.minimum(logits[:, positions - onset, 0],
                                          logits[:, positions - vowel, 1]), terminal)
        pooled[:, 0] = np.maximum(pooled[:, 0], responses.max(axis=1))
    return pooled


def temporal_score(logits, activations, branch):
    if branch.get("phone_order"):
        pooled = phone_pool(activations, branch)
    elif "phase_taps" in branch:
        filters = len(branch["bias"])
        joined = phase_input(activations).astype(np.int32)
        scores = joined @ branch["weights"].reshape(filters, -1).T + branch["bias"]
        pooled = np.maximum(scores.reshape(-1, 2, len(PHASE_CENTRES) // 2, filters).max(2), 0)
        pooled = pooled.reshape(-1, 2 * filters)
    else:
        pooled = pool_motion(motion(activations), branch["weights"], branch["bias"])
    pooled = np.clip(pooled >> branch["pool_shift"], 0, 127)
    joined = np.concatenate((pooled, logits), axis=1)
    return (joined @ branch["readout"] + branch["offset"]) >> SCORE_SHIFT


def adjust_temporal_yes(logits, relative, branch, target):
    scores = logits.copy()
    if "residual_shift" in branch:
        addition = (relative - branch["residual_centre"]) >> branch["residual_shift"]
        if "residual_range" in branch:
            addition = np.clip(addition, *branch["residual_range"])
        target_score = logits[:, target].astype(np.int32) + addition
    else:
        rival = np.max(np.delete(logits, target, axis=1), axis=1)
        target_score = rival + relative
    scores[:, target] = np.clip(target_score, -128, 127)
    return scores


def apply_temporal_yes(logits, activations, branch, target):
    return adjust_temporal_yes(logits, temporal_score(logits, activations, branch), branch, target)


def load_branch(directory):
    path = Path(directory) / "temporal_yes.json"
    if not path.is_file():
        return None
    branch = json.loads(path.read_text(encoding="utf-8"))
    for key in ("weights", "bias", "readout"):
        branch[key] = np.asarray(branch[key], dtype=np.int32)
    return branch


def export_branch(branch, header):
    from autotile.codegen import c_array

    lines = [
        "#ifndef EPV32_KWS_TEMPORAL_MODEL_H",
        "#define EPV32_KWS_TEMPORAL_MODEL_H",
        f"#define KWS_TEMPORAL_FRAMES {WINDOW}",
        f"#define KWS_TEMPORAL_FILTERS {1 if branch.get('phone_order') else len(branch['bias'])}",
        f"#define KWS_TEMPORAL_POOL_SHIFT {branch['pool_shift']}",
        f"#define KWS_TEMPORAL_SCORE_SHIFT {SCORE_SHIFT}",
        f"#define KWS_TEMPORAL_OFFSET ({branch['offset']})",
        c_array("kws_temporal_weights", "int8_t", branch["weights"].ravel().tolist()),
        c_array("kws_temporal_bias", "int32_t", branch["bias"].tolist()),
        c_array("kws_temporal_readout", "int16_t", branch["readout"].tolist()),
        "#endif",
    ]
    if branch.get("phone_order"):
        short, long = PHONE_SPANS
        lines[2:2] = ["#define KWS_TEMPORAL_PHONE_ORDER", f"#define KWS_PHONE_FIRST {PHONE_FIRST}",
                      f"#define KWS_PHONE_SHORT_Y {short[0]}", f"#define KWS_PHONE_SHORT_EH {short[1]}",
                      f"#define KWS_PHONE_LONG_Y {long[0]}", f"#define KWS_PHONE_LONG_EH {long[1]}"]
    if "phase_taps" in branch:
        lines[2:2] = [
            "#define KWS_TEMPORAL_PHASES",
            f"#define KWS_TEMPORAL_FIRST_CENTRE {PHASE_CENTRES[0]}",
            f"#define KWS_TEMPORAL_CENTRE_STEP {PHASE_CENTRES[1] - PHASE_CENTRES[0]}",
            f"#define KWS_TEMPORAL_CENTRES {len(PHASE_CENTRES)}",
            f"#define KWS_TEMPORAL_PHASE_STEP {PHASE_TAPS[-1]}",
        ]
    if ("phase_taps" in branch or branch.get("phone_order")) and branch.get("source") == "pw2":
        lines.insert(2, "#define KWS_TEMPORAL_PW2_PHASES")
    if "residual_shift" in branch:
        lines[2:2] = [f"#define KWS_TEMPORAL_RESIDUAL_SHIFT {branch['residual_shift']}",
                      f"#define KWS_TEMPORAL_RESIDUAL_CENTRE ({branch['residual_centre']})"]
    if "residual_range" in branch:
        lo, hi = branch["residual_range"]
        lines[2:2] = [f"#define KWS_TEMPORAL_RESIDUAL_MIN ({lo})", f"#define KWS_TEMPORAL_RESIDUAL_MAX ({hi})"]
    header.write_text("\n".join(lines) + "\n", encoding="ascii")
