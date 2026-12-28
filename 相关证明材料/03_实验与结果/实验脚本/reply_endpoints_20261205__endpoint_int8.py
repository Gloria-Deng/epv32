"""Fixed-point inference for the short-reply endpoint head."""

from pathlib import Path

import numpy as np


def scores(features, model):
    values = np.asarray(features, dtype=np.int32)
    accum = values @ model["input_weights"].astype(np.int32).T + model["input_bias"]
    hidden = np.clip(np.maximum(0, accum) >> int(model["shift"]), 0, 127)
    return hidden @ model["output_weights"].astype(np.int32).T + model["output_bias"]


def margin(features, model):
    raw = scores(features, model)
    return (raw[..., 0] - raw[..., 1:].max(axis=-1)).max(axis=1)


def propose_events(times, margins, existing):
    peaks = np.flatnonzero((margins[1:-1] > margins[:-2]) & (margins[1:-1] >= margins[2:])) + 1
    support = np.array([margins[(times >= time-350) & (times <= time+100)].max(initial=-2**31)
                        for time in existing])
    return times[peaks], margins[peaks], support


def header(model, target: Path):
    def array(name, key, dtype):
        values = model[key].ravel()
        rows = ["  " + ", ".join(map(str, values[i:i+16])) for i in range(0, len(values), 16)]
        return (f"static const {dtype} {name}[{len(values)}] __attribute__((aligned(16))) = {{\n"
                + ",\n".join(rows) + "\n};\n")

    text = "#include <stdint.h>\n"
    text += f"#define REPLY_HIDDEN_SHIFT {int(model['shift'])}\n"
    for name, dtype in (("input_weights", "int8_t"), ("input_bias", "int32_t"),
                        ("output_weights", "int8_t"), ("output_bias", "int32_t")):
        text += array("reply_" + name, name, dtype)
    target.write_text(text, encoding="ascii")
