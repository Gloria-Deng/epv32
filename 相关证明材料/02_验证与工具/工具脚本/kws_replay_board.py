"""Replay a continuous WAV through the selected keyword program on EPV32."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
from contextlib import nullcontext
from itertools import islice
import json
from pathlib import Path
import sys

import numpy as np

from kws_data import CLASSES, SAMPLE_RATE, features_from_pcm
from kws_model import forward_int8
from train_kws import load_quant_bundle

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "02_验证与工具/板卡构建"))
from kws_stream import DEFAULT_HOP_MS, KeywordTrigger, pcm_windows


from kws_suffix import ENDING, apply_suffix, window_suffix


def replay_speech(board, wav, bundle, request_batch, trigger_config, capture, program, *, event_profile=None):
    profile = json.loads(trigger_config.read_text(encoding="utf-8")) if trigger_config else {}
    hop_ms = profile.get("hop_ms", DEFAULT_HOP_MS)
    input_ms = profile.get("input_ms", 1000)
    noise_reduction = profile.get("noise_reduction", False)
    standard_mel = profile.get("standard_mel", False)
    trigger = KeywordTrigger(**profile.get("trigger", {}))
    weights, _, _ = load_quant_bundle(bundle)
    windows = pcm_windows(wav, hop_ms, input_ms)
    core_trigger = event_profile is not None and event_profile == profile
    maximum_id = 0x7FFFFFFF if program == "resident" or event_profile is not None else 0xFFFFFFFF
    count = fired_count = 0
    event_cycles = 0
    first_ids = last_ids = None
    destination = capture.open("w", encoding="utf-8") if capture else nullcontext(sys.stdout)
    with destination as output:
        print(f"KWS_HOP_MS={hop_ms}\nKWS_INPUT_MS={input_ms}\nKWS_PROGRAM={program}", file=output)
        print("KWS_TRIGGER_DEVICE=" + ("epv32" if core_trigger else "host"), file=output)
        if noise_reduction:
            print("KWS_NOISE_REDUCTION=1", file=output)
        if standard_mel:
            print("KWS_STANDARD_MEL=1", file=output)
        while batch := list(islice(windows, request_batch)):
            features = np.stack([features_from_pcm(pcm, noise_reduction, standard_mel=standard_mel)
                                 for _, pcm in batch])
            packets = [frame.tobytes() for frame in features]
            expected, _ = forward_int8(features, weights)
            if weights.get("suffix") is not None:
                layout = weights["suffix"].get("layout", ENDING)
                auxiliary = np.stack([window_suffix(pcm, layout) for _, pcm in batch])
                packets = [packet + extra.tobytes() for packet, extra in zip(packets, auxiliary, strict=True)]
                expected = apply_suffix(expected, auxiliary, weights["suffix"])

            replies = board.run_keywords(packets, reset_event=count == 0 and event_profile is not None,
                                         model=None)
            for (end, _), scores, (reply, host_ms) in zip(batch, expected, replies, strict=True):
                end_ms = end * 1000 // SAMPLE_RATE
                where = f"window {count} at {end_ms} ms"
                if reply.get("error"):
                    raise RuntimeError(f"Keyword {where}: {reply['error']}")
                ids = reply["keyword_id"], reply["core_request_id"]
                if last_ids is not None and ids != tuple(number % maximum_id + 1 for number in last_ids):
                    raise RuntimeError(f"Keyword {where}: request IDs {ids} followed {last_ids}")
                if reply["scores"] != scores.tolist() or reply["prediction"] != int(scores.argmax()):
                    raise RuntimeError(f"Keyword {where}, IDs {ids}: board scores {reply['scores']} "
                                       f"differ from reference {scores.tolist()}")
                if first_ids is None:
                    first_ids = ids
                last_ids = ids
                fired = trigger.update(reply["scores"])
                if core_trigger:
                    if reply["event_fired"] != fired:
                        raise RuntimeError(f"Keyword {where}: EPV32 event differs from the reference")
                    fired = reply["event_fired"]
                    event_cycles += reply["event_cycles"]
                fired_count += int(fired)
                result = " ".join(map(str, reply["scores"]))
                print(f"KWS_WINDOW step={count} end_ms={end_ms} cycles={reply['cycles']} host_ms={host_ms:.3f} "
                      f"predicted={CLASSES[reply['prediction']]} trigger={int(fired)} scores={result} "
                      f"keyword_id={ids[0]} core_request_id={ids[1]}", file=output)
                count += 1
            output.flush()
        if core_trigger:
            print(f"KWS_EVENT_CYCLES_MEAN={event_cycles / count:.2f}", file=output)
        print("EPV32_PYNQ_OK", file=output)
    print(f"Speech replay: {count} windows, {fired_count} triggers, {count * len(CLASSES)} scores verified, "
          f"keyword IDs {first_ids[0]} to {last_ids[0]}, core request IDs {first_ids[1]} to {last_ids[1]}",
          flush=True)
