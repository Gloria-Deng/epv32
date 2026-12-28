"""Decode one WAV on PYNQ and submit its feature windows to EPV32."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import json
from collections import deque
from contextlib import closing
from itertools import islice
from time import perf_counter

from demo_worker import infer_keyword
from kws_data import CLASSES, SAMPLE_RATE, StreamingLogMel
from kws_stream import DEFAULT_HOP_MS, KeywordTrigger, pcm_windows


def run_wav(wav, profile_path, programs, clock_mhz, *, require_device_trigger=False, events_only=False):
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    hop_ms = profile.get("hop_ms", DEFAULT_HOP_MS)
    input_ms = profile.get("input_ms", 1000)
    noise_reduction = profile.get("noise_reduction", False)
    standard_mel = profile.get("standard_mel", False)
    hop_samples = SAMPLE_RATE * hop_ms // 1000
    frontend = StreamingLogMel(hop_samples, noise_reduction, standard_mel=standard_mel)
    if not programs.keyword_stream:
        raise RuntimeError("Selected firmware does not support continuous keyword classification")
    firmware_trigger = programs.event_profile is not None
    device_trigger = firmware_trigger and programs.event_profile == profile
    if require_device_trigger and not device_trigger:
        raise ValueError("The selected firmware does not contain this event profile")
    event_profile = programs.event_profile or {}
    suffix_frontend = None
    if event_profile.get("spectral_suffix", False):
        from kws_suffix import ENDING, StreamingSuffix
        suffix_frontend = StreamingSuffix(hop_samples, event_profile.get("suffix_layout", ENDING))
    trigger = None if device_trigger else KeywordTrigger(**profile.get("trigger", {}))
    trigger_device = "epv32" if device_trigger else "pynq_arm"
    print(f"KWS_HOP_MS={hop_ms}\nKWS_INPUT_MS={input_ms}\nKWS_PROGRAM={programs.program}", flush=True)
    if noise_reduction:
        print("KWS_NOISE_REDUCTION=1", flush=True)
    if standard_mel:
        print("KWS_STANDARD_MEL=1", flush=True)
    print("KWS_TIMING_SOURCE=pynq_arm", flush=True)
    print(f"KWS_TRIGGER_DEVICE={trigger_device}", flush=True)

    count = fired_count = total_inference_cycles = total_event_cycles = 0
    feature_seconds = suffix_seconds = window_seconds = 0.0
    ready_windows = deque()
    started = perf_counter()
    next_progress = started + 5
    with closing(pcm_windows(wav, hop_ms, input_ms)) as windows:
        while True:
            window_started = perf_counter()
            if suffix_frontend is None:
                window = next(windows, None)
                if window is None:
                    break
                end, pcm = window
                suffix = None
            else:
                if not ready_windows:


                    batch = list(islice(windows, suffix_frontend.wav_batch_size if wav and count else 1))
                    if not batch:
                        break
                    suffix_started = perf_counter()
                    computed = suffix_frontend.batch_features(batch)
                    suffix_seconds += perf_counter() - suffix_started
                    ready_windows.extend(zip(batch, computed))
                (end, pcm), suffix_row = ready_windows.popleft()
            feature_started = perf_counter()
            features = frontend.features(end, pcm).tobytes(order="C")
            if suffix_frontend is not None:
                suffix = suffix_row.tobytes(order="C")
            feature_seconds += perf_counter() - feature_started
            if firmware_trigger:
                result = infer_keyword(programs.stream, features, False, event_trigger=True, reset_event=count == 0,
                                       suffix=suffix)
            else:
                result = infer_keyword(programs.stream, features, programs.program == "resident")
            if device_trigger:
                if "event_fired" not in result or "event_cycles" not in result:
                    raise RuntimeError("EPV32 did not return its event decision")
                fired = result["event_fired"]
                total_event_cycles += result["event_cycles"]
            else:
                fired = trigger.update(result["scores"])
            elapsed = perf_counter() - window_started
            window_seconds += elapsed
            fired_count += int(fired)
            total_inference_cycles += result["cycles"]
            end_ms = end * 1000 // SAMPLE_RATE
            if not events_only:
                scores = " ".join(map(str, result["scores"]))
                print(f"KWS_WINDOW step={count} end_ms={end_ms} cycles={result['cycles']} "
                      f"host_ms={elapsed * 1000:.3f} predicted={CLASSES[result['prediction']]} "
                      f"trigger={int(fired)} scores={scores} keyword_id={result['keyword_id']} "
                      f"core_request_id={result['core_request_id']}", flush=True)
            elif fired:
                print(f"KWS_EVENT step={count} end_ms={end_ms}", flush=True)
            count += 1
            if events_only and window_started >= next_progress:
                print(f"KWS_PROGRESS windows={count}", flush=True)
                next_progress = window_started + 5
    print("EPV32_PYNQ_OK", flush=True)
    report = {
        "windows": count, "triggers": fired_count, "feature_device": "pynq_arm",
        "classification_device": "epv32", "trigger_device": trigger_device,
        "program": programs.program, "clock_mhz": clock_mhz, "window_compute_ms": window_seconds * 1000,
        "feature_compute_ms": (feature_seconds + suffix_seconds) * 1000,
        "board_elapsed_ms": (perf_counter() - started) * 1000,
        "feature_fft_frames": frontend.fft_frames,
        "inference_cycles": total_inference_cycles,
        "event_cycles": total_event_cycles if device_trigger else None,
    }
    if suffix_frontend is not None:
        report["suffix_compute_ms"] = suffix_seconds * 1000
        report["suffix_fft_frames"] = suffix_frontend.fft_frames
        report["suffix_band_reductions"] = suffix_frontend.band_reductions
    return report
