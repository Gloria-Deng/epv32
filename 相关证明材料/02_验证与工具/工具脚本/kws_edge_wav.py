"""Send one WAV to the PYNQ worker and optionally compare its complete output on the computer."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
from contextlib import ExitStack, closing
from itertools import islice
import json
import posixpath
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryFile
from time import perf_counter
from uuid import uuid4


WORKER_PREFIX = "EPV32_DEMO "


def _captured_rows(transcript, window_result):
    maximum_id = 0xFFFFFFFF
    previous_ids = None
    for line in transcript:
        line = line.rstrip("\r\n")
        if line == "KWS_PROGRAM=resident":
            maximum_id = 0x7FFFFFFF
        if not line.startswith("KWS_WINDOW "):
            continue
        match = window_result.fullmatch(line)
        if match is None or match[8] is None or match[9] is None:
            raise RuntimeError(f"Invalid PYNQ window record {line}")
        ids = int(match[8]), int(match[9])
        if previous_ids is not None and ids != tuple(number % maximum_id + 1 for number in previous_ids):
            raise RuntimeError(f"Window {match[1]} has nonconsecutive EPV32 request IDs")
        previous_ids = ids
        yield match


def _reference_comparison(wav, profile, bundle, transcript):
    import numpy as np

    from kws_data import CLASSES, SAMPLE_RATE, features_from_pcm
    from kws_model import forward_int8
    from kws_suffix import ENDING, apply_suffix, window_suffix
    from kws_stream_eval import WINDOW_RESULT
    from kws_stream import DEFAULT_HOP_MS, KeywordTrigger, pcm_windows
    from train_kws import load_quant_bundle

    started = perf_counter()
    rows = _captured_rows(transcript, WINDOW_RESULT)
    weights, _, _ = load_quant_bundle(bundle)
    trigger = KeywordTrigger(**profile.get("trigger", {}))
    noise_reduction = profile.get("noise_reduction", False)
    standard_mel = profile.get("standard_mel", False)
    count = 0
    with closing(pcm_windows(wav, profile.get("hop_ms", DEFAULT_HOP_MS), profile.get("input_ms", 1000))) as source:
        while batch := list(islice(source, 128)):
            features = np.stack([features_from_pcm(pcm, noise_reduction, standard_mel=standard_mel)
                                 for _, pcm in batch])
            expected, _ = forward_int8(features, weights)
            if weights.get("suffix") is not None:
                layout = weights["suffix"].get("layout", ENDING)
                auxiliary = np.stack([window_suffix(pcm, layout) for _, pcm in batch])
                expected = apply_suffix(expected, auxiliary, weights["suffix"])
            for (end, _), scores in zip(batch, expected, strict=True):
                row = next(rows, None)
                if row is None:
                    raise RuntimeError("PYNQ returned fewer windows than the local WAV replay")
                end_ms = end * 1000 // SAMPLE_RATE
                observed = (int(row[1]), int(row[2]), row[5], int(row[6]), list(map(int, row[7].split())))
                reference = (count, end_ms, CLASSES[int(scores.argmax())], int(trigger.update(scores.tolist())),
                             scores.tolist())
                if observed != reference:
                    raise RuntimeError(f"Window {count} at {end_ms} ms differs from the local replay. "
                                       f"PYNQ {observed}, computer {reference}")
                count += 1
    if next(rows, None) is not None:
        raise RuntimeError("PYNQ returned extra windows compared with the local WAV replay")
    return {"reference_device": "computer", "reference_windows_compared": count,
            "reference_scores_compared": count * len(CLASSES), "reference_triggers_compared": count,
            "reference_elapsed_ms": (perf_counter() - started) * 1000}


def _execute(board, wav, profile, program, require_device_trigger, output):
    events_only = output is None
    remote_dir = "/tmp/epv32-edge-wav-" + uuid4().hex
    audio_path = posixpath.join(remote_dir, "audio.wav")
    profile_path = posixpath.join(remote_dir, "profile.json")
    command = f"edge-wav {remote_dir} {program}"
    if require_device_trigger:
        command += " --require-device-trigger"
    if events_only:
        command += " --events-only"
    completed = False
    with board.lock:
        board.connect()
        channel = board.stdout.channel
        with board.connection.open_sftp() as transfer:
            transfer.mkdir(remote_dir, mode=0o700)
            try:
                with transfer.open(profile_path, "w") as remote:
                    remote.write(json.dumps(profile, ensure_ascii=True))
                started = perf_counter()
                uploaded_bytes = transfer.put(str(wav), audio_path).st_size
                upload_ms = (perf_counter() - started) * 1000
                started = perf_counter()
                original_timeout = channel.gettimeout()
                channel.settimeout(None)
                try:
                    board.stdin.write(command + "\n")
                    board.stdin.flush()
                    for line in board.stdout:
                        line = line.rstrip("\r\n")
                        if line.startswith(WORKER_PREFIX):
                            summary = json.loads(line[len(WORKER_PREFIX):])
                            break
                        if line == "EPV32_PYNQ_OK":
                            completed = True
                        if output is not None and line.startswith(("KWS_", "EPV32_PYNQ_OK")):
                            output.write(line + "\n")
                        elif events_only and line.startswith("KWS_EVENT "):
                            print(line, flush=True)
                    else:
                        raise ConnectionError("The PYNQ worker ended during WAV execution")
                finally:
                    channel.settimeout(original_timeout)
                if summary.get("error"):
                    raise RuntimeError(summary["error"])
                if "switch" in summary:
                    board.update_model_status(summary.pop("switch"))
                execution_ms = (perf_counter() - started) * 1000
            except BaseException:
                channel.close()
                board.ready = None
                raise
            finally:
                for path in audio_path, profile_path:
                    try:
                        transfer.remove(path)
                    except FileNotFoundError:
                        pass
                transfer.rmdir(remote_dir)

    if not completed:
        raise RuntimeError("PYNQ did not finish the WAV replay")
    summary.update({"wav_uploads": 1, "wav_upload_bytes": uploaded_bytes, "wav_upload_ms": upload_ms,
                    "ssh_execution_and_results_ms": execution_ms})
    return summary


def replay_edge_wav(board, wav, trigger_config, capture, program="kws_events", bundle=None,
                    require_device_trigger=False):
    wav = Path(wav)
    profile = json.loads(Path(trigger_config).read_text(encoding="utf-8-sig")) if trigger_config else {}
    with ExitStack() as resources:
        output = None
        if capture:
            capture = Path(capture)
            output = NamedTemporaryFile(mode="w+", encoding="utf-8", delete=False,
                                        prefix=f".{capture.name}.", dir=capture.parent)
            temporary_capture = Path(output.name)
            resources.callback(temporary_capture.unlink, missing_ok=True)
            resources.enter_context(output)
        elif bundle:
            output = resources.enter_context(TemporaryFile(mode="w+", encoding="utf-8"))
        summary = _execute(board, wav, profile, program, require_device_trigger, output)
        if bundle:
            output.seek(0)
            summary.update(_reference_comparison(wav, profile, bundle, output))
        if capture:
            output.close()
            temporary_capture.replace(capture)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary
