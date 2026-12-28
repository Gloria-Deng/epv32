"""Compare the built-in and upload routes for the same recordings."""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
from io import BytesIO
from pathlib import Path
import argparse
import csv
import os
import wave
from time import perf_counter

import numpy as np
from finals_check import s, out, ROOT
from kws_data import read_wav_pcm16, features_from_wav


def reply(response):
    if response.status_code != 200:
        raise RuntimeError(str(response.status_code) + " " + str(response.get_json()))
    return response.get_json()


def demonstrate(client, local, output, live):
    rows = []
    for item in s.list_kws_samples():
        path = ROOT / item["rel_path"]
        data = client.get(f"/api/kws/samples/{item['index']}.wav").data
        if data != path.read_bytes():
            raise ValueError(item["name"] + " playback differs from submitted audio")
        with wave.open(str(path), "rb") as stream:
            rate, length = stream.getframerate(), stream.getnframes()
        expected = reply(local.post("/api/infer/keyword", json={"sample_index": item["index"]}))
        start = perf_counter()
        selected = reply(client.post("/api/infer/keyword", json={"sample_index": item["index"]}))
        via_pick = 1000 * (perf_counter() - start)
        start = perf_counter()
        uploaded = reply(client.post("/api/infer/keyword", data={"audio": (BytesIO(data), path.name)}))
        via_upload = 1000 * (perf_counter() - start)
        features = features_from_wav(path)
        same_input = all(r["features_32x16"] == features.tolist() for r in [expected, selected, uploaded])
        same_output = all(r["scores"] == expected["scores"] for r in [selected, uploaded])
        if not same_input or not same_output or any(r["hardware_live"] != live for r in [selected, uploaded]):
            raise ValueError(item["name"] + " route mismatch")
        order = np.argsort(-np.asarray(selected["scores"]), kind="stable")[:2]
        a, b = map(int, order)
        scores, classes = selected["scores"], selected["classes"]
        rows.append(dict(wav=item["name"], label=item["label"], rate=rate, frames=length, start=0,
                         padding_16k=max(0,16000-len(read_wav_pcm16(path))), min_q=features.min(),
                         max_q=features.max(), first=classes[a], first_score=scores[a], second=classes[b],
                         second_score=scores[b], margin=scores[a]-scores[b], live=live, same_input=same_input,
                         match=same_output, correct=classes[a]==item["label"], pick_api_ms=round(via_pick,3),
                         upload_api_ms=round(via_upload,3), cycles=uploaded.get("cycles"),
                         request=uploaded.get("core_request_id"), scores=scores))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print("WAV routes matched",len(rows),"correct",sum(r["correct"] for r in rows))
    test_rate(client, local, live)


def test_rate(client, local, live):
    from scipy.signal import resample_poly
    path = ROOT / s.list_kws_samples()[0]["rel_path"]
    pcm = read_wav_pcm16(path)
    output = BytesIO()
    with wave.open(output, "wb") as clip:
        clip.setparams((1,2,8000,0,"NONE",""))
        clip.writeframes(np.rint(resample_poly(pcm,1,2)*32768).clip(-32768,32767).astype("<i2").tobytes())
    payload = output.getvalue()
    def send(handle):
        return reply(handle.post("/api/infer/keyword", data={"audio":(BytesIO(payload),"down-8k.wav")}))
    a, b = send(local), send(client)
    if (a["features_32x16"] != b["features_32x16"] or a["scores"] != b["scores"]
            or b["hardware_live"] != live or np.shape(b["features_32x16"]) != (32,16)):
        raise ValueError("resampled WAV differs")
    print("8 kHz PCM",b["label"],b["scores"])


def evaluate(live, output):
    config = s.load_release_config(s.QUADRANT_OVERLAY)
    local = s.create_app(s.OfflineReplayBoard(config),release=config).test_client()
    if not live:
        demonstrate(local, local, output, False)
        return
    board = s.Board(os.getenv("EPV32_DEMO_HOST","192.168.2.99"), os.environ["EPV32_DEMO_USER"],
                    os.environ["EPV32_DEMO_PASSWORD"], clock=30, folder=s.QUADRANT_FOLDER,
                    overlay_dir=s.QUADRANT_OVERLAY, prefer_resident=True)
    try:
        client = s.create_app(board,release=config,auto_offline_fallback=False).test_client()
        reply(client.post("/api/connect"))
        demonstrate(client, local, output, True)
    finally:
        board.close()


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    evaluate(args.live, args.output or out / "experience" / ("speech-live.csv" if args.live else "speech-local.csv"))
