#!/usr/bin/env python3
"""Check the published demo video against its scene sources and container."""
import json
import os
import shutil
import tempfile

from make_demo_video import LIMIT_MB, LIMIT_S, OUT_JSON, OUT_MP4, corpus, measure, plan
from pynq_results import read_pynq_implementation, read_pynq_results


def probe_audio(path):
    """把成片里的音轨解出来量时长与能量。返回 None 表示根本没有音轨。"""
    import imageio_ffmpeg
    import numpy as np
    import wave
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    work = tempfile.mkdtemp(prefix="epv32_demogate_")
    try:
        wav = os.path.join(work, "a.wav")
        import subprocess
        o = subprocess.run([exe, "-hide_banner", "-y", "-loglevel", "error",
                            "-i", path, "-map", "0:a:0", "-ac", "1", "-ar", "8000", wav],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if o.returncode != 0 or not os.path.isfile(wav) or os.path.getsize(wav) < 200:
            return None
        with wave.open(wav, "rb") as w:
            n, sr, sw = w.getnframes(), w.getframerate(), w.getsampwidth()
            raw = w.readframes(n)
        a = np.frombuffer(raw, dtype=np.int16 if sw == 2 else np.uint8).astype(float)
        if sw == 1:
            a = a - 128.0
        rms = float(np.mean(np.abs(a))) / (32768.0 if sw == 2 else 128.0)
        return {"seconds": round(n / float(sr), 2), "rms": round(rms, 6)}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    recorded = json.loads(open(OUT_JSON, encoding="utf-8").read())
    current = plan(corpus())
    clock, samples = read_pynq_results()
    resources, wns, whs = read_pynq_implementation()
    problems = []
    measurement = measure(OUT_MP4)
    seconds = measurement["duration_measured_s"]
    size = os.path.getsize(OUT_MP4)
    audio = probe_audio(OUT_MP4)
    if not measurement["first_frame_readable"] or seconds != recorded["duration_s"]:
        problems.append("视频时长或首帧和编制记录不一致")
    if size != recorded["size_bytes"] or size > LIMIT_MB * 1024 * 1024 or seconds > LIMIT_S:
        problems.append("视频文件大小与编制记录不一致，或超过赛题上限")
    if bool(audio and audio["rms"] > 1e-4) != (recorded["audio_mode"] == "synthesized"):
        problems.append("音轨与编制记录不一致")
    if recorded["board_result"] != {"clock_mhz": clock, "samples": samples,
                                   "resources": {key: list(values) for key, values in resources.items()},
                                   "wns_ns": wns, "whs_ns": whs}:
        problems.append("PYNQ-Z2 实板读数或 Vivado 实现结果已变更，请重制视频")
    if [row["title"] for row in recorded["scenes"]] != [row[0] for row in current]:
        problems.append("当前视频分段与生成脚本不一致")
    from make_demo_video import KEY_READINGS
    readings = recorded["number_provenance"]["key_readings"]
    if readings != KEY_READINGS:
        problems.append("仿真数据读数已变更，请重制视频")
    for problem in problems:
        print(problem)
    result = "FAIL" if problems else "OK"
    print(f"DEMO_ARTIFACTS_{result} readings={len(readings)} duration_s={seconds} "
          f"size_mib={size / 1048576:.2f} audio={bool(audio)} problems={len(problems)}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
