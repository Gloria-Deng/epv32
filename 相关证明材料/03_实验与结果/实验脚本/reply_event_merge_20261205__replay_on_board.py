"""Replay WAV files on PYNQ using the fused-overlay firmware and export measured results."""

import argparse
from pathlib import Path
import os
import shlex
import sys
from time import perf_counter
from uuid import uuid4

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "demo/pynq_z2"))
from server import Board


def setup(connection, remote, firmware, overlay, board):
    endpoint = HERE.parent / "reply_endpoints_20261205"
    files = {
        "epv32_pynq.bit": overlay / "epv32_pynq.bit",
        "epv32_pynq.hwh": overlay / "epv32_pynq.hwh",
        "reply.bin": firmware,
        "selection.json": endpoint / "selected.json",
    }
    for source in (
        HERE / "run_reply_arm.py", HERE / "merge_reply_events.py", HERE / "stream_features.py",
        endpoint / "endpoint_features.py", endpoint / "endpoint_int8.py",
        ROOT / "02_验证与工具/flow/pynq_z2/run_epv32.py", ROOT / "02_验证与工具/flow/pynq_z2/kws_stream.py",
        ROOT / "demo/pynq_z2/demo_worker.py", ROOT / "02_验证与工具/tools/kws_data.py", ROOT / "02_验证与工具/flow/atomic_json.py",
    ):
        files[source.name] = source
    with connection.open_sftp() as transfer:
        transfer.mkdir(remote, mode=0o700)
        for name, path in files.items():
            transfer.put(str(path), f"{remote}/{name}")
        if not board.install_word_writer(transfer, remote):
            print("Using ARM word writes", flush=True)


def replay(board, remote, wav, out):
    connection = board.connection
    staged = f"{remote}/audio.wav"
    report = f"{remote}/events.json"
    saved = f"{remote}/scores.npz"
    with connection.open_sftp() as transfer:
        start = perf_counter()
        transfer.put(str(wav), staged)
        shell = ("source /etc/profile.d/pynq_venv.sh && source /etc/profile.d/xrt_setup.sh && "
                 f"exec python3 -u {remote}/run_reply_arm.py --folder {remote} "
                 f"--wav {staged} --out {report} --scores {saved}")
        input_pipe, stdout, stderr = connection.exec_command(f"sudo -k -S -p '' bash -lc {shlex.quote(shell)}")
        input_pipe.write(board.password + "\n")
        input_pipe.flush()
        for line in stdout:
            print(line.rstrip(), flush=True)
        errors = stderr.read().decode(errors="replace")
        if stdout.channel.recv_exit_status():
            raise RuntimeError(errors)
        transfer.get(report, str(out / (wav.stem + "_events.json")))
        transfer.get(saved, str(out / (wav.stem + "_scores.npz")))
        print(wav.name, round(perf_counter() - start, 2), "s incl. transfer", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("firmware", "overlay", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("wav", nargs="+", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    board = Board(os.environ.get("EPV32_DEMO_HOST", "192.168.2.99"),
                  os.environ.get("EPV32_DEMO_USER", "xilinx"), os.environ["EPV32_DEMO_PASSWORD"],
                  overlay_dir=args.overlay, shared=True, fpga_dir=args.overlay)
    import paramiko

    remote = f"/tmp/epv32-reply-{uuid4().hex}"
    with paramiko.SSHClient() as connection:
        connection.load_system_host_keys(str(Path.home() / ".ssh/known_hosts"))
        connection.connect(board.host, username=board.user, password=board.password,
                           allow_agent=False, look_for_keys=False, timeout=8)
        board.connection = connection
        setup(connection, remote, args.firmware, args.overlay, board)
        try:
            for wav in args.wav:
                replay(board, remote, wav, args.out)
        finally:
            # The replay owns this randomly named directory only.
            with connection.open_sftp() as transfer:
                files = transfer.listdir(remote)
                for file in files:
                    transfer.remove(f"{remote}/{file}")
                transfer.rmdir(remote)


if __name__ == "__main__":
    main()
