"""Local web interface for the EPV32 PYNQ-Z2 demonstration."""

import argparse
import atexit
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import shlex
import socket
import sys
from threading import Lock
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
import webbrowser

from flask import Flask, jsonify, request, send_from_directory
import numpy as np
import paramiko
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.serving import ThreadedWSGIServer


HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
BOARD_RUNNER = HERE.parents[1] / "flow/pynq_z2/run_epv32.py"
DEFENSE_OVERLAY = HERE.parents[1] / "results/pynq_z2/cifar_optimized_30mhz"
DEFENSE_FOLDER = "epv32-cifar-live-optimized-30mhz"
QUADRANT_OVERLAY = HERE.parents[1] / "results/pynq_z2/cifar_quadrants_30mhz"
QUADRANT_FOLDER = "epv32-cifar-live-quadrants-30mhz"
PREFIX = "EPV32_DEMO "
OVERLAY_FILES = ("epv32_pynq.bit", "epv32_pynq.hwh", "cifar_input.txt")
LAUNCH_HEADER = "X-EPV32-Launch"
BOARD_CONNECTION_ERRORS = (OSError, EOFError, ValueError, paramiko.SSHException)
sys.path.insert(0, str(HERE.parents[1] / "tools"))
from cifar_pixels import area_pixels, quantized_pixels


class DemoServer(ThreadedWSGIServer):
    allow_reuse_address = not hasattr(socket, "SO_EXCLUSIVEADDRUSE")

    def server_bind(self):
        if not self.allow_reuse_address:
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class Board:
    def __init__(self, host, user, password, autotile=False, live_image_clock=None, live_image_folder=None,
                 overlay_dir=None):
        self.host = host
        self.user = user
        self.password = password
        self.live_images = live_image_clock is not None
        if self.live_images:
            self.folder = live_image_folder or f"epv32-cifar-live-{live_image_clock:g}mhz"
        else:
            self.folder = "epv32-autotile" if autotile else "epv32-pynq"
        self.overlay_dir = overlay_dir
        self.lock = Lock()
        self.connection = None
        self.ready = None

    def close(self):
        if self.connection is not None:
            self.connection.close()
        self.connection = self.ready = None

    def read_message(self):
        for line in self.stdout:
            if line.startswith(PREFIX):
                return json.loads(line[len(PREFIX):])
        raise ConnectionError("Board worker ended the SSH session")

    def exchange(self, command):
        self.stdin.write(f"{command}\n")
        self.stdin.flush()
        return self.read_message()

    @staticmethod
    def image_command(image, compare=False):
        payload = base64.b64encode(image).decode("ascii")
        return f"{'compare' if compare else 'image'} {payload}"

    def run_images(self, images):
        """Queue multiple images on the existing SSH channel and read results in order."""
        commands = [self.image_command(image) + "\n" for image in images]
        with self.lock:
            try:
                self.connect()
                started = perf_counter()
                self.stdin.write("".join(commands))
                self.stdin.flush()
                responses = []
                for _ in commands:
                    response = self.read_message()
                    responses.append((response, (perf_counter() - started) * 1000))
                return responses
            except BOARD_CONNECTION_ERRORS:
                self.close()
                raise

    def connect(self):
        if self.ready is not None and not self.stdout.channel.closed:
            return self.ready
        self.close()
        self.connection = paramiko.SSHClient()
        self.connection.load_system_host_keys(str(Path.home() / ".ssh/known_hosts"))
        self.connection.connect(self.host, username=self.user, password=self.password,
                                allow_agent=False, look_for_keys=False, timeout=6,
                                auth_timeout=8, banner_timeout=8)
        folder = f"/home/{self.user}/{self.folder}"
        path = f"{folder}/demo_worker.py"
        with self.connection.open_sftp() as transfer:
            if self.overlay_dir is not None:
                try:
                    transfer.stat(folder)
                except FileNotFoundError:
                    transfer.mkdir(folder)
                for name in OVERLAY_FILES:
                    transfer.put(str(self.overlay_dir / name), f"{folder}/{name}")
            transfer.put(str(HERE / "demo_worker.py"), path)
            transfer.put(str(BOARD_RUNNER), f"{folder}/run_epv32.py")
        shell = ("source /etc/profile.d/pynq_venv.sh && source /etc/profile.d/xrt_setup.sh && "
                 f"exec python3 -u {shlex.quote(path)}")
        if self.overlay_dir is not None:
            shell += " --reload"
        self.stdin, self.stdout, _ = self.connection.exec_command(
            f"sudo -k -S -p '' bash -lc {shlex.quote(shell)}", timeout=40)
        self.stdin.write(self.password + "\n")
        self.stdin.flush()
        message = self.read_message()
        if not message.get("ready"):
            raise ConnectionError("Board worker did not start")
        message["live_images"] = self.live_images
        self.ready = message
        return message

    def run(self, sample=None, image=None, compare=False, refresh=False):
        with self.lock:
            try:
                previous = self.ready
                ready = self.connect()
                if image is not None:
                    return self.exchange(self.image_command(image, compare))
                if sample is not None:
                    return self.exchange(str(sample))
                if refresh and ready is previous:
                    try:
                        message = self.exchange("status")
                    except BOARD_CONNECTION_ERRORS:
                        self.close()
                        return self.connect()
                    if not message.get("ready"):
                        return message
                    ready.update(message)
                return ready
            except BOARD_CONNECTION_ERRORS:
                self.close()
                raise


def image_input(stream, size=8):
    with Image.open(stream, formats=["JPEG", "PNG", "WEBP"]) as source:
        rgb = ImageOps.exif_transpose(source).convert("RGB")
        square = ImageOps.fit(rgb, (32, 32), method=Image.Resampling.LANCZOS)
        pixels = area_pixels(np.asarray(square).transpose(2, 0, 1)[None], size)[0].transpose(1, 2, 0)
    features = quantized_pixels(pixels)
    preview = BytesIO()
    preview_rgb = np.rint((features.astype(np.float64) / 127 + 1) * 127.5).astype(np.uint8)
    Image.fromarray(preview_rgb).save(preview, format="PNG")
    return features.tobytes(), base64.b64encode(preview.getvalue()).decode("ascii")


def create_app(board, launch=None):
    app = Flask(__name__, static_folder=str(STATIC))
    samples = json.loads((STATIC / "samples/index.json").read_text(encoding="utf-8"))["samples"]

    @app.get("/")
    def index():
        page = send_from_directory(STATIC, "index.html")
        if launch is not None:
            page.headers[LAUNCH_HEADER] = launch
        return page

    def board_request(sample=None, image=None, compare=False, refresh=False):
        try:
            started = perf_counter()
            response = board.run(sample, image, compare, refresh)
            response = {**response, "board_request_ms": (perf_counter() - started) * 1000}
        except BOARD_CONNECTION_ERRORS as exc:
            app.logger.warning("PYNQ-Z2: %s", exc)
            return jsonify(error="板卡未响应，请检查供电和网线后重连。",
                           disconnected=True, live_images=board.live_images), 503
        if response.get("error"):
            app.logger.warning("EPV32: %s", response["error"])
            return jsonify(error="实板推理未完成，请重新运行。"), 502
        if sample is not None and (response.get("sample") != sample or
                                   response.get("label") != samples[sample]["label"]):
            return jsonify(error="板上样本与所选图片不一致，请检查板上程序版本。"), 502
        return response

    @app.post("/api/connect")
    def connect():
        return board_request(refresh=True)

    @app.post("/api/infer/<int:sample>")
    def infer(sample):
        if not request.is_json or not 0 <= sample < len(samples):
            return jsonify(error="请选择列表中的样本。"), 400
        if board.live_images:
            status = board_request()
            if isinstance(status, tuple):
                return status
            if status["image_size"] != 8:
                original = STATIC / samples[sample]["image"].removeprefix("/static/")
                with original.open("rb") as source:
                    return infer_stream(source, status["image_size"], True, samples[sample]["label"])
        return board_request(sample)

    @app.post("/api/infer/image")
    def infer_image():
        received = perf_counter()
        if not board.live_images:
            return jsonify(error="请启动支持图片上传的 AutoTile 配置。"), 400
        file = request.files.get("image")
        if file is None:
            return jsonify(error="请选择一张图片。"), 400
        status = board_request()
        if isinstance(status, tuple):
            return status
        return infer_stream(file.stream, status["image_size"], request.form.get("compare") == "true",
                            received=received)

    def infer_stream(stream, size, compare, label=None, received=None):
        started = perf_counter()
        try:
            rgb, preview = image_input(stream, size)
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            return jsonify(error="请上传可读取的 JPEG、PNG 或 WebP 图片。"), 400
        preprocess_ms = (perf_counter() - started) * 1000
        result = board_request(image=rgb, compare=compare)
        if isinstance(result, tuple):
            return result
        service_ms = (perf_counter() - (received if received is not None else started)) * 1000
        return jsonify({**result, "input_preview": preview, "preprocess_ms": preprocess_ms,
                        "service_ms": service_ms, "input_size": size, "label": label, "compared": compare})

    return app


def launch_identity(board):
    selection = [str(HERE), board.host, board.user, board.folder]
    if board.overlay_dir is not None:
        directory = board.overlay_dir.resolve()
        selection.append(str(directory))
        for file in OVERLAY_FILES:
            info = (directory / file).stat()
            selection.append([file, info.st_size, info.st_mtime_ns])
    return json.dumps(selection)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int)
    parser.add_argument("--open", action="store_true", help="Open the interface in the default browser")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--samples-only", action="store_true", help="Use the original sample-only firmware")
    mode.add_argument("--autotile", action="store_true", help="Use the AutoTile comparison firmware")
    mode.add_argument("--quadrants", action="store_true", help="Load the bundled four-quadrant firmware before opening the interface")
    mode.add_argument("--live-image-clock", type=float, metavar="MHz",
                      help="Use an alternate uploaded-image firmware already on the board")
    parser.add_argument("--live-image-folder", help="Select a named image firmware on PYNQ-Z2")
    parser.add_argument("--overlay-dir", type=Path, help="Upload an alternate live-image overlay before opening")
    args = parser.parse_args()
    if args.live_image_folder is not None and args.live_image_clock is None:
        parser.error("--live-image-folder requires --live-image-clock")
    if args.overlay_dir is not None and args.live_image_clock is None:
        parser.error("--overlay-dir requires --live-image-clock")
    defense = not (args.samples_only or args.autotile or args.live_image_clock is not None)
    overlay_dir = args.overlay_dir
    if args.quadrants:
        args.live_image_clock = 30
        args.live_image_folder = QUADRANT_FOLDER
        overlay_dir = QUADRANT_OVERLAY
    elif defense:
        args.live_image_clock = 30
        args.live_image_folder = DEFENSE_FOLDER
        overlay_dir = DEFENSE_OVERLAY
    default_port = 8768 if args.quadrants else 8767 if args.live_image_clock is not None else 8766 if args.autotile else 8765
    port = args.port if args.port is not None else default_port
    url = f"http://127.0.0.1:{port}/"
    board = Board(os.environ.pop("EPV32_DEMO_HOST", "192.168.2.99"),
                  os.environ.pop("EPV32_DEMO_USER", "xilinx"),
                  os.environ.pop("EPV32_DEMO_PASSWORD"), args.autotile, args.live_image_clock,
                  args.live_image_folder, overlay_dir)
    launch = launch_identity(board)
    if args.open:
        occupied = f"本机 {port} 端口已被另一程序或演示配置使用。请关闭对应启动窗口后重试。"
        try:
            with urlopen(url, timeout=1) as page:
                existing = page.headers.get(LAUNCH_HEADER, "")
        except (HTTPError, TimeoutError):
            parser.exit(1, occupied + "\n")
        except URLError:
            existing = None
        if existing is not None:
            if existing != launch:
                parser.exit(1, occupied + "\n")
            print(url, flush=True)
            webbrowser.open(url)
            return

    atexit.register(board.close)
    server = DemoServer("127.0.0.1", port, create_app(board, launch))
    if (args.quadrants or args.overlay_dir is not None) and not args.open:
        print("Loading the image firmware on PYNQ-Z2...", flush=True)
        board.run()
    print(url, flush=True)
    if args.open:
        webbrowser.open(url)
    with server:
        server.serve_forever()


if __name__ == "__main__":
    main()
