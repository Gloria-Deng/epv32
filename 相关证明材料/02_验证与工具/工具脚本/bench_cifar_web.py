"""Measure real image uploads in a browser with successive PYNQ-Z2 overlays."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import csv
import os
from pathlib import Path
import sys
from threading import Thread
from time import perf_counter

import numpy as np
from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "demo/pynq_z2"))
from server import Board, create_app


METRICS = ("total_ms", "browser_request_ms", "display_ms", "service_ms", "preprocess_ms",
           "board_request_ms", "arm_wait_ms", "axi_upload_ms", "axi_read_ms", "cycles", "clock_mhz")
INTERACTION_METRICS = ("click_to_frame_ms", "click_delay_ms", "request_setup_ms", "result_update_ms",
                       "frame_wait_ms")


def measure(browser, board, images, compare, expected_clock=None):
    started = perf_counter()
    clock = board.run()["clock_mhz"]
    setup_ms = (perf_counter() - started) * 1000
    if expected_clock is not None and round(clock, 3) != round(expected_clock, 3):
        board.close()
        raise RuntimeError(f"Board reported {clock:.5f} MHz, expected {expected_clock:.5f} MHz")
    server = make_server("127.0.0.1", 0, create_app(board), threaded=True)
    serving = Thread(target=server.serve_forever, daemon=True)
    serving.start()
    page = browser.new_page()
    page.add_init_script("""document.addEventListener('epv32-image-result', event => {
      window.epv32Measurement = event.detail;
    });""")
    try:
        started = perf_counter()
        page.goto(f"http://127.0.0.1:{server.server_port}/")
        page.wait_for_function("document.querySelector('#connection').classList.contains('connected')")
        page_ms = (perf_counter() - started) * 1000
        for image in images:
            page.locator("#upload").set_input_files(image)
            page.locator("#compare").set_checked(compare)
            page.evaluate("window.epv32Measurement = null")
            page.locator("#run").click()
            result = page.wait_for_function("window.epv32Measurement").json_value()
            yield image.name, setup_ms, page_ms, result
    finally:
        page.close()
        server.shutdown()
        serving.join()
        board.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--overlay", nargs=2, metavar=("LABEL", "DIRECTORY"), action="append", required=True,
                        help="label and local directory for one block, in measurement order")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--channel", default="msedge")
    parser.add_argument("--expected-clock-mhz", type=float, help="required measured clock, rounded to 0.001 MHz")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    password = os.environ.pop("EPV32_DEMO_PASSWORD")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    runs = {}
    with sync_playwright() as playwright, args.out.open("w", encoding="utf-8", newline="") as output:
        browser = playwright.chromium.launch(channel=args.channel, headless=True)
        writer = csv.writer(output)
        writer.writerow(("label", "block", "image", "overlay_setup_ms", "page_ready_ms", *METRICS,
                         *INTERACTION_METRICS,
                         "prediction", *(f"score{i}" for i in range(10))))
        for block, (label, directory) in enumerate(args.overlay, start=1):
            board = Board(os.environ.get("EPV32_DEMO_HOST", "192.168.2.99"),
                          os.environ.get("EPV32_DEMO_USER", "xilinx"), password, live_image_clock=30,
                          live_image_folder=f"epv32-cifar-live-web-bench-{block}", overlay_dir=Path(directory))
            for name, setup_ms, page_ms, result in measure(
                    browser, board, args.images, args.compare, args.expected_clock_mhz):
                writer.writerow((label, block, name, f"{setup_ms:.3f}", f"{page_ms:.3f}",
                                 *(result.get(metric) for metric in (*METRICS, *INTERACTION_METRICS)),
                                 result["prediction"], *result["scores"]))
                runs.setdefault(label, []).append(result)
            output.flush()
            print(f"{label}, block {block}: {len(args.images)} uploads", flush=True)
        browser.close()

    for label, results in runs.items():
        print(f"{label}, {len(results)} uploads", flush=True)
        for metric in (*METRICS, *INTERACTION_METRICS):
            values = [result[metric] for result in results if metric in result]
            if values:
                middle, high = np.percentile(values, (50, 95))
                print(f"  {metric}: median {middle:.3f}, p95 {high:.3f}", flush=True)


if __name__ == "__main__":
    main()
