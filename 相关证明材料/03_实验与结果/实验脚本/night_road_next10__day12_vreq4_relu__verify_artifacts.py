#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Check the day-12 VREQ4.RELU reports against their raw JSON/CSV records."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "flow"))
sys.path.insert(0, str(ROOT / "tools"))
import check_encoding_consistency as enc

E_COLUMNS = ('pc', 'vwr', 'vd', 'v127_96', 'v95_64', 'v63_32', 'v31_0', 'vcfg_written', 'vcfg')
TRACE_HEADER = re.compile(r'record=(\d+) rtl_epv_index=(\d+) iss_epv_index=(\d+)')


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def first_difference(location, expected, actual):
    for column, value in expected.items():
        found = actual.get(column, '<missing>')
        if str(value) != str(found):
            return f'{location} column={column} expected={value} actual={found}'
    return None


def relu_difference_at(production, csv_rows, trace_path: Path):
    trace = trace_path.name
    body = trace_path.read_text(encoding='utf-8').split('RTL_FINAL_LOGITS ', 1)[0].splitlines()
    count = production['vreq4_relu_dynamic_rtl']
    records = production['vreq4_relu_records']
    for source, actual in ((trace, len(body)), ('production_epv.json', len(records)),
                           ('vreq4_relu_records.csv', len(csv_rows))):
        expected = 3 * count if source == trace else count
        if actual != expected:
            column = 'trace_lines' if source == trace else 'row_count'
            return f'{source} column={column} expected={expected} actual={actual}'
    for offset, (saved, exported) in enumerate(zip(records, csv_rows, strict=True)):
        sequence = offset + 1
        title, rtl, iss = body[3*offset:3*offset+3]
        match = TRACE_HEADER.fullmatch(title)
        if match is None:
            return f'{trace} sequence={sequence} column=header expected=record/rtl_epv_index/iss_epv_index actual={title}'
        number, rtl_index, iss_index = map(int, match.groups())
        origin = f'{trace} sequence={sequence}'
        difference = first_difference(origin, {'sequence': sequence, 'epv_record_index': rtl_index},
                                      {'sequence': number, 'epv_record_index': iss_index})
        if difference:
            return difference
        rtl_words, iss_words = rtl.split(), iss.split()
        for prefix, words in (('RTL', rtl_words), ('ISS', iss_words)):
            if words[:2] != [prefix, 'E'] or len(words) != 2 + len(E_COLUMNS):
                return f'{origin} column={prefix} expected=E_RECORD actual={" ".join(words)}'
        expected = dict(zip(E_COLUMNS, rtl_words[2:], strict=True))
        difference = first_difference(f'{origin} ISS', expected, dict(zip(E_COLUMNS, iss_words[2:], strict=True)))
        if difference:
            return difference
        expected['pc'] = '0x' + expected['pc']
        expected = {'sequence': sequence, 'epv_record_index': rtl_index, **expected}
        for source, actual in (('production_epv.json', saved), ('vreq4_relu_records.csv', exported)):
            difference = first_difference(f'{source} sequence={sequence}', expected, actual)
            if difference:
                return difference
    return None


def coverage_difference(names, default_seen, production_seen, rows):
    by_name = {row['mnemonic']: row for row in rows}
    for name in names:
        default_count = default_seen.get(name, 0)
        production_count = production_seen.get(name, 0)
        combined = default_count + production_count
        expected = {'mnemonic': name, 'default_dynamic': default_count,
                    'production_dynamic': production_count, 'combined_dynamic': combined, 'recorded': combined > 0}
        difference = first_difference(f'coverage.csv mnemonic={name}', expected, by_name.get(name, {}))
        if difference:
            return difference
    return None


def verify(here: Path = HERE, root: Path = ROOT, quiet: bool = False):
    default = json.loads((here / "default_epv.json").read_text(encoding="utf-8"))
    production = json.loads((here / "production_epv.json").read_text(encoding="utf-8"))
    summary = json.loads((here / "summary.json").read_text(encoding="utf-8"))
    rtl_result = json.loads((here / "production_rtl_result.json").read_text(encoding="utf-8"))
    public_default = json.loads((root / "03_实验与结果/results/isco_probe/epv.json").read_text(encoding="utf-8"))
    row = production["rows"][0]
    with (here / "coverage.csv").open(encoding="utf-8", newline="") as handle:
        coverage = list(csv.DictReader(handle))
    with (here / "vreq4_relu_records.csv").open(encoding="utf-8", newline="") as handle:
        relu = list(csv.DictReader(handle))
    table = enc.parse_rtl_table(str(root / "01_设计源码/rtl/epv32_defs.vh"))
    names = [key.split('_', 2)[-1] for key in table]
    default_seen = default['epv_seen']
    production_seen = row['epv_by_mnemonic']
    combined_seen = sum(default_seen.get(name, 0) + production_seen.get(name, 0) > 0 for name in names)
    trace_path = here / "logs_production_vreq4_relu.txt"
    differences = {
        'relu_csv_records': relu_difference_at(row, relu, trace_path),
        'coverage_counts_match_results': coverage_difference(names, default_seen, production_seen, coverage),
    }
    checks = {
        "default_comparable_7": default["n_comparable"] == 7,
        "default_all_projections_agree": all(default[key] == 7 for key in
            ("n_agree_reg", "n_agree_store", "n_agree_epv", "n_agree_trap", "n_agree_epv_bus")),
        "default_complete_7": default["n_complete"] == 7,
        "default_19_of_20": default["epv_instructions_seen"] == 19 and
                            default["epv_instructions_total"] == 20,
        "default_only_relu_missing": default["epv_never_compared"] == ["VREQ4_RELU"],
        "default_rows_match_public_archive": default["rows"] == public_default["rows"],
        "production_macro_recorded": production["production_macro"] == "+define+EPV_ENABLE_VREQ4_RELU",
        "iss_relu_enabled": production["iss_requant_relu_enable"] is True,
        "production_all_agree": production["all_agree"] is True,
        "production_relu_executed": row["vreq4_relu_dynamic_rtl"] > 0,
        "production_relu_count_equal": row["vreq4_relu_dynamic_rtl"] == row["vreq4_relu_dynamic_iss"],
        "production_relu_vectors_equal": row["vreq4_relu_vectors_agree"] is True,
        "production_final_logits_equal": row["final_logits_agree"] is True,
        "production_uart_equal": row["uart_agree"] is True,
        "raw_rtl_result_matches": rtl_result.get("uart", "") == row["rtl_uart"] and
                                  rtl_result.get("cycles") == row["rtl_cycles"],
        "relu_csv_records": differences['relu_csv_records'] is None,
        "coverage_has_20_rows": len(coverage) == 20,
        "coverage_names_match_rtl": {item["mnemonic"] for item in coverage} == set(names),
        "coverage_counts_match_results": differences['coverage_counts_match_results'] is None,
        "combined_20_of_20": combined_seen == summary["combined"]["instructions_seen"] == 20 and
                             summary["combined"]["instructions_total"] == 20 and
                             summary["combined"]["coverage"] == "20/20",
        "combined_all_agree": summary["combined"]["all_agree"] is True,
        "firmware_hash_matches": row["firmware_sha256"] == sha(root / row["firmware_source"]),
        "no_public_changes_claimed": summary["public_file_changes_required"] is False,
    }
    lines = []
    for name, passed in checks.items():
        difference = differences.get(name)
        detail = f' {difference}' if difference else ''
        line = ("PASS " if passed else "FAIL ") + name + detail
        lines.append(line)
        if not quiet:
            print(line)
    summary_line = "VERIFY %d/%d" % (sum(checks.values()), len(checks))
    lines.append(summary_line)
    if not quiet:
        print(summary_line)
    return (0 if all(checks.values()) else 1), "\n".join(lines)


def _mutate_csv(path: Path, selector: dict, edits: dict):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        columns = reader.fieldnames
    item = next(row for row in rows if all(row[c] == v for c, v in selector.items()))
    item.update(edits)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, columns)
        writer.writeheader()
        writer.writerows(rows)


def selftest() -> int:
    """Negative mutation self-test on an isolated temporary copy (never touches live artifacts)."""
    artifacts = ("default_epv.json", "production_epv.json", "summary.json",
                 "production_rtl_result.json", "logs_production_vreq4_relu.txt",
                 "coverage.csv", "vreq4_relu_records.csv")
    cases = (
        ("writeback_v31_0", "vreq4_relu_records.csv", {"sequence": "1"},
         {"v31_0": "00000000"}, "sequence=1 column=v31_0 expected=002d0500 actual=00000000"),
        ("coverage_vdot2t_move", "coverage.csv", {"mnemonic": "VDOT2T"},
         {"default_dynamic": "0", "production_dynamic": "275"},
         "mnemonic=VDOT2T column=default_dynamic expected=275 actual=0"),
    )
    with tempfile.TemporaryDirectory(prefix="vreq4_verify_selftest_") as tmp:
        box = Path(tmp)
        for name in artifacts:
            shutil.copyfile(HERE / name, box / name)
        rc0, out0 = verify(box, ROOT, quiet=True)
        if rc0 != 0 or "VERIFY 23/23" not in out0:
            print(f"SELFTEST_FAIL baseline rc={rc0} out={out0}")
            return 1
        for label, filename, selector, edits, expect in cases:
            target = box / filename
            saved = target.read_bytes()
            _mutate_csv(target, selector, edits)
            try:
                rc_bad, out_bad = verify(box, ROOT, quiet=True)
            finally:
                target.write_bytes(saved)
            if rc_bad == 0 or expect not in out_bad:
                print(f"SELFTEST_FAIL case={label} rc={rc_bad} expect={expect!r} out={out_bad}")
                return 1
            rc_restored, out_restored = verify(box, ROOT, quiet=True)
            if rc_restored != 0 or "VERIFY 23/23" not in out_restored:
                print(f"SELFTEST_FAIL restore case={label} rc={rc_restored}")
                return 1
            print(f"[selftest] {label}: caught ({expect}) & restored PASS")
    print("VREQ4_VERIFY_SELFTEST_OK 2/2")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true",
                        help="run negative mutation tests on an isolated temporary copy")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    rc, _ = verify(HERE, ROOT, quiet=False)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
