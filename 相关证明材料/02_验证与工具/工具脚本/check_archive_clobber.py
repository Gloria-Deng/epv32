#!/usr/bin/env python3
"""Cross-check certified run archives against the certification matrix."""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import io
import json
import os
import sys
import shutil
import hashlib
import tempfile

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


UNREADABLE = set()


CERT = {
    "epv_bisect":   [("03_实验与结果/结构化记录/sim__epv_bisect.json",
                      [("cycles", "cycles"), ("retired", "retired"),
                       ("verdict", "verdict"), ("src_sha", "src_sha")])],
    "epv_selftest": [("03_实验与结果/结构化记录/sim__epv_selftest.json",
                      [("cycles", "cycles"), ("retired", "retired"),
                       ("verdict", "verdict"), ("src_sha", "src_sha")])],
    "nn_bench":     [("03_实验与结果/结构化记录/nn_bench.json",
                      [("ref_cyc", "ref_cycles"), ("epv_cyc", "epv_cycles"),
                       ("speedup", "speedup"),
                       ("mismatch", "bit_exact_mismatches")]),
                     ("03_实验与结果/结构化记录/sim__nn_bench.json",
                      [("src_sha", "src_sha")])],
}


def die(msg):
    raise SystemExit("ARCHIVE_CLOBBER_FAIL: " + msg)


def load(path):
    if not os.path.isfile(path):
        return None
    try:
        with io.open(path, encoding="utf-8") as f:
            return json.load(f)
    except (ValueError, UnicodeDecodeError) as e:


        UNREADABLE.add(os.path.abspath(path))
        return None


def sweep_readability(root):
    bad = []
    want = [os.path.join("03_实验与结果/results", "matrix.json")]
    simdir = os.path.join(root, "03_实验与结果/results", "sim")
    if os.path.isdir(simdir):
        want += ["03_实验与结果/results/sim/" + f for f in sorted(os.listdir(simdir))
                 if f.endswith(".json")]
    for step, archives in CERT.items():
        for rel, _p in archives:
            want.append(rel)
    for rel in dict.fromkeys(want):
        p = os.path.join(root, *rel.split("/"))
        if not os.path.isfile(p):
            continue
        try:
            with io.open(p, encoding="utf-8") as f:
                json.load(f)
        except (ValueError, UnicodeDecodeError) as e:
            raw = open(p, "rb").read()
            bad.append("R7 unreadable-archive: %s exists (%d bytes) but is not "
                       "valid JSON (%s; leading bytes %r) -- a half-written or "
                       "hand-damaged archive; rerun the step that owns it"
                       % (rel, len(raw), e.__class__.__name__, raw[:16]))
    return bad


def check(root):
    bad = sweep_readability(root)
    mpath = os.path.join(root, "03_实验与结果/results", "matrix.json")
    mat = load(mpath)
    if mat is None:
        if os.path.abspath(mpath) in UNREADABLE:
            die("matrix archive is unreadable (see R7 above)")
        die("no matrix archive at %s (run flow/run_all.py first)" % mpath)
    rows = {r["step"]: r for r in mat.get("rows", [])}


    for step in CERT:
        if step not in rows:
            bad.append("R6 step-missing: matrix has no step '%s' but the "
                       "checker expects it -- one of the two was renamed"
                       % step)

    for step, archives in CERT.items():
        row = rows.get(step)
        if row is None:
            continue
        ev = row.get("evidence", {})


        covered = set()
        for rel, pairs in archives:
            ap = os.path.join(root, *rel.split("/"))
            a = load(ap)
            if a is None:
                r1 = ("R1 archive-unreadable: %s" % rel
                      if os.path.abspath(ap) in UNREADABLE
                      else "R1 archive-missing: %s" % rel)
                bad.append("%s (recorded by step %s)" % (r1, step))
                continue
            for mk, ak in pairs:
                covered.add(mk)
                if mk not in ev:
                    bad.append("R2 key-missing-in-matrix: step %s recorded no "
                               "'%s' but the checker certifies it from %s"
                               % (step, mk, rel))
                    continue
                if ak not in a:
                    bad.append("R2 key-missing-in-archive: %s has no field '%s'"
                               % (rel, ak))
                    continue
                if a[ak] != ev[mk]:
                    bad.append("R2 drift: %s says %s=%r while matrix step %s "
                               "recorded %s=%r -- one of them was rewritten "
                               "after the other"
                               % (rel, ak, a[ak], step, mk, ev[mk]))
            if rel.startswith("03_实验与结果/results/sim/"):
                if a.get("tag"):
                    bad.append("R3 tagged-write: certified archive %s was "
                               "written by a --tag %s run" % (rel, a["tag"]))
                cyc, mx = a.get("cycles"), a.get("max_cyc")
                if isinstance(cyc, int) and isinstance(mx, int):
                    if cyc >= mx:
                        bad.append("R4 window-hit: %s ran %s/%s cycles, i.e. "
                                   "it was cut off by its own window and "
                                   "cannot be a certified run" % (rel, cyc, mx))
                if a.get("stop_reason") not in ("COMMIT", "TOHOST", "HALT"):
                    bad.append("R4 stop-reason: %s stopped with %r"
                               % (rel, a.get("stop_reason")))

        for mk in sorted(set(ev) - covered):
            bad.append("R2b uncovered: matrix step %s recorded '%s'=%r "
                       "which no archive check covers -- a number joined "
                       "the evidence without a source to trace it to"
                       % (step, mk, ev[mk]))


    simdir = os.path.join(root, "03_实验与结果/results", "sim")
    if os.path.isdir(simdir):
        for fn in sorted(os.listdir(simdir)):
            if not fn.endswith(".json"):
                continue
            a = load(os.path.join(simdir, fn))
            if not a or not a.get("tag"):
                continue
            want = "%s_%s.json" % (a.get("name"), a["tag"])
            if fn != want:
                bad.append("R5 misfiled: %s carries tag=%s name=%s, it should "
                           "be at %s (a tagged run must never sit on a "
                           "certified path)" % (fn, a["tag"], a.get("name"),
                                               want))
    return bad


def report(bad):
    for b in bad:
        print("  " + b)
    if bad:
        print("ARCHIVE_CLOBBER_FAIL: %d violation(s)" % len(bad))
        return 1
    print("ARCHIVE_CLOBBER_OK: matrix evidence == archives, "
          "no certified archive written by a truncated/tagged run")
    return 0


def digest_all(paths):
    out = {}
    for p in paths:
        if os.path.isfile(p):
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for blk in iter(lambda: f.read(65536), b""):
                    h.update(blk)
            out[p] = h.hexdigest()
    return out


def selftest():
    real = [os.path.join(ROOT, p) for p in
            ("03_实验与结果/结构化记录/matrix.json", "03_实验与结果/结构化记录/sim__epv_bisect.json",
             "03_实验与结果/结构化记录/sim__epv_selftest.json", "03_实验与结果/结构化记录/sim__nn_bench.json",
             "03_实验与结果/结构化记录/nn_bench.json")]
    if not all(os.path.isfile(p) for p in real):


        for p in real:
            if not os.path.isfile(p):
                print("  missing real archive: " + p)
        die("SELFTEST_HAS_NO_BASELINE: cannot prove zero side effects")
    before = digest_all(real)


    base = check(ROOT)
    if base:
        print("[selftest] corpus is already red, cannot grade injections:")
        report(base)
        return 1


    cases = [
        ("cycles-drift",
         "03_实验与结果/结构化记录/sim__epv_bisect.json", "cycles", 9000, "R2 drift", False),
        ("tag-on-certified",
         "03_实验与结果/结构化记录/sim__epv_selftest.json", "tag", "wave", "R3 tagged-write", True),
        ("window-hit",
         "03_实验与结果/结构化记录/sim__epv_selftest.json", "max_cyc", 4532, "R4 window-hit", False),
        ("bench-value-drift",
         "03_实验与结果/结构化记录/nn_bench.json",
         "bit_exact_mismatches", 3, "R2 drift", False),
    ]
    fails = []
    tmp = tempfile.mkdtemp(prefix="clobber_selftest_")

    def stage(label):
        work = os.path.join(tmp, label)
        for rel in (["03_实验与结果/结构化记录/matrix.json", "03_实验与结果/结构化记录/nn_bench.json"]
                    + ["03_实验与结果/results/sim/" + f for f in os.listdir(
                        os.path.join(ROOT, "03_实验与结果/results", "sim"))
                       if f.endswith(".json")]):
            src = os.path.join(ROOT, *rel.split("/"))
            if not os.path.isfile(src):
                continue
            dst = os.path.join(work, *rel.split("/"))
            if not os.path.isdir(os.path.dirname(dst)):
                os.makedirs(os.path.dirname(dst))
            shutil.copyfile(src, dst)
        return work

    def write_json(path, d):
        with io.open(path, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2, ensure_ascii=False)

    def expect(label, want, bad):
        hit = [b for b in bad if want in b]
        if not bad:
            fails.append("%s: injection produced NO violation" % label)
        elif not hit:
            fails.append("%s: red, but not for '%s': %s"
                         % (label, want, bad[0][:120]))
        else:
            print("[selftest] %-18s red as expected -> %s" % (label, hit[0][:96]))

    try:
        for label, rel, key, val, want, allow_new in cases:
            work = stage(label)
            p = os.path.join(work, *rel.split("/"))
            d = load(p)
            if key not in d and not allow_new:
                fails.append("%s: field %s not present in %s" % (label, key, rel))
                continue
            d[key] = val
            write_json(p, d)
            expect(label, want, check(work))


        work = stage("uncovered")
        p = os.path.join(work, "03_实验与结果/results", "matrix.json")
        d = load(p)
        for r in d["rows"]:
            if r["step"] == "epv_bisect":
                r["evidence"]["hand_tweaked_cycles"] = 999999
        write_json(p, d)
        expect("uncovered", "R2b uncovered", check(work))


        work = stage("misfiled")
        p = os.path.join(work, "03_实验与结果/results", "sim", "epv_bisect.json")
        d = load(p)
        d["tag"] = "wave"
        d["name"] = "epv_bisect"
        write_json(p, d)
        expect("misfiled", "R5 misfiled", check(work))


        work = stage("stepmissing")
        p = os.path.join(work, "03_实验与结果/results", "matrix.json")
        d = load(p)
        for r in d["rows"]:
            if r["step"] == "epv_bisect":
                r["step"] = "epv_bisect_v2"
        write_json(p, d)
        expect("stepmissing", "R6 step-missing", check(work))


        work = stage("unreadable")
        vp = os.path.join(work, "03_实验与结果/results", "sim", "epv_bisect.json")
        with open(vp, "wb") as f:
            f.write(b"\x00" * 512)
        r7 = check(work)
        expect("unreadable", "R7 unreadable-archive", r7)
        if any("R7 unreadable-archive" in b for b in r7):
            named = [b for b in r7 if "R7" in b]
            if len(named) != 1 or "epv_bisect.json" not in named[0]:
                fails.append("unreadable: R7 must name exactly the one damaged "
                             "file, got %r" % named)
            else:
                print("[selftest] R7 names one file -> %s" % named[0][:96])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


    after = digest_all(real)
    if after != before:
        fails.append("SELFTEST TOUCHED REAL ARCHIVES")
    else:
        print("[selftest] real archives byte-identical after all injections (%d files)"
              % len(after))
    if fails:
        print("[selftest] SELFTEST_FAILED %d case(s)" % len(fails))
        for f in fails:
            print("   " + f)
        return 1
    print("ARCHIVE_CLOBBER_SELFTEST_OK: %d injections each named their reason"
          % (len(cases) + 4))
    return 0


def main():
    if "--selftest" in sys.argv:
        return selftest()
    root = ROOT
    i = sys.argv.index("--root") if "--root" in sys.argv else -1
    if i > 0:
        root = sys.argv[i + 1]
    return report(check(root))


if __name__ == "__main__":
    sys.exit(main())
