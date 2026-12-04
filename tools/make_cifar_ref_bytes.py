#!/usr/bin/env python3
"""Generate full per-layer Python reference bytes from cifar_int8.h.

The existing header stores only layer byte sums plus full logits.  Kernel arms
need the stronger promised check: every L1/L2/pool/logit byte on all 24 images.
This script is a local, independent integer reference; it does not train, fetch,
or modify the generated CIFAR data header.
"""
import hashlib
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "sw", "bench", "cifar_int8.h")
OUT = os.path.join(ROOT, "sw", "bench", "cifar_ref_bytes.h")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def parse_array(txt, name):
    m = re.search(r"static const (?:int8_t|int32_t) %s\[[^\]]*\] = \{(.*?)\};" % name,
                  txt, re.S)
    if not m:
        raise SystemExit("missing array " + name)
    return [int(x) for x in re.findall(r"-?\d+", m.group(1))]


def parse_int(txt, name):
    m = re.search(r"(?m)^#define\s+%s\s+(\d+)$" % name, txt)
    if not m:
        raise SystemExit("missing define " + name)
    return int(m.group(1))


def requant(acc, mult, shift, rb):
    t = (acc * mult + (1 << 30)) >> 31
    if shift > 0:
        t += 1 << (shift - 1)
    if shift <= 0:
        v = t
    elif t >= 0:
        v = t >> shift
    else:
        mag = -t
        v = -((mag >> shift) + (1 if mag & ((1 << shift) - 1) else 0))
    v += rb
    return 127 if v > 127 else (-128 if v < -128 else v)


def compute(txt):
    h0, w0 = parse_int(txt, "CIF_H0"), parse_int(txt, "CIF_W0")
    h1, w1 = parse_int(txt, "CIF_H1"), parse_int(txt, "CIF_W1")
    h2, w2 = parse_int(txt, "CIF_H2"), parse_int(txt, "CIF_W2")
    cin, cout = parse_int(txt, "CIF_CIN"), parse_int(txt, "CIF_COUT")
    nsim, ncls = parse_int(txt, "CIF_NSIM"), parse_int(txt, "CIF_NCLS")
    rb = parse_int(txt, "CIF_RB")
    s1, s2, sf = (parse_int(txt, x) for x in ("CIF_S1", "CIF_S2", "CIF_SF"))
    img = parse_array(txt, "cif_img")
    w1q, w2q = parse_array(txt, "cif_w1"), parse_array(txt, "cif_w2")
    b1, b2 = parse_array(txt, "cif_b1"), parse_array(txt, "cif_b2")
    m1, m2 = parse_array(txt, "cif_m1"), parse_array(txt, "cif_m2")
    wf, bf, mf = (parse_array(txt, x) for x in ("cif_wf", "cif_bf", "cif_mf"))

    l1_all, l2_all, pool_all, logits_all = [], [], [], []
    for s in range(nsim):
        act = img[s * h0 * w0 * cin:(s + 1) * h0 * w0 * cin]
        layers = []
        for (hi, wi, ho, wo, wg, bg, mg, shift) in (
                (h0, w0, h1, w1, w1q, b1, m1, s1),
                (h1, w1, h2, w2, w2q, b2, m2, s2)):
            out = []
            for y in range(ho):
                for x in range(wo):
                    for oc in range(cout):
                        acc = bg[oc]
                        for k in range(9):
                            for c in range(cin):
                                av = act[((y + k // 3) * wi + x + k % 3) * cin + c]
                                wv = wg[oc * 9 * cin + k * cin + c]
                                acc += av * wv
                        q = requant(acc, mg[oc], shift, rb)
                        out.append(q if q > 0 else 0)
            layers.append(out)
            act = out
        l1, l2 = layers
        pool = [max(l2[p * cin + c] for p in range(16)) for c in range(cin)]
        logits = []
        for j in range(ncls):
            acc = bf[j] + sum(pool[c] * wf[j * cin + c] for c in range(cin))
            logits.append(requant(acc, mf[j], sf, rb))
        l1_all.append(l1); l2_all.append(l2); pool_all.append(pool); logits_all.append(logits)

    for name, got, exp in (("cif_exp_l1", [sum(x) for x in l1_all], parse_array(txt, "cif_exp_l1")),
                           ("cif_exp_l2", [sum(x) for x in l2_all], parse_array(txt, "cif_exp_l2")),
                           ("cif_exp_pool", [sum(x) for x in pool_all], parse_array(txt, "cif_exp_pool")),
                           ("cif_exp_lgsum", [sum(x) for x in logits_all], parse_array(txt, "cif_exp_lgsum"))):
        if got != exp:
            raise SystemExit("Python reference disagrees with existing " + name)
    flat_logits = [x for row in logits_all for x in row]
    if flat_logits != parse_array(txt, "cif_expect_logits"):
        raise SystemExit("Python reference disagrees with existing logits bytes")
    argmax = [max(range(ncls), key=lambda j: row[j]) for row in logits_all]
    if argmax != parse_array(txt, "cif_exp_argmax"):
        raise SystemExit("Python reference disagrees with existing argmax")
    return l1_all, l2_all, pool_all, logits_all


def format_array(name, dims, data):
    lines = ["static const int8_t %s[%s] = {" % (name, "][".join(map(str, dims)))]
    for row in data:
        vals = list(row)
        for i in range(0, len(vals), 16):
            lines.append("  " + ", ".join(str(x) for x in vals[i:i + 16]) + ",")
    lines.append("};")
    return "\n".join(lines)


def render(txt):
    l1, l2, pool, logits = compute(txt)
    nsim = parse_int(txt, "CIF_NSIM")
    n1 = parse_int(txt, "CIF_H1") * parse_int(txt, "CIF_W1") * parse_int(txt, "CIF_COUT")
    n2 = parse_int(txt, "CIF_H2") * parse_int(txt, "CIF_W2") * parse_int(txt, "CIF_COUT")
    body = [
        "/* GENERATED by tools/make_cifar_ref_bytes.py -- do not edit by hand.",
        " * Source cifar_int8.h sha256: %s" % sha(SRC),
        " * Full independent Python reference bytes for all 24 images. */",
        "#ifndef CIFAR_REF_BYTES_H", "#define CIFAR_REF_BYTES_H",
        format_array("cif_ref_l1", (nsim, n1), l1),
        format_array("cif_ref_l2", (nsim, n2), l2),
        format_array("cif_ref_pool", (nsim, parse_int(txt, "CIF_CIN")), pool),
        format_array("cif_ref_logits", (nsim, parse_int(txt, "CIF_NCLS")), logits),
        "#endif /* CIFAR_REF_BYTES_H */", "",
    ]
    return "\n\n".join(body)


def main():
    txt = open(SRC, encoding="utf-8").read()
    content = render(txt)
    if "--check" in sys.argv:
        if not os.path.isfile(OUT) or open(OUT, encoding="utf-8").read() != content:
            raise SystemExit("CIFAR_REF_STALE: run python tools/make_cifar_ref_bytes.py")
        print("CIFAR_REF_BYTES_OK", sha(OUT))
        return 0
    tmp = OUT + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, OUT)
    print("CIFAR_REF_BYTES_WROTE", OUT.replace("\\", "/"), sha(OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
