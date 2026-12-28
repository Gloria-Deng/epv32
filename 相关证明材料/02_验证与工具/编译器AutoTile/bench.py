"""Generated bare-metal verification benches (full bytes, never checksum-only)."""
from __future__ import annotations

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import math
import os

from .codegen import c_array, ident
from .ir import Layer, Model, QUANT_KINDS


def generate_cifar_bench(model: Model, hand_source: str, generated_dir: str) -> str:
    graph = model.graph
    p = ident(graph.name)
    rel_hand = os.path.relpath(os.path.abspath(hand_source), os.path.abspath(generated_dir)).replace("\\", "/")
    h0, w0, cin = graph.input_shape
    l1 = graph.tensor("l1")
    l2 = graph.tensor("l2")
    pool = graph.tensor("pool")
    ncls = graph.output_shape[0]
    n1, n2 = math.prod(l1), math.prod(l2)
    return f'''/* Generated EPV-AutoTile four-way CIFAR comparison. */
#include "epv32_hw.h"
#define main cifar_hand_main
#include "{rel_hand}"
#undef main
#include "autotile_{p}.c"
#include "autotile_{p}_expected.h"

static uint32_t m_scalar_epv, m_auto_scalar, m_auto_epv;
static uint32_t m_py_scalar, m_py_auto, m_py_epv, m_py_layers;
static uint64_t auto_cyc, auto_inst;
static uint64_t ac0, ac1, ai0, ai1;

static int cmp_pair(const char *tag, const int8_t *a, const int8_t *b, int n)
{{
  int bad = 0, shown = 0;
  for (int i = 0; i < n; ++i) if (a[i] != b[i]) {{
    ++bad;
    if (shown++ < 3) {{
      epv_puts("AT_MISMATCH "); epv_puts(tag); epv_puts(" i="); epv_putu((uint32_t)i);
      epv_puts(" a="); epv_puti(a[i]); epv_puts(" b="); epv_puti(b[i]); epv_puts("\\n");
    }}
  }}
  return bad;
}}

int main(void)
{{
  int8_t auto_logits[{ncls}];
  epv_puts("AUTOTILE_CIFAR_BEGIN\\n");
  for (int s = 0; s < CIF_NSIM; ++s) {{
    for (int i = 0; i < ACT0_N; ++i) act0[i] = cif_img[(long)s * ACT0_N + i];
    net_ref();
    net_epv();
    ac0 = epv_rd_cycle(); ai0 = epv_rd_instret();
    at_{p}_forward(cif_img + (long)s * ACT0_N, auto_logits);
    ac1 = epv_rd_cycle(); ai1 = epv_rd_instret();
    auto_cyc += ac1 - ac0; auto_inst += ai1 - ai0;

    m_scalar_epv += cmp_pair("scalar-epv-l1", l1r, l1e, L1_N);
    m_scalar_epv += cmp_pair("scalar-epv-l2", l2r, l2e, L2_N);
    m_scalar_epv += cmp_pair("scalar-epv-pool", pfr, pfe, CIF_CIN);
    m_scalar_epv += cmp_pair("scalar-epv-logits", lgr, lge, CIF_NCLS);
    m_auto_scalar += cmp_pair("auto-scalar-l1", at_{p}_l1, l1r, {n1});
    m_auto_scalar += cmp_pair("auto-scalar-l2", at_{p}_l2, l2r, {n2});
    m_auto_scalar += cmp_pair("auto-scalar-pool", at_{p}_pool, pfr, {math.prod(pool)});
    m_auto_scalar += cmp_pair("auto-scalar-logits", auto_logits, lgr, {ncls});
    m_auto_epv += cmp_pair("auto-epv-l1", at_{p}_l1, l1e, {n1});
    m_auto_epv += cmp_pair("auto-epv-l2", at_{p}_l2, l2e, {n2});
    m_auto_epv += cmp_pair("auto-epv-pool", at_{p}_pool, pfe, {math.prod(pool)});
    m_auto_epv += cmp_pair("auto-epv-logits", auto_logits, lge, {ncls});

    m_py_scalar += cmp_pair("py-scalar-l1", at_{p}_py_l1 + (long)s * {n1}, l1r, {n1});
    m_py_scalar += cmp_pair("py-scalar-l2", at_{p}_py_l2 + (long)s * {n2}, l2r, {n2});
    m_py_scalar += cmp_pair("py-scalar-pool", at_{p}_py_pool + (long)s * {math.prod(pool)}, pfr, {math.prod(pool)});
    m_py_scalar += cmp_pair("py-scalar-logits", at_{p}_py_logits + (long)s * {ncls}, lgr, {ncls});
    m_py_auto += cmp_pair("py-auto-l1", at_{p}_py_l1 + (long)s * {n1}, at_{p}_l1, {n1});
    m_py_auto += cmp_pair("py-auto-l2", at_{p}_py_l2 + (long)s * {n2}, at_{p}_l2, {n2});
    m_py_auto += cmp_pair("py-auto-pool", at_{p}_py_pool + (long)s * {math.prod(pool)}, at_{p}_pool, {math.prod(pool)});
    m_py_auto += cmp_pair("py-auto-logits", at_{p}_py_logits + (long)s * {ncls}, auto_logits, {ncls});
    m_py_epv += cmp_pair("py-epv-l1", at_{p}_py_l1 + (long)s * {n1}, l1e, {n1});
    m_py_epv += cmp_pair("py-epv-l2", at_{p}_py_l2 + (long)s * {n2}, l2e, {n2});
    m_py_epv += cmp_pair("py-epv-pool", at_{p}_py_pool + (long)s * {math.prod(pool)}, pfe, {math.prod(pool)});
    m_py_epv += cmp_pair("py-epv-logits", at_{p}_py_logits + (long)s * {ncls}, lge, {ncls});
    m_py_layers += cmp_pair("py-layer-bytes", at_{p}_py_l1 + (long)s * {n1}, l1r, {n1});
  }}
  epv_puts("NSAMP "); epv_putu(CIF_NSIM);
  epv_puts("\\nREF_CYC "); epv_putu64(cyc_ref);
  epv_puts("\\nEPV_CYC "); epv_putu64(cyc_epv);
  epv_puts("\\nAUTO_CYC "); epv_putu64(auto_cyc);
  epv_puts("\\nREF_INST "); epv_putu64(ins_ref);
  epv_puts("\\nEPV_INST "); epv_putu64(ins_epv);
  epv_puts("\\nAUTO_INST "); epv_putu64(auto_inst);
  epv_puts("\\nMISMATCH_SCALAR_EPV "); epv_putu(m_scalar_epv);
  epv_puts("\\nMISMATCH_AUTO_SCALAR "); epv_putu(m_auto_scalar);
  epv_puts("\\nMISMATCH_AUTO_EPV "); epv_putu(m_auto_epv);
  epv_puts("\\nMISMATCH_PY_SCALAR "); epv_putu(m_py_scalar);
  epv_puts("\\nMISMATCH_PY_AUTO "); epv_putu(m_py_auto);
  epv_puts("\\nMISMATCH_PY_EPV "); epv_putu(m_py_epv);
  epv_puts("\\nPY_LAYER_MISMATCH "); epv_putu(m_py_layers);
  epv_puts("\\nAUTOTILE_CIFAR_DONE\\n");
  if (m_scalar_epv || m_auto_scalar || m_auto_epv || m_py_scalar || m_py_auto || m_py_epv || m_py_layers)
    epv_exit(101);
  epv_exit(0);
  return 0;
}}
'''


def _scalar_window(layer: Layer) -> tuple[list[str], str, str]:
    if len(layer.kernel) == 1:
        length = layer.input_shape[0]
        coords = [f"      int x=pos*{layer.stride[0]}+k-{layer.pads[0][0]};"]
        return coords, f"x>=0 && x<{length}", "x"
    ih, iw = layer.input_shape[:2]
    ow, kw = layer.output_shape[1], layer.kernel[1]
    sh, sw = layer.stride
    top, left = (pad[0] for pad in layer.pads)
    coords = [f"      int y=(pos/{ow})*{sh}+k/{kw}-{top};",
              f"      int x=(pos%{ow})*{sw}+k%{kw}-{left};"]
    return coords, f"y>=0 && y<{ih} && x>=0 && x<{iw}", f"(y*{iw}+x)"


def generate_kws_bench(model: Model) -> str:
    graph = model.graph
    p = ident(graph.name)
    nsamp = len(model.test_inputs)
    nout = math.prod(graph.output_shape)
    declarations, bodies, checks = [], [], []
    for layer in graph.layers:
        name = ident(layer.output_name)
        n = math.prod(layer.output_shape)
        declarations.append(f"static int8_t at_{p}_scalar_{name}[{n}];")
        symbol = ident(layer.name)
        weights = f"at_{p}_scalar_w_{symbol}"
        if layer.kind in QUANT_KINDS:
            declarations.append(c_array(weights, "int8_t", layer.weights))
        cin, cout = layer.channels_in, layer.channels_out
        body = [f"static void at_{p}_scalar_op_{name}(const int8_t *in, int8_t *out) {{",
                f"  const int cin={cin}, cout={cout};"]
        requant = f"at_{p}_requant(acc, at_{p}_m_{symbol}[oc], {layer.shift}, {layer.zero_point})"
        if layer.kind == "relu":
            body += [f"  for (int i=0; i<{n}; ++i) out[i] = in[i] < 0 ? 0 : in[i];"]
        elif layer.kind == "fc":
            body += [f"  for (int oc=0; oc<cout; ++oc) {{ int32_t acc=at_{p}_b_{symbol}[oc];",
                     f"    for (int c=0; c<cin; ++c) acc += (int32_t)in[c] * {weights}[oc*cin+c];",
                     f"    out[oc]={requant};", "  }"]
        else:
            taps = math.prod(layer.kernel)
            positions = n // cout
            coords, valid, offset = _scalar_window(layer)
            body.append(f"  for (int pos=0; pos<{positions}; ++pos) for (int oc=0; oc<cout; ++oc) {{")
            if layer.kind == "maxpool":
                body += ["    int best = -128;",
                         f"    for (int k=0; k<{taps}; ++k) {{", *coords,
                         f"      int value = {valid} ? in[{offset}*cin+oc] : {layer.pad_value};",
                         "      if (value>best) best=value;",
                         "    }", "    out[pos*cout+oc]=(int8_t)best;"]
            else:
                body += [f"    int32_t acc = at_{p}_b_{symbol}[oc];",
                         f"    for (int k=0; k<{taps}; ++k) {{", *coords,
                         f"      if (!({valid})) continue;"]
                if layer.kind == "depthwise":
                    body.append(f"      acc += (int32_t)in[{offset}*cin+oc] * {weights}[oc*{taps}+k];")
                else:
                    body.append(f"      for (int c=0; c<cin; ++c) acc += (int32_t)in[{offset}*cin+c] * {weights}[(oc*{taps}+k)*cin+c];")
                body += ["    }", f"    out[pos*cout+oc] = {requant};"]
            body.append("  }")
        body.append("}")
        bodies += body
        checks += [f'    {{ int nbad=cmp_pair("scalar-auto-{layer.output_name}", at_{p}_scalar_{name}, at_{p}_{name}, {n}); bad+=nbad; scalar_auto_mismatch+=(uint32_t)nbad; }}',
                   f'    {{ int nbad=cmp_pair("py-scalar-{layer.output_name}", at_{p}_py_{name} + (long)s * {n}, at_{p}_scalar_{name}, {n}); bad+=nbad; py_scalar_mismatch+=(uint32_t)nbad; }}',
                   f'    {{ int nbad=cmp_pair("py-auto-{layer.output_name}", at_{p}_py_{name} + (long)s * {n}, at_{p}_{name}, {n}); bad+=nbad; py_auto_mismatch+=(uint32_t)nbad; }}']
    scalar_forward = [f"static void at_{p}_scalar_forward(const int8_t *input) {{"]
    tensors = {graph.input_name: "input"}
    for layer in graph.layers:
        name = ident(layer.output_name)
        target = f"at_{p}_scalar_{name}"
        scalar_forward.append(f"  at_{p}_scalar_op_{name}({tensors[layer.input_name]}, {target});")
        tensors[layer.output_name] = target
    scalar_forward.append("}")
    decl_text, body_text, forward_text = "\n".join(declarations), "\n".join(bodies), "\n".join(scalar_forward)
    cmps = "\n".join(checks)
    output_name = ident(graph.output_name)
    return f'''/* Generated KWS callable-interface smoke bench: scalar C, EPV and Python. */
#include <stddef.h>
#include "epv32_hw.h"
#include "autotile_{p}.c"
#include "autotile_{p}_expected.h"
void *memcpy(void *d, const void *s, size_t n) {{ unsigned char *x=d; const unsigned char *y=s; while(n--) *x++=*y++; return d; }}
void *memset(void *d, int v, size_t n) {{ unsigned char *x=d; while(n--) *x++=(unsigned char)v; return d; }}
{decl_text}
{body_text}
{forward_text}
static uint32_t mismatches, scalar_auto_mismatch, py_scalar_mismatch, py_auto_mismatch;
static uint64_t run_cyc, run_inst;

static int cmp_pair(const char *tag, const int8_t *a, const int8_t *b, int n)
{{
  int bad = 0;
  for (int i = 0; i < n; ++i) if (a[i] != b[i]) {{
    if (bad < 3) {{
      epv_puts("KWS_MISMATCH "); epv_puts(tag); epv_puts(" i="); epv_putu((uint32_t)i);
      epv_puts(" a="); epv_puti(a[i]); epv_puts(" b="); epv_puti(b[i]); epv_puts("\\n");
    }}
    ++bad;
  }}
  return bad;
}}

int main(void)
{{
  int8_t output[{nout}];
  epv_puts("AUTOTILE_KWS_BEGIN\\n");
  for (int s = 0; s < {nsamp}; ++s) {{
    int bad = 0;
    uint64_t c0 = epv_rd_cycle(), i0 = epv_rd_instret();
    at_{p}_forward(at_{p}_test_inputs + (long)s * {math.prod(graph.input_shape)}, output);
    uint64_t c1 = epv_rd_cycle(), i1 = epv_rd_instret();
    run_cyc += c1 - c0; run_inst += i1 - i0;
    at_{p}_scalar_forward(at_{p}_test_inputs + (long)s * {math.prod(graph.input_shape)});
{cmps}
    {{ int nbad=cmp_pair("scalar-auto-output", at_{p}_scalar_{output_name}, output, {nout}); bad+=nbad; scalar_auto_mismatch+=(uint32_t)nbad; }}
    {{ int nbad=cmp_pair("py-auto-output", at_{p}_py_{output_name} + (long)s * {nout}, output, {nout}); bad+=nbad; py_auto_mismatch+=(uint32_t)nbad; }}
    mismatches += (uint32_t)bad;
  }}
  epv_puts("NSAMP "); epv_putu({nsamp});
  epv_puts("\\nAUTO_CYC "); epv_putu64(run_cyc);
  epv_puts("\\nAUTO_INST "); epv_putu64(run_inst);
  epv_puts("\\nMISMATCH_SCALAR_AUTO "); epv_putu(scalar_auto_mismatch);
  epv_puts("\\nMISMATCH_PY_SCALAR "); epv_putu(py_scalar_mismatch);
  epv_puts("\\nMISMATCH_PY_AUTO "); epv_putu(py_auto_mismatch);
  epv_puts("\\nMISMATCH "); epv_putu(mismatches);
  epv_puts("\\nAUTOTILE_KWS_DONE\\n");
  if (mismatches || scalar_auto_mismatch || py_scalar_mismatch || py_auto_mismatch) epv_exit(102);
  epv_exit(0);
  return 0;
}}
'''
