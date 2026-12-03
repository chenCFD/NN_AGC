#!/usr/bin/env python3
"""
quantize.py
Convert the float versions of gru.c / gru.h / gru_data.c / agc.h to INT8 or INT16,
and report model size reduction, compute cost, measured speedup and accuracy change.

Usage
  python quantize.py --src-dir src_fp32 --bits 8                  # INT8  -> int8_out/
  python quantize.py --src-dir src_fp32 --bits 16                 # INT16 -> int16_out/
  python quantize.py --src-dir src_fp32 --bits 8 --feat feat.npy  # estimate accuracy and benchmark speed with real features
  Options:
    --out-dir DIR      output folder (default: int8_out / int16_out)
    --per-tensor       share one scale across each weight tensor (default: per-row)
    --no-bench         skip the benchmark (theoretical numbers only, no C compiler needed)
    --include DIR      extra include path for the benchmark build (repeatable; <src-dir>/../vad/include is added automatically)
    --cc gcc           compiler used for the benchmark
    --bench-iters N    frames per benchmark run (default: 20000)

--src-dir must be the folder with the original float sources (needs gru.c gru.h gru_data.c agc.h).

Quantization scheme (--bits N, N = 8 or 16; all integers are N-bit)
  * GRU weights (input / recurrent) and Linear weights: symmetric intN, per-row scale by default
  * bias: kept in float
  * Input x (STFT magnitude), hidden state and Linear input:
        dynamic symmetric intN quantization per frame (scale = max|x| / QMAX); hidden state uses a fixed scale of 1/QMAX
  * Dot products accumulate in integers (INT8: int32 / INT16: int64), then are dequantized to float once with (x_scale * w_scale)
  * Gate sigmoid/tanh, the h update and the state itself stay in float

Output (in out-dir)
  gru_data.c / gru.c / gru.h / agc.h  (in agc.h only GRULayer / LinearLayer are changed; the rest is kept as is)
"""
import argparse
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile

import numpy as np

# --------------------------------------------------------------------------
# Precision settings
# --------------------------------------------------------------------------
CFG = {
    8:  dict(Q_T="int8_t",  ACC_T="int",     QMAX=127,   np_q=np.int8),
    16: dict(Q_T="int16_t", ACC_T="int64_t", QMAX=32767, np_q=np.int16),
}


def fill(tmpl, cfg, bits):
    out = tmpl.replace("@@BITS@@", str(bits))
    for k, v in cfg.items():
        if not k.startswith("np_"):
            out = out.replace("@@%s@@" % k, str(v))
    return out


# --------------------------------------------------------------------------
# 1. Parse gru_data.c
# --------------------------------------------------------------------------
ARRAY_RE = re.compile(
    r"static\s+const\s+float\s+(\w+)\s*\[\s*(\d+)\s*\]\s*=\s*\{(.*?)\}\s*;", re.S)


def parse_gru_data(text):
    arrays = {}
    for m in ARRAY_RE.finditer(text):
        name, n, body = m.group(1), int(m.group(2)), m.group(3)
        body = re.sub(r"/\*.*?\*/", "", body, flags=re.S)
        vals = np.array([float(v) for v in body.replace("\n", " ").split(",")
                         if v.strip()], dtype=np.float64)
        assert vals.size == n, f"{name}: declared {n} values, but parsed {vals.size}"
        arrays[name] = vals
    for k in ("gru_weights", "gru_recurrent_weights", "gru_bias",
              "lin_weights", "lin_bias"):
        if k not in arrays:
            sys.exit(f"float array {k} not found in gru_data.c.\n"
                     "--src-dir must point to the original float sources (not an already quantized src/).")

    m = re.search(r"const\s+GRULayer\s+gru\s*=\s*\{[^}]*?(\d+)\s*,\s*(\d+)\s*\}", text)
    if not m:
        sys.exit("GRULayer gru initializer not found in gru_data.c")
    M, N = int(m.group(1)), int(m.group(2))
    m = re.search(r"const\s+LinearLayer\s+lin\s*=\s*\{[^}]*?(\d+)\s*,\s*(\d+)\s*\}", text)
    if not m:
        sys.exit("LinearLayer lin initializer not found in gru_data.c")
    LM, LN = int(m.group(1)), int(m.group(2))

    assert arrays["gru_weights"].size == 3 * N * M
    assert arrays["gru_recurrent_weights"].size == 3 * N * N
    assert arrays["gru_bias"].size == 6 * N
    assert arrays["lin_weights"].size == LN * LM
    assert arrays["lin_bias"].size == LN

    mm = re.search(r"const\s+NnagcModel\s+nnagc_model\s*=.*", text, re.S)
    if not mm:
        sys.exit("nnagc_model not found in gru_data.c")
    return arrays, (M, N), (LM, LN), mm.group(0)


# --------------------------------------------------------------------------
# 2. Quantization
# --------------------------------------------------------------------------
def quantize_rows(w, rows, cfg, per_tensor=False):
    """w: flattened [rows*cols]; returns (flattened integer array, float32 scale[rows])"""
    qmax = cfg["QMAX"]
    w2 = w.reshape(rows, -1)
    amax = np.full(rows, np.abs(w2).max()) if per_tensor else np.abs(w2).max(axis=1)
    scale = np.where(amax > 0, amax / qmax, 1.0).astype(np.float32)
    q = np.clip(np.floor(w2 / scale[:, None] + 0.5), -qmax, qmax).astype(cfg["np_q"])
    return q.reshape(-1), scale


# --------------------------------------------------------------------------
# 3. Generate gru_data.c
# --------------------------------------------------------------------------
def fmt_int(arr, per_line=16):
    return ",\n".join("   " + ", ".join(str(int(v)) for v in arr[i:i + per_line])
                      for i in range(0, arr.size, per_line))


def fmt_float(arr, per_line=8):
    return ",\n".join("   " + ", ".join("%.9ef" % float(np.float32(v)) for v in arr[i:i + per_line])
                      for i in range(0, arr.size, per_line))


def emit_int(ctype, name, q):
    return f"static const {ctype} {name}[{q.size}] = {{\n{fmt_int(q)}\n}};\n\n"


def emit_f32(name, a):
    return f"static const float {name}[{a.size}] = {{\n{fmt_float(a)}\n}};\n\n"


def build_gru_data(arrays, MN, LMN, model_block, bits, per_tensor):
    cfg = CFG[bits]
    M, N = MN
    LM, LN = LMN
    wq, ws = quantize_rows(arrays["gru_weights"], 3 * N, cfg, per_tensor)
    rq, rs = quantize_rows(arrays["gru_recurrent_weights"], 3 * N, cfg, per_tensor)
    lq, ls = quantize_rows(arrays["lin_weights"], LN, cfg, per_tensor)

    mode = "per-tensor" if per_tensor else "per-row"
    T = cfg["Q_T"]
    out = ['#include "agc.h"\n\n',
           f"/* INT{bits} weights, symmetric, {mode} scale: w ~= q * scale[row] */\n\n"]
    out.append(emit_int(T, "gru_weights", wq))
    out.append(emit_f32("gru_weights_scale", ws))
    out.append(emit_int(T, "gru_recurrent_weights", rq))
    out.append(emit_f32("gru_recurrent_scale", rs))
    out.append(emit_f32("gru_bias", arrays["gru_bias"]))
    out.append("const GRULayer gru = {\n"
               "  gru_bias,\n  gru_weights,\n  gru_recurrent_weights,\n"
               "  gru_weights_scale,\n  gru_recurrent_scale,\n"
               f"  {M}, {N}\n}};\n\n")
    out.append(emit_f32("lin_bias", arrays["lin_bias"]))
    out.append(emit_int(T, "lin_weights", lq))
    out.append(emit_f32("lin_weights_scale", ls))
    out.append("const LinearLayer lin = {\n"
               "  lin_bias,\n  lin_weights,\n  lin_weights_scale,\n"
               f"  {LM}, {LN}\n}};\n\n")
    out.append(model_block)
    return "".join(out), dict(wq=wq, ws=ws, rq=rq, rs=rs, lq=lq, ls=ls)


# --------------------------------------------------------------------------
# 4. Rewrite agc.h / gru.h / gru.c
# --------------------------------------------------------------------------
AGC_STRUCTS = {
    "LinearLayer": """typedef struct {
  const float  *bias;               /* [nb_neurons]  (float) */
  const @@Q_T@@ *input_weights;      /* [nb_neurons x nb_inputs]  INT@@BITS@@ */
  const float  *input_scale;        /* [nb_neurons]  per-row dequant scale */
  int nb_inputs;
  int nb_neurons;
} LinearLayer;""",
    "GRULayer": """typedef struct {
  const float  *bias;               /* [6N]  (input bias 3N + recurrent bias 3N, float) */
  const @@Q_T@@ *input_weights;      /* [3N x nb_inputs]  INT@@BITS@@, gate order r,z,n */
  const @@Q_T@@ *recurrent_weights;  /* [3N x N]  INT@@BITS@@ */
  const float  *input_scale;        /* [3N]  per-row dequant scale */
  const float  *recurrent_scale;    /* [3N] */
  int nb_inputs;
  int nb_neurons;
} GRULayer;""",
}


def find_func(src, name):
    m = re.search(r"^static\s+[\w\s\*]*?\b%s\s*\(" % re.escape(name), src, re.M)
    if not m:
        sys.exit(f"function {name} not found in gru.c")
    start = m.start()
    i = src.index("{", m.end())
    depth = 0
    while i < len(src):
        c = src[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return start, i + 1
        i += 1
    sys.exit(f"unbalanced braces in function {name} in gru.c")


def convert_agc_h(src, cfg, bits):
    for name, tmpl in AGC_STRUCTS.items():
        new = fill(tmpl, cfg, bits)
        src, n = re.subn(r"typedef\s+struct\s*\{[^{}]*\}\s*%s\s*;" % name, lambda m: new, src)
        if n != 1:
            sys.exit(f"typedef struct {{...}} {name}; not found in agc.h")
    if "<stdint.h>" not in src:
        src, n = re.subn(r"(#include\s*<math\.h>\s*\n)", r"\1#include <stdint.h>\n", src, count=1)
        if n == 0:
            sys.exit("#include <math.h> not found in agc.h, cannot insert <stdint.h>")
    src = src.replace(
        " *   GRULayer   : { bias, input_weights, recurrent_weights, nb_inputs, nb_neurons }",
        f" *   (INT{bits} version) GRULayer   : {{ bias, input_weights, recurrent_weights, input_scale,\n"
        " *                            recurrent_scale, nb_inputs, nb_neurons }")
    src = src.replace(
        " *   LinearLayer: { bias, input_weights, nb_inputs, nb_neurons }",
        f" *   (INT{bits} version) LinearLayer: {{ bias, input_weights, input_scale, nb_inputs, nb_neurons }}")
    return src


def convert_gru_h(src, cfg, bits):
    add = fill("/* INT@@BITS@@ constants */\n"
               "#define STATE_QSCALE @@QMAX@@.f   /* hidden state in [-1,1] -> int@@BITS@@ */\n"
               "#define MAX_INPUTS   1024    /* GRU/Linear max nb_inputs (stack buffer) */\n", cfg, bits)
    src, n = re.subn(r"(#define\s+MAX_NEURONS[^\n]*\n)", lambda m: m.group(1) + add, src)
    if n == 0:
        sys.exit("#define MAX_NEURONS not found in gru.h")
    return src


HELPERS_AND_LINEAR = r"""/* ---------------- INT@@BITS@@ helpers ---------------- */
static OPUS_INLINE @@Q_T@@ quant_q(float v)
{
   int q = (int)floorf(v + 0.5f);
   if (q > @@QMAX@@) q = @@QMAX@@;
   if (q < -@@QMAX@@) q = -@@QMAX@@;
   return (@@Q_T@@)q;
}

/* Dynamic symmetric quantization: x ~= q * scale; returns scale */
static float quantize_dynamic(@@Q_T@@ *q, const float *x, int n)
{
   int j;
   float amax = 0, inv;
   for (j=0;j<n;j++) {
      float a = fabsf(x[j]);
      if (a > amax) amax = a;
   }
   if (!(amax > 1e-20f)) {          /* all zeros or NaN */
      for (j=0;j<n;j++) q[j] = 0;
      return 1.f;
   }
   inv = @@QMAX@@.f/amax;
   for (j=0;j<n;j++) q[j] = quant_q(x[j]*inv);
   return amax/@@QMAX@@.f;
}

static OPUS_INLINE @@ACC_T@@ dot_q(const @@Q_T@@ *w, const @@Q_T@@ *x, int n)
{
   int j;
   @@ACC_T@@ sum = 0;
   for (j=0;j<n;j++) sum += (@@ACC_T@@)w[j]*(@@ACC_T@@)x[j];
   return sum;
}

static void compute_linear(const LinearLayer *layer, float *output, const float *input)
{
   int i;
   int N, M;
   @@Q_T@@ xq[MAX_INPUTS];
   float xs;
   M = layer->nb_inputs;
   N = layer->nb_neurons;
   celt_assert(M <= MAX_INPUTS);

   xs = quantize_dynamic(xq, input, M);
   for (i=0;i<N;i++)
      output[i] = layer->bias[i]
                + xs*layer->input_scale[i]*(float)dot_q(&layer->input_weights[i*M], xq, M);
}"""

GRU_FUNC = r"""static void compute_gru(const GRULayer *gru, float *state, const float *input)
{
   int i, j;
   int N, M;
   float r[MAX_NEURONS];
   float z[MAX_NEURONS];
   float h[MAX_NEURONS];
   @@Q_T@@ xq[MAX_INPUTS];
   @@Q_T@@ sq[MAX_NEURONS];
   float xs;
   const float ss = 1.f/STATE_QSCALE;
   celt_assert(gru->nb_neurons<=MAX_NEURONS);
   M = gru->nb_inputs;
   N = gru->nb_neurons;
   celt_assert(M <= MAX_INPUTS);

   /* Quantize the input and the previous hidden state; the whole step uses the old state, matching PyTorch GRU */
   xs = quantize_dynamic(xq, input, M);
   for (j=0;j<N;j++) sq[j] = quant_q(state[j]*STATE_QSCALE);

   /* Compute reset gate (row 0..N-1). */
   for (i=0;i<N;i++) {
      float sum_in = xs*gru->input_scale[i]
                   * (float)dot_q(&gru->input_weights[i*M], xq, M);
      float sum_h  = ss*gru->recurrent_scale[i]
                   * (float)dot_q(&gru->recurrent_weights[i*N], sq, N);
      r[i] = sigmoid_approx(gru->bias[i] + gru->bias[3*N+i] + sum_in + sum_h);
   }

   /* Compute update gate (row N..2N-1). */
   for (i=0;i<N;i++) {
      int row = N+i;
      float sum_in = xs*gru->input_scale[row]
                   * (float)dot_q(&gru->input_weights[row*M], xq, M);
      float sum_h  = ss*gru->recurrent_scale[row]
                   * (float)dot_q(&gru->recurrent_weights[row*N], sq, N);
      z[i] = sigmoid_approx(gru->bias[N+i] + gru->bias[4*N+i] + sum_in + sum_h);
   }

   /* Compute new gate (row 2N..3N-1). */
   for (i=0;i<N;i++) {
      int row = 2*N+i;
      float sum_in = xs*gru->input_scale[row]
                   * (float)dot_q(&gru->input_weights[row*M], xq, M);
      float sum_h  = ss*gru->recurrent_scale[row]
                   * (float)dot_q(&gru->recurrent_weights[row*N], sq, N);
      float n_gate = tansig_approx(gru->bias[2*N+i] + sum_in
                                   + r[i]*(gru->bias[5*N+i] + sum_h));
      h[i] = (1-z[i])*n_gate + z[i]*state[i];
   }
   /* update state only after all neurons are computed */
   for (i=0;i<N;i++) state[i] = h[i];
}"""


def convert_gru_c(src, cfg, bits):
    s, e = find_func(src, "compute_linear")
    src = src[:s] + fill(HELPERS_AND_LINEAR, cfg, bits) + src[e:]
    s, e = find_func(src, "compute_gru")
    return src[:s] + fill(GRU_FUNC, cfg, bits) + src[e:]


# --------------------------------------------------------------------------
# 5. Python simulation (mirrors the integer path in C)
# --------------------------------------------------------------------------
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def run_float(arrays, MN, feats):
    M, N = MN
    Wi = arrays["gru_weights"].reshape(3 * N, M)
    Wh = arrays["gru_recurrent_weights"].reshape(3 * N, N)
    b = arrays["gru_bias"]
    Wl = arrays["lin_weights"].reshape(-1, N)
    bl = arrays["lin_bias"]
    h = np.zeros(N)
    out = []
    for x in feats:
        gi = Wi @ x
        gh = Wh @ h
        r = sigmoid(gi[:N] + b[:N] + gh[:N] + b[3 * N:4 * N])
        z = sigmoid(gi[N:2 * N] + b[N:2 * N] + gh[N:2 * N] + b[4 * N:5 * N])
        n = np.tanh(gi[2 * N:] + b[2 * N:3 * N] + r * (gh[2 * N:] + b[5 * N:]))
        h = (1 - z) * n + z * h
        out.append((Wl @ np.maximum(h, 0) + bl)[0])
    return np.array(out)  # log2 gain


def _dyn(x, qmax):
    """Same as quantize_dynamic in C: returns (q, scale)"""
    x = x.astype(np.float32)
    amax = np.float32(np.abs(x).max())
    if not amax > 1e-20:
        return np.zeros_like(x), np.float32(1)
    inv = np.float32(qmax) / amax
    return np.clip(np.floor(x * inv + np.float32(0.5)), -qmax, qmax), amax / np.float32(qmax)


def run_quant(q, arrays, MN, feats, bits):
    qmax = CFG[bits]["QMAX"]
    M, N = MN
    Wi = q["wq"].reshape(3 * N, M).astype(np.int64)
    Wh = q["rq"].reshape(3 * N, N).astype(np.int64)
    si, sh = q["ws"].astype(np.float32), q["rs"].astype(np.float32)
    b = arrays["gru_bias"].astype(np.float32)
    Wl = q["lq"].reshape(-1, N).astype(np.int64)
    sl = q["ls"].astype(np.float32)
    bl = arrays["lin_bias"].astype(np.float32)
    ss = np.float32(1) / np.float32(qmax)
    h = np.zeros(N, np.float32)
    out = []
    for x in feats:
        xq, xs = _dyn(x, qmax)
        sq = np.clip(np.floor(h * np.float32(qmax) + np.float32(0.5)), -qmax, qmax)
        gi = xs * si * (Wi @ xq.astype(np.int64)).astype(np.float32)
        gh = ss * sh * (Wh @ sq.astype(np.int64)).astype(np.float32)
        r = sigmoid(gi[:N] + b[:N] + gh[:N] + b[3 * N:4 * N])
        z = sigmoid(gi[N:2 * N] + b[N:2 * N] + gh[N:2 * N] + b[4 * N:5 * N])
        n = np.tanh(gi[2 * N:] + b[2 * N:3 * N] + r * (gh[2 * N:] + b[5 * N:]))
        h = ((1 - z) * n + z * h).astype(np.float32)
        lq, ls_ = _dyn(np.maximum(h, 0), qmax)
        out.append(bl[0] + ls_ * sl[0] * np.float32((Wl @ lq.astype(np.int64))[0]))
    return np.array(out)


def synth_features(T, n_bins, seed=0):
    """Synthetic features used without --feat (sanity check only; use --feat for real error)"""
    rng = np.random.default_rng(seed)
    level_db = np.cumsum(rng.normal(0, 2.0, T))
    level_db = 20 + 60 * (level_db - level_db.min()) / (np.ptp(level_db) + 1e-9)
    tilt = 1.0 / np.sqrt(1 + np.arange(n_bins) / 20.0)
    mag = rng.rayleigh(1.0, (T, n_bins)) * tilt[None, :]
    return mag * (10 ** (level_db / 20))[:, None] * 0.05


# --------------------------------------------------------------------------
# 6. Model size / compute cost / measured speed
# --------------------------------------------------------------------------
def model_stats(arrays, MN, LMN, q, bits):
    M, N = MN
    LM, LN = LMN
    qb = bits // 8
    n_gru_w, n_gru_r = arrays["gru_weights"].size, arrays["gru_recurrent_weights"].size
    n_lin_w = arrays["lin_weights"].size
    n_bias = arrays["gru_bias"].size + arrays["lin_bias"].size
    n_params = n_gru_w + n_gru_r + n_lin_w + n_bias
    float_bytes = 4 * n_params
    w_bytes = qb * (n_gru_w + n_gru_r + n_lin_w)
    scale_bytes = 4 * (q["ws"].size + q["rs"].size + q["ls"].size)
    bias_bytes = 4 * n_bias
    macs = n_gru_w + n_gru_r + n_lin_w          # MACs per frame
    return dict(n_params=n_params, n_gru_w=n_gru_w, n_gru_r=n_gru_r, n_lin_w=n_lin_w, n_bias=n_bias,
                float_bytes=float_bytes, w_bytes=w_bytes, scale_bytes=scale_bytes, bias_bytes=bias_bytes,
                quant_bytes=w_bytes + scale_bytes + bias_bytes, macs=macs, M=M, N=N)


BENCH_C = r"""#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "agc.h"
#include "gru.h"
extern const NnagcModel nnagc_model;

int main(int argc, char **argv)
{
   int T, nb, iters, rep, t, i;
   float *feat;
   static float est[8192], gain[8192], dist[8192];
   NnagcState st;
   double best = 1e30, chk = 0;
   FILE *fp;
   if (argc < 5) return 1;
   T = atoi(argv[2]); nb = atoi(argv[3]); iters = atoi(argv[4]);
   feat = (float*)malloc(sizeof(float)*(size_t)T*nb);
   fp = fopen(argv[1], "rb");
   if (!fp || fread(feat, sizeof(float), (size_t)T*nb, fp) != (size_t)T*nb) return 2;
   fclose(fp);
   for (i=0;i<8192;i++) dist[i] = 1.f;
   for (rep=0; rep<7; rep++) {
      clock_t c0, c1;
      double sec;
      memset(&st, 0, sizeof st);
      st.model = &nnagc_model;
      st.gru_state = (float*)calloc(MAX_NEURONS, sizeof(float));
      c0 = clock();
      for (t=0;t<iters;t++) {
         compute_agc(&st, est, gain, dist, feat + (size_t)(t % T)*nb);
         chk += gain[0];
      }
      c1 = clock();
      free(st.gru_state);
      sec = (double)(c1 - c0) / CLOCKS_PER_SEC;
      if (sec < best) best = sec;
   }
   printf("%.3f %.6g\n", best / iters * 1e9, chk);
   return 0;
}
"""


def find_cc(name):
    for c in ([name] if name else []) + ["gcc", "cc", "clang"]:
        p = shutil.which(c)
        if p:
            return p
    return None


def bench_one(cc, tag, src_for_c, include_dirs, feat_bin, T, nb, iters, workdir):
    exe = os.path.join(workdir, f"bench_{tag}")
    cmd = [cc, "-O3", "-std=c99", "-w"]
    for d in include_dirs:
        cmd += ["-I", d]
    cmd += ["-o", exe, os.path.join(workdir, "bench.c"),
            os.path.join(src_for_c, "gru.c"), os.path.join(src_for_c, "gru_data.c"), "-lm"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return None, (r.stderr.strip().splitlines() or ["(no error message)"])[-3:]
    vals = []
    for _ in range(3):
        p = subprocess.run([exe, feat_bin, str(T), str(nb), str(iters)], capture_output=True, text=True)
        if p.returncode != 0:
            return None, [f"execution failed (return code {p.returncode})"]
        vals.append(float(p.stdout.split()[0]))
    return statistics.median(vals), None


def run_bench(args, feats, nb, out_dir):
    cc = find_cc(args.cc)
    if not cc:
        return None, ["no C compiler found (gcc/cc/clang)"], None
    extra = list(args.include)
    auto = os.path.join(args.src_dir, "..", "vad", "include")
    if os.path.isdir(auto):
        extra.append(auto)
    T = min(len(feats), 256)
    with tempfile.TemporaryDirectory() as wd:
        with open(os.path.join(wd, "bench.c"), "w") as f:
            f.write(BENCH_C)
        feat_bin = os.path.join(wd, "feat.bin")
        feats[:T].astype(np.float32).tofile(feat_bin)
        fp, err1 = bench_one(cc, "fp32", args.src_dir, [args.src_dir] + extra, feat_bin, T, nb, args.bench_iters, wd)
        if err1:
            return None, ["float version failed to build or run (if a header is missing, add its path with --include):"] + err1, cc
        qi, err2 = bench_one(cc, "quant", out_dir, [out_dir, args.src_dir] + extra, feat_bin, T, nb, args.bench_iters, wd)
        if err2:
            return None, ["quantized version failed to build or run:"] + err2, cc
    return (fp, qi), None, cc


def human_bytes(n):
    return f"{n / 1024:.1f} KB" if n >= 1024 else f"{n} B"


def compiler_version(cc):
    try:
        out = subprocess.run([cc, "--version"], capture_output=True, text=True).stdout.splitlines()
        return out[0] if out else os.path.basename(cc)
    except Exception:
        return os.path.basename(cc)


def print_summary(bits, st, acc, bench, cc, fs, frame):
    bar = "=" * 74
    print(bar)
    print(f" Quantization summary: float32 -> INT{bits}")
    print(bar)
    print(" [Model size]")
    print(f"   Parameters            : {st['n_params']:,} (unchanged by quantization)")
    print(f"   float32 weights/bias  : {human_bytes(st['float_bytes'])}")
    print(f"   INT{bits} total            : {human_bytes(st['quant_bytes'])}"
          f"   (weights {human_bytes(st['w_bytes'])} + scale {human_bytes(st['scale_bytes'])} + bias {human_bytes(st['bias_bytes'])})")
    red = 100 * (1 - st["quant_bytes"] / st["float_bytes"])
    print(f"   ==> {red:.1f}% smaller, {st['float_bytes'] / st['quant_bytes']:.2f}x compression")
    print(" [Compute]")
    fps = fs / frame
    print(f"   MACs per frame        : {st['macs']:,} MAC   (GRU input {st['n_gru_w']:,} + recurrent {st['n_gru_r']:,} + Linear {st['n_lin_w']:,})")
    print(f"   MACs per second       : {st['macs'] * fps / 1e6:.2f} MMAC/s   ({fps:.0f} frames/s, one frame every {1000 * frame / fs:.0f} ms)")
    print(f"   MAC data type         : float32 -> int{bits} x int{bits}, accumulator {'int32' if bits == 8 else 'int64'}")
    print(f"   Weight read bandwidth : {bits / 32:.2f}x of float32 ({4 - bits // 8} fewer bytes per MAC)")
    print(" [Measured speed]")
    if bench is None:
        print("   (not measured: " + "; ".join(acc["bench_msg"]) + ")")
    else:
        fp, qi = bench
        budget = 1e9 * frame / fs
        sp = fp / qi
        word = f"{sp:.2f}x speedup" if sp >= 1 else f"slower: {sp:.2f}x speedup ({1 / sp:.2f}x slowdown)"
        print(f"   float32 : {fp / 1000:8.2f} us/frame    frame time budget used {100 * fp / budget:.3f}%")
        print(f"   INT{bits:<2d}   : {qi / 1000:8.2f} us/frame    frame time budget used {100 * qi / budget:.3f}%")
        print(f"   ==> {word}")
        print(f"   Test environment: {platform.machine()}, {compiler_version(cc)}, -O3 -std=c99, single thread")
        print("   Note: timings apply only to this machine and compiler. On x86 the compiler can use SIMD for integer dot products;")
        print("         the speedup on ARM / MCU targets may differ, so re-measure on the target platform.")
    print(" [Accuracy]")
    print(f"   {acc['text']}")
    print(bar)


def report_acc(ref, test):
    d_db = 20 * np.log10(2) * (test - ref)
    a = np.abs(d_db)
    log_mse = np.mean((np.log(2) * (test - ref)) ** 2)
    return (f"gain error (INT vs float): mean={a.mean():.3f} dB  p99={np.percentile(a, 99):.3f}  max={a.max():.3f} dB"
            f" | >1dB:{(a > 1).sum()} frames  >3dB:{(a > 3).sum()} frames | log-MSE={log_mse:.3e}")


# --------------------------------------------------------------------------
def read_const(path, name, default):
    try:
        m = re.search(r"#define\s+%s\s+(\d+)" % name, open(path, encoding="utf-8").read())
        return int(m.group(1)) if m else default
    except OSError:
        return default


def main():
    ap = argparse.ArgumentParser(description="Convert float GRU C code to INT8 / INT16 and report size reduction and speedup")
    ap.add_argument("--src-dir", default=".", help="folder with the original float gru.c / gru.h / gru_data.c / agc.h")
    ap.add_argument("--bits", type=int, choices=(8, 16), default=8, help="quantization bit width (default: 8)")
    ap.add_argument("--out-dir", default=None, help="output folder (default: int8_out or int16_out)")
    ap.add_argument("--per-tensor", action="store_true", help="use one scale per weight tensor instead of per row")
    ap.add_argument("--feat", default=None, help="real features .npy, shape (T, n_bins), used for accuracy estimation and benchmarking")
    ap.add_argument("--no-bench", action="store_true", help="skip the speed benchmark")
    ap.add_argument("--include", action="append", default=[], help="extra include path for the benchmark (repeatable)")
    ap.add_argument("--cc", default=None, help="C compiler for the benchmark")
    ap.add_argument("--bench-iters", type=int, default=20000, help="frames per benchmark run")
    args = ap.parse_args()

    bits, cfg = args.bits, CFG[args.bits]
    out_dir = args.out_dir or f"int{bits}_out"
    rd = lambda n: open(os.path.join(args.src_dir, n), encoding="utf-8").read()

    arrays, MN, LMN, model_block = parse_gru_data(rd("gru_data.c"))
    print(f"GRU: nb_inputs={MN[0]} hidden={MN[1]}  Linear: {LMN[0]}->{LMN[1]}   Quantization: INT{bits}")

    data_c, q = build_gru_data(arrays, MN, LMN, model_block, bits, args.per_tensor)
    outs = [("gru_data.c", data_c),
            ("gru.c", convert_gru_c(rd("gru.c"), cfg, bits)),
            ("gru.h", convert_gru_h(rd("gru.h"), cfg, bits)),
            ("agc.h", convert_agc_h(rd("agc.h"), cfg, bits))]
    os.makedirs(out_dir, exist_ok=True)
    for name, txt in outs:
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as f:
            f.write(txt)
    print(f"Output written to {out_dir}/\n")

    if args.feat:
        feats = np.load(args.feat).astype(np.float64)
        tag = "real features"
    else:
        feats = synth_features(600, MN[0])
        tag = "synthetic features (sanity check only; use --feat for real accuracy)"

    ref = run_float(arrays, MN, feats)
    acc = dict(text=report_acc(ref, run_quant(q, arrays, MN, feats, bits)) + f"\n   (evaluation data: {tag}, {len(feats)} frames)")

    bench, cc = None, None
    acc["bench_msg"] = ["--no-bench was set"]
    if not args.no_bench:
        bench, msg, cc = run_bench(args, feats, MN[0], out_dir)
        if bench is None:
            acc["bench_msg"] = msg

    fs = read_const(os.path.join(args.src_dir, "agc.h"), "SAMPLE_RATE_AGC", 24000)
    frame = read_const(os.path.join(args.src_dir, "agc.h"), "FRAME_SIZE_AGC", 480)
    print_summary(bits, model_stats(arrays, MN, LMN, q, bits), acc, bench, cc, fs, frame)


if __name__ == "__main__":
    main()
