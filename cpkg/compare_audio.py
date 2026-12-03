#!/usr/bin/env python3
"""
compare_audio.py -- measure how much two audio files differ (e.g. FP32 vs. INT8/INT16 AGC output)

Usage
  python compare_audio.py out_fp32.wav out_int8.wav
  python compare_audio.py out_fp32.wav out_int8.wav --frame 480 --plot diff.png

The first file is the reference (e.g. FP32), the second is the test file (e.g. INT8). Both should be processed from the same input.

Output
  - Waveform SNR (dB) and maximum sample difference
  - Frame-level gain difference (dB): per-frame RMS ratio = test / reference;
    reports mean / p50 / p90 / p99 / max and the number of frames above 1 dB and 3 dB
  - solver.py-style log-MSE: MSE(log(|a|+1e-5), log(|b|+1e-5)), only over samples where |x|>=1 LSB in both files
  - The 5 worst frames and their timestamps (handy for listening in Audacity)
  - --plot: save a figure (both waveforms, difference waveform, frame-level gain difference)

Rule of thumb (empirical; trust your ears first)
  mean gain difference < 0.2 dB and very few frames > 3 dB -> usually inaudible
"""
import argparse

import numpy as np


def read_audio(path):
    """Return (mono float64 signal in int16 scale, fs)"""
    try:
        import soundfile as sf
        x, fs = sf.read(path, dtype="float64", always_2d=True)
        x = x[:, 0] * 32768.0
    except ImportError:
        from scipy.io import wavfile
        fs, x = wavfile.read(path)
        x = x[:, 0] if x.ndim > 1 else x
        x = x.astype(np.float64) * (32768.0 if x.dtype.kind == "f" else 1.0)
    return x, fs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref", help="reference audio file (e.g. FP32 output)")
    ap.add_argument("test", help="test audio file (e.g. INT8 output)")
    ap.add_argument("--frame", type=int, default=480, help="frame length in samples (default: 480 = AGC hop)")
    ap.add_argument("--floor", type=float, default=2.0,
                    help="skip gain diff for frames with RMS below this value (LSB), to avoid false errors from int16 rounding")
    ap.add_argument("--plot", default=None, help="output plot path (e.g. diff.png)")
    args = ap.parse_args()

    a, fa = read_audio(args.ref)
    b, fb = read_audio(args.test)
    if fa != fb:
        print(f"Warning: sample rates differ ({fa} vs {fb})")
    if len(a) != len(b):
        print(f"Warning: lengths differ ({len(a)} vs {len(b)} samples), comparing only the first {min(len(a), len(b))}")
    n = min(len(a), len(b)) // args.frame * args.frame
    if n == 0:
        raise SystemExit("Audio file is too short")
    a, b = a[:n], b[:n]
    F = args.frame

    # waveform level
    err = a - b
    snr = 10 * np.log10((a ** 2).sum() / ((err ** 2).sum() + 1e-12) + 1e-12)
    m = (np.abs(a) >= 1) & (np.abs(b) >= 1)
    lmse = np.mean((np.log(np.abs(a[m]) + 1e-5) - np.log(np.abs(b[m]) + 1e-5)) ** 2) if m.any() else float("nan")
    print(f"Reference: {args.ref}\nTest     : {args.test}")
    print(f"Length: {n} samples ({n / fa:.2f} s), {n // F} frames ({F} samples each)")
    print("-" * 78)
    print(f"Waveform SNR      : {snr:7.2f} dB")
    print(f"Max sample diff   : {np.abs(err).max():.0f} LSB ({np.abs(err).max() / 32768 * 100:.2f}% full scale)")
    print(f"Solver log-MSE    : {lmse:.3e}")

    # frame-level gain difference
    ra = np.sqrt((a.reshape(-1, F) ** 2).mean(1))
    rb = np.sqrt((b.reshape(-1, F) ** 2).mean(1))
    valid = (ra >= args.floor) & (rb >= args.floor)
    d = np.full(len(ra), np.nan)
    d[valid] = 20 * np.log10(rb[valid] / ra[valid])
    dv = d[valid]
    if dv.size == 0:
        print("All frames are below --floor, cannot compute gain difference")
    else:
        ad = np.abs(dv)
        print(f"Frame gain diff (test/ref), valid frames {dv.size}/{len(d)} ({len(d) - dv.size} near-silent excluded):")
        print(f"  mean|.|={ad.mean():.3f} dB   p50={np.percentile(ad, 50):.3f}   p90={np.percentile(ad, 90):.3f}"
              f"   p99={np.percentile(ad, 99):.3f}   max={ad.max():.3f}")
        print(f"  mean offset (signed)={dv.mean():+.3f} dB   >1 dB: {(ad > 1).sum()} frames   >3 dB: {(ad > 3).sum()} frames")
        idx = np.argsort(-np.nan_to_num(np.abs(d), nan=-1))[:5]
        print("  Worst frames: " + ", ".join(f"#{i} ({i * F / fa:.2f}s, {d[i]:+.1f} dB)" for i in idx))
    print("-" * 78)

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        t = np.arange(n) / fa
        tf = (np.arange(len(d)) + 0.5) * F / fa
        fig, ax = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
        ax[0].plot(t, a / 32768, lw=0.5, label="ref"); ax[0].plot(t, b / 32768, lw=0.5, alpha=0.7, label="test")
        ax[0].legend(loc="upper right"); ax[0].set_ylabel("waveform")
        ax[1].plot(t, err / 32768, lw=0.5, color="r"); ax[1].set_ylabel("ref - test")
        ax[2].plot(tf, d, lw=0.8, color="k"); ax[2].axhline(0, color="gray", lw=0.5)
        ax[2].set_ylabel("frame gain diff (dB)"); ax[2].set_xlabel("time (s)")
        fig.tight_layout(); fig.savefig(args.plot, dpi=120)
        print(f"Plot saved to {args.plot}")


if __name__ == "__main__":
    main()
