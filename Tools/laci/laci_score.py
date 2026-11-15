"""AB-A-0288: score LACI reading-position word onsets against a forced aligner.
usage: python harness/laci_score.py <capture dir> <align json> [--f16 DIR] [--heads L:H,L:H,...]

Reading position per generated row i: the centroid m_i of the summed head distributions over the text span (0 = BOS),
made monotone (running max). A word's position p_w is the fractional token position of its first character (tokens can
span words: SuperBPE). Onset of w = the (interpolated) row where the running max crosses p_w - delta, plus `offset`
rows; time = row / 15. delta and offset are fitted on the calibration seed (0) and applied unchanged to seeds 1-2."""
import argparse, itertools, json, pathlib, re
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("dir"); ap.add_argument("align"); ap.add_argument("--f16"); ap.add_argument("--heads", default="7:11,7:14,7:4,3:6")
ap.add_argument("--search", action="store_true", help="score every single head and greedy head sets")
a = ap.parse_args()
D = pathlib.Path(a.dir)
man = json.loads((D / "manifest.json").read_text())
layers = man[0]["layers"]
ALIGN = json.loads(pathlib.Path(a.align).read_text())["words"]
FPS = 15.0

def words_of(text):
    """(word text, first char, last char + 1) for every whitespace word that has a letter or digit."""
    out = []
    for m in re.finditer(r"\S+", text):
        w = m.group(0)
        core = [i for i, ch in enumerate(w) if ch.isalnum() or ch == "'"]
        if not core: continue
        out.append((w, m.start() + core[0], m.start() + core[-1] + 1))
    return out

def char_pos(ranges, x):
    """Fractional text-span position of character x (ranges: per span index (c0, c1); BOS/EOS empty)."""
    for t, (c0, c1) in enumerate(ranges):
        if c1 > c0 and c0 <= x < c1:
            return t + (x - c0) / (c1 - c0)
    raise ValueError(x)

def load(dirp, name):
    z = np.load(pathlib.Path(dirp) / f"{name}.npz")
    return z["dist"].astype(np.float32), z["ranges"], int(z["eos_frame"])

def trace(dist, heads):
    acc = sum(dist[:, layers.index(l), h] for l, h in heads)
    T = acc.shape[-1]
    m = (acc * np.arange(T)).sum(-1) / np.maximum(acc.sum(-1), 1e-30)
    return m

def onsets(m, positions, delta, offset):
    mono = np.maximum.accumulate(m)
    out = []
    for p in positions:
        thr = p - delta
        i = int(np.argmax(mono >= thr)) if (mono >= thr).any() else len(mono) - 1
        if i > 0 and mono[i] > mono[i - 1]:
            i = i - 1 + (thr - mono[i - 1]) / (mono[i] - mono[i - 1])
        out.append((i + offset) / FPS)
    return np.array(out)

cache = {}
def take_data(name, dirp=None):
    key = (name, dirp)
    if key not in cache:
        t = next(t for t in man if t["name"] == name)
        dist, ranges, eos = load(dirp or D, name)
        ws = words_of(t["text"])
        pos = [char_pos(ranges, c0) for _, c0, _ in ws]
        ref = ALIGN[name]
        assert len(ref) == len(ws), (name, [w for w, *_ in ws], [r["text"] for r in ref])
        cache[key] = (dist, np.array(pos), np.array([r["start"] for r in ref]), eos)
    return cache[key]

def errors(names, heads, delta, offset, dirp=None):
    e = []
    for n in names:
        dist, pos, ref, _ = take_data(n, dirp)
        e.append(onsets(trace(dist, heads), pos, delta, offset) - ref)
    return np.concatenate(e)

def fit(names, heads, dirp=None):
    best = None
    for delta in np.arange(-4.0, 2.01, 0.1):
        # offset: the median residual at offset 0 (frames), then refine
        r = errors(names, heads, delta, 0.0, dirp) * FPS
        off = -np.median(r)
        mae = np.median(np.abs(r + off)) / FPS
        if best is None or mae < best[0]: best = (mae, round(float(delta), 2), float(off))
    return best[1], best[2]

def summary(e):
    ae = np.abs(e) * 1000
    return dict(n=int(len(e)), median_abs_ms=round(float(np.median(ae)), 1), p90_abs_ms=round(float(np.percentile(ae, 90)), 1),
                mean_signed_ms=round(float(np.mean(e) * 1000), 1), worst_ms=round(float(ae.max()), 1))

cal = [t["name"] for t in man if t["seed"] == 0]
test = [t["name"] for t in man if t["seed"] != 0]
parse = lambda s: tuple((int(x.split(":")[0]), int(x.split(":")[1])) for x in s.split(","))
heads = parse(a.heads)
delta, off = fit(cal, heads)
res = {"heads": heads, "delta_tokens": delta, "offset_rows": round(off, 3),
       "calibration": summary(errors(cal, heads, delta, off)), "held_out": summary(errors(test, heads, delta, off))}
# baseline: uniform pacing (onset proportional to character position over the take's speech span) — what a no-probe guess gets
def uniform(names):
    e = []
    for n in names:
        t = next(t for t in man if t["name"] == n)
        dist, pos, ref, eos = take_data(n)
        ws = words_of(t["text"]); L = len(t["text"])
        end = (eos if eos > 0 else len(dist)) / FPS
        e.append(np.array([c0 / L * end for _, c0, _ in ws]) - ref)
    return np.concatenate(e)
res["baseline_uniform_chars"] = summary(uniform(test))
if a.f16:
    res["f16_same_rows"] = summary(errors(test, heads, delta, off, a.f16))
    dm = []
    for n in test:
        mp, mf = trace(take_data(n)[0], heads), trace(take_data(n, a.f16)[0], heads)
        dm.append(np.abs(mp - mf))
    dm = np.concatenate(dm)
    res["ptq_vs_f16_centroid_abs_tokens"] = dict(median=round(float(np.median(dm)), 3), p99=round(float(np.percentile(dm, 99)), 3), max=round(float(dm.max()), 3))
print(json.dumps(res, indent=1))
if a.search:
    allh = [(l, h) for l in layers for h in range(16)]
    single = []
    for hd in allh:
        d, o = fit(cal, (hd,))
        single.append((summary(errors(cal, (hd,), d, o))["median_abs_ms"], hd, d, o))
    single.sort()
    print("best single heads (calibration median abs ms):", [(s[1], s[0]) for s in single[:10]])
    # greedy forward selection on calibration, report held-out
    chosen, cur = [], None
    for _ in range(5):
        cands = []
        for hd in [s[1] for s in single[:12]]:
            if hd in chosen: continue
            hs = tuple(chosen + [hd]); d, o = fit(cal, hs)
            cands.append((summary(errors(cal, hs, d, o))["median_abs_ms"], hd, d, o))
        cands.sort(); score, hd, d, o = cands[0]
        chosen.append(hd)
        print("greedy", chosen, "cal", score, "held-out", summary(errors(test, tuple(chosen), d, o)), "delta", d, "off", round(o, 2))
