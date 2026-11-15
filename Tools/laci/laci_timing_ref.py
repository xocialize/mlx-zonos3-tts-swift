"""AB-A-0288: the reference for mlx-zonos3-tts-swift's word timings (WordTimingTracker), and the fixture exporter.

Rules (fitted on seed 0 of the 10 E19 lines, checked on seeds 1-2 against Qwen3-ForcedAligner; see laci_score.py):
- readout per generated row i: the summed softmax over the text span of heads (7,14) + (7,4); centroid m_i.
- trace: s_i = clamp(median(m_{i-2..i}), s_{i-1}, s_{i-1} + 1)  (monotone, at most +1 token per row).
- word position p_w: fractional text-span position of the word's first byte (0 = BOS); threshold p_w + LEAD.
- onset row x_w: first row with s >= threshold, linearly interpolated; time (x_w + OFFSET) / 15.
- silence snap: a frame (2940 samples at 44.1 kHz) with RMS below -50 dBFS is silent; an onset inside a silent frame
  moves to the next voiced frame.
- end of w: the next word's onset, or earlier the first frame after w's onset frame that starts two silent frames; the
  last word ends at the end of the last voiced frame. Words the trace never reaches share the time between the last
  onset and the end of speech by byte position.

usage: python harness/laci_timing_ref.py <capture dir> <out fixture dir> [names...]"""
import json, pathlib, re, sys
import numpy as np

HEADS = ((7, 14), (7, 4))
LEAD, OFFSET, FPS, HOP, SILENCE_DB, SMOOTH, CAP = 0.6, 2.5, 15.0, 2940, -50.0, 3, 1.0


def words_of(text):
    out = []
    for m in re.finditer(r"\S+", text):
        w = m.group(0)
        core = [i for i, ch in enumerate(w) if ch.isalnum() or ch == "'"]
        if core:
            out.append((w, m.start() + core[0], m.start() + core[-1] + 1))
    return out


def byte_pos(ranges, b):
    for t, (b0, b1) in enumerate(ranges):
        if b1 > b0 and b0 <= b < b1:
            return t + (b - b0) / (b1 - b0)
    raise ValueError(b)


def frame_db(pcm):
    F = len(pcm) // HOP
    r = np.sqrt(np.mean(pcm[: F * HOP].reshape(F, HOP).astype(np.float64) ** 2, axis=1) + 1e-12)
    return 20 * np.log10(r)


def timings(text, byte_ranges, acc, db):
    """acc [rows, T] summed head distributions; db per output frame. Returns [(word, start, duration)]."""
    acc = np.asarray(acc, dtype=np.float64)
    T = acc.shape[1]
    m = (acc * np.arange(T)).sum(-1) / np.maximum(acc.sum(-1), 1e-30)
    s, cur = [], None
    for i in range(len(m)):
        v = float(np.median(m[max(0, i - SMOOTH + 1): i + 1]))
        cur = v if cur is None else min(max(cur, v), cur + CAP)
        s.append(cur)
    s = np.array(s)
    voiced = db > SILENCE_DB
    end_speech = (np.nonzero(voiced)[0].max() + 1) / FPS if voiced.any() else len(db) / FPS
    enc = text.encode("utf-8")
    ws = words_of(text)
    starts = []
    for w, c0, c1 in ws:
        b0 = len(text[:c0].encode("utf-8"))
        thr = byte_pos(byte_ranges, b0) + LEAD
        hit = np.nonzero(s >= thr)[0]
        if len(hit) == 0:
            starts.append(None)
            continue
        i = int(hit[0])
        x = float(i)
        if i > 0 and s[i] > s[i - 1]:
            x = i - 1 + (thr - s[i - 1]) / (s[i] - s[i - 1])
        t = (x + OFFSET) / FPS
        f = int(t * FPS)
        if 0 <= f < len(voiced) and not voiced[f]:
            j = f
            while j < len(voiced) and not voiced[j]:
                j += 1
            t = j / FPS
        starts.append(t)
    # never-reached words: spread by byte position between the last onset and the end of speech
    known = [k for k, t in enumerate(starts) if t is not None]
    if len(known) < len(starts):
        k0 = known[-1] if known else -1
        t0 = starts[k0] if known else 0.0
        bpos = [len(text[:c0].encode("utf-8")) for _, c0, _ in ws]
        bend = len(enc)
        base = bpos[k0] if known else 0
        for k in range(k0 + 1, len(ws)):
            starts[k] = t0 + (end_speech - t0) * (bpos[k] - base) / max(1, bend - base)
    for k in range(1, len(starts)):
        starts[k] = max(starts[k], starts[k - 1])
    # ties (several words snapped to one voiced onset, or crossed on one row): spread the run over the time up to the
    # next distinct onset by byte position, the first word keeping the shared onset
    bpos = [len(text[:c0].encode("utf-8")) for _, c0, _ in ws] + [len(enc)]
    k = 0
    while k < len(starts):
        k1 = k + 1
        while k1 < len(starts) and starts[k1] - starts[k] < 1e-9:
            k1 += 1
        if k1 - k > 1:
            t2 = starts[k1] if k1 < len(starts) else end_speech
            if t2 > starts[k]:
                t0 = starts[k]
                for j in range(k + 1, k1):
                    starts[j] = t0 + (t2 - t0) * (bpos[j] - bpos[k]) / max(1, bpos[k1] - bpos[k])
        k = k1
    out = []
    for k, (w, c0, c1) in enumerate(ws):
        st = starts[k]
        nxt = starts[k + 1] if k + 1 < len(ws) else end_speech
        e = nxt
        f = int(st * FPS)
        for j in range(f + 1, min(int(nxt * FPS) + 1, len(voiced))):
            if not voiced[j] and (j + 1 >= len(voiced) or not voiced[j + 1]):
                e = j / FPS
                break
        out.append((text[c0:c1], st, max(e, st) - st))
    return out


if __name__ == "__main__":
    import soundfile as sf
    D, OUT = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    OUT.mkdir(parents=True, exist_ok=True)
    man = json.loads((D / "manifest.json").read_text())
    layers = man[0]["layers"]
    names = sys.argv[3:] or [t["name"] for t in man]
    for t in man:
        if t["name"] not in names:
            continue
        z = np.load(D / f"{t['name']}.npz")
        dist = z["dist"].astype(np.float32)
        acc = sum(dist[:, layers.index(l), h] for l, h in HEADS)
        pcm, _ = sf.read(D / f"{t['name']}.wav", dtype="float32")
        db = frame_db(pcm)
        # byte ranges per text-span position from upstream's character ranges (ASCII lines: chars == bytes)
        assert t["text"].isascii()
        ranges = [tuple(int(v) for v in r) for r in z["ranges"]]
        res = timings(t["text"], ranges, acc, db)
        fx = dict(name=t["name"], text=t["text"], ranges=ranges, acc=acc.tolist(), frame_db=db.tolist(),
                  words=[dict(text=w, start=s, duration=d) for w, s, d in res])
        (OUT / f"{t['name']}.json").write_text(json.dumps(fx))
        print(t["name"], [(w, round(s, 3), round(d, 3)) for w, s, d in res][:6])
