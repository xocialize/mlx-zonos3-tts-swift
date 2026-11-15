"""AB-A-0288 yardstick: Qwen3-ForcedAligner (mlx-audio Python, the oracle for the Swift port) word timings for every take
of a laci_capture run. usage (drama3-eval venv, mlx-audio checkout):
  ../drama3-eval/.venv/bin/python harness/align_words.py <capture dir> [--repo mlx-community/Qwen3-ForcedAligner-0.6B-bf16]
Writes <capture dir>/align_<tag>.json: {take: [{"text", "start", "end"}...]} plus per-take wall time."""
import argparse, json, pathlib, time
import numpy as np, soundfile as sf
from scipy.signal import resample_poly

ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--repo", default="mlx-community/Qwen3-ForcedAligner-0.6B-bf16")
a = ap.parse_args()
D = pathlib.Path(a.dir)
from mlx_audio.stt import load
model = load(a.repo)
man = json.loads((D / "manifest.json").read_text())
out, walls = {}, {}
for i, t in enumerate(man):
    pcm, sr = sf.read(D / f"{t['name']}.wav", dtype="float32")
    x = resample_poly(pcm, 160, 441).astype(np.float32)  # 44.1 kHz -> 16 kHz
    t0 = time.perf_counter()
    r = model.generate(x, text=t["text"], language="English")
    walls[t["name"]] = time.perf_counter() - t0
    out[t["name"]] = [{"text": it.text, "start": it.start_time, "end": it.end_time} for it in r.items]
tag = a.repo.rsplit("-", 1)[-1]
(D / f"align_{tag}.json").write_text(json.dumps({"repo": a.repo, "words": out, "wall_s": walls}, indent=1))
w = list(walls.values())
print(f"{len(w)} takes, wall median {np.median(w)*1000:.0f} ms (first {w[0]*1000:.0f} ms)")
