"""AB-A-0288 LACI head check: generate takes with Zyphra's MLX oracle (zonos3_mlx @ 4c66cea) and capture, by a
teacher-forced pass over prompt + generated rows, every global-attention head's softmax over the text rows per stream row.

usage (upstream venv):
  ref/ZONOS3-Mini/.venv/bin/python harness/laci_capture.py <gguf dir> <backbone file> <out dir> [--seeds 0,1,2] [--rows-from DIR]

--rows-from: reuse the generated rows of an earlier run (same texts / seeds) instead of generating — used to read the
f16 backbone's heads on exactly the takes the PTQ backbone produced.
Per take: <id>_s<seed>.npz with rows, prompt_rows, text_start, text_len, prefill, eos_frame, dist [rows, L, H, T] f16,
the per-token character ranges and the wav (44.1 kHz)."""
import argparse, csv, json, pathlib, sys
import numpy as np, torch, soundfile as sf, mlx.core as mx

ap = argparse.ArgumentParser()
ap.add_argument("gguf"); ap.add_argument("backbone"); ap.add_argument("out")
ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--rows-from"); ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
W, OUT = pathlib.Path(a.gguf), pathlib.Path(a.out); OUT.mkdir(parents=True, exist_ok=True)

from zonos3_mlx.engine import Engine, plan_request
from zonos3_mlx.scheduler import Scheduler
from zonos3_mlx.models import lm as lm_mod
from zonos3_mlx.models.lm import LMState
from zonos3_mlx.audio_io import decode_pcm
from zonos3.reference.lm import ProbeSpec
from zonos3.tts.plan import Speaker
from zonos3.tts.probe import locate_text_span
from zonos3.tts.span_follow import token_char_ranges

DIA = pathlib.Path("/Volumes/Satechi/Development/mlxengine-audio/WIP/dia-eval/cues")
cues = list(csv.DictReader(open(DIA / "speech.tsv"), delimiter="\t"))
if a.limit: cues = cues[: a.limit]
seeds = [int(s) for s in a.seeds.split(",")]

engine = Engine.load(W / a.backbone, zac=[str(W / "zac-keep2.gguf")])
c = engine.config
layers = c.attention_layers
from zonos3_mlx.models.speaker_encoder import SpeakerEncoder
emb = SpeakerEncoder.load(W / "spk-encoder.gguf").embed(decode_pcm((DIA / "ref_s1.wav").read_bytes()))
speaker = lambda: Speaker("embedding", embedding=torch.from_numpy(np.asarray(emb, dtype=np.float32)))

captured = {}
def grab(self, probe, probe_queries, state):
    """Replacement for Zonos3MLX._readout: every probed head's text distribution per row, [rows, L, H, T]."""
    lo, hi = probe.text_start, probe.text_start + probe.text_len
    rep = c.n_heads // c.n_kv_heads
    per_layer = []
    for layer in layers:
        q = probe_queries[layer]  # [H, rows, D]
        k = state.kv[layer][0][:, lo:hi]  # [KV, T, D]
        k = mx.repeat(k, rep, axis=0)  # [H, T, D]
        logits = (q.astype(mx.float32) @ k.astype(mx.float32).transpose(0, 2, 1)) * c.head_dim ** -0.5  # [H, rows, T]
        per_layer.append(mx.softmax(logits, axis=-1).transpose(1, 0, 2))  # [rows, H, T]
    d = mx.stack(per_layer, axis=1)
    mx.eval(d)
    captured["dist"] = np.array(d)
    return None
engine.lm._readout = grab.__get__(engine.lm)

sched = None
if not a.rows_from:
    sched = Scheduler(engine, batch=1); sched.start(warmup=False)
all_heads = tuple((l, h) for l in layers for h in range(c.n_heads))
manifest = []
try:
    for cue in cues:
        for seed in seeds:
            name = f"{cue['id']}_s{seed}"
            request = {"text": cue["text"], "language": "en_us", "stream": False, "seed": seed, "speaker_mode": "embedding"}
            plan = plan_request(engine, request, speaker())
            b = plan.cond
            prompt = b.input_ids.numpy().astype(np.int32)
            P = 0 if plan.prefill_rows is None else int(len(plan.prefill_rows))
            if a.rows_from:
                prev = np.load(pathlib.Path(a.rows_from) / f"{name}.npz")
                rows, eos = prev["rows"], int(prev["eos_frame"])
                pcm = None
            else:
                res = sched.synthesize(request, speaker())
                rows = np.stack([np.asarray(r) for r in res.rows]).astype(np.int32)
                eos = -1 if res.eos_frame is None else int(res.eos_frame)
                pcm = np.asarray(res.pcm, dtype=np.float32)
            # prompt rows already end with the P prefill rows; generated rows follow
            text_start, text_len = locate_text_span(torch.from_numpy(prompt.astype(np.int64)), c.n_codebooks)
            seq = np.concatenate([prompt, rows[:-1]], axis=0)
            state = LMState()
            probe = ProbeSpec(all_heads, int(text_start), int(text_len))
            engine.lm.forward(seq, state, speaker_rows=b.speaker_rows(), condition_rows=b.condition_rows(), probe=probe)
            # keep the readouts of the input rows from the last prompt row on: entry i = the forward that predicts generated row i
            dist = captured.pop("dist")[len(prompt) - 1:]
            ranges = token_char_ranges(plan.text, c.text_tokenizer_spec)
            np.savez_compressed(OUT / f"{name}.npz", rows=rows, prompt_rows=len(prompt), text_start=text_start, text_len=text_len,
                                prefill=P, eos_frame=eos, dist=dist.astype(np.float16), ranges=np.asarray(ranges, dtype=np.int32))
            if pcm is not None: sf.write(OUT / f"{name}.wav", pcm, 44100)
            manifest.append(dict(name=name, id=cue["id"], seed=seed, text=cue["text"], normalized=plan.text,
                                 rows=int(len(rows)), eos_frame=eos, prefill=P, text_len=int(text_len), layers=list(layers)))
            print(name, len(rows), eos, text_len, "norm==text" if plan.text == cue["text"] else f"NORM: {plan.text!r}", flush=True)
finally:
    if sched: sched.stop()
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
