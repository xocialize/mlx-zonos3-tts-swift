"""AB-A-0288: goldens for zonos3-gates --laci-probe. Per take: the oracle's prompt rows, speaker / condition rows, its
generated rows and the summed (7,14)+(7,4) readout per generated row (from laci_capture.py), plus upstream's
token character ranges. usage: ref/ZONOS3-Mini/.venv/bin/python harness/laci_probe_goldens.py <gguf dir> <capture dir> <out> names..."""
import sys, json, pathlib, numpy as np, torch
W, CAP, OUT = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
from zonos3_mlx.engine import Engine, plan_request
from zonos3_mlx.audio_io import decode_pcm
from zonos3_mlx.models.speaker_encoder import SpeakerEncoder
from zonos3.tts.plan import Speaker
engine = Engine.load(W / "backbone-ptq.gguf", zac=[str(W / "zac-keep2.gguf")])
emb = SpeakerEncoder.load(W / "spk-encoder.gguf").embed(decode_pcm(pathlib.Path("/Volumes/Satechi/Development/mlxengine-audio/WIP/dia-eval/cues/ref_s1.wav").read_bytes()))
man = {t["name"]: t for t in json.loads((CAP / "manifest.json").read_text())}
layers = next(iter(man.values()))["layers"]
for name in sys.argv[4:]:
    t = man[name]; d = OUT / name; d.mkdir(parents=True, exist_ok=True)
    plan = plan_request(engine, {"text": t["text"], "language": "en_us", "stream": False, "seed": t["seed"], "speaker_mode": "embedding"},
                        Speaker("embedding", embedding=torch.from_numpy(np.asarray(emb, dtype=np.float32))))
    b = plan.cond
    z = np.load(CAP / f"{name}.npz")
    dist = z["dist"].astype(np.float32)
    acc = dist[:, layers.index(7), 14] + dist[:, layers.index(7), 4]
    np.save(d / "prompt_ids.npy", b.input_ids.numpy().astype(np.int32))
    np.save(d / "speaker_embedding.npy", b.speaker_embedding.numpy().astype(np.float32))
    np.save(d / "rows.npy", z["rows"].astype(np.int32))
    np.save(d / "readout.npy", acc.astype(np.float32))
    meta = dict(text=t["text"], speaker_row=int(b.speaker_row), condition_token_start=int(b.condition_token_start),
                condition_values=[int(v) for v in b.condition_values], prefill=int(z["prefill"]), text_start=int(z["text_start"]),
                text_len=int(z["text_len"]), ranges=[[int(a), int(c)] for a, c in z["ranges"]])
    (d / "meta.json").write_text(json.dumps(meta))
    print(name, acc.shape, meta["text_start"], meta["text_len"])
