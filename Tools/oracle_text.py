"""Goldens for the text update, from upstream's MLX runtime (ZONOS3-Mini @ afa8e4b) on its own `backbone-ptq-edit.gguf`, which
carries the same rows after 3 edit rows (ids shift by 3) and the same weights as `backbone-ptq.gguf` (asserted here).
  <upstream main venv>/bin/python Tools/oracle_text.py <plain gguf> <edit gguf> <upstream checkout> <out dir> <speaker embedding .npy>"""
import sys, json, pathlib
import numpy as np
from zonos3_mlx.gguf_io import GGUFFile
from zonos3_mlx.engine import Engine, plan_request
from zonos3.tts.plan import Speaker
import torch
from zonos3_mlx.models.lm import LMState
from zonos3.tts import short_text
from zonos3.tts.superbpe import text_ids
from zonos3.tts.span_follow import token_char_ranges
from zonos3.tokenizer.textnorm import TTSTextNormalizer, normalize_request_text

PLAIN, EDIT, UP, OUT, EMB = map(pathlib.Path, sys.argv[1:6]); OUT.mkdir(parents=True, exist_ok=True)
a, b = GGUFFile(PLAIN), GGUFFile(EDIT)
for n in [f"audio_embd.{i}.weight" for i in range(10)] + ["text_embd.weight"]:
    x, y = a.array(n), b.array(n); assert np.array_equal(x, y[: len(x)]), n
x, y = a.array("output.weight").reshape(10, 4098, 1024), b.array("output.weight").reshape(10, 4099, 1024)
assert np.array_equal(x, y[:, :4098]), "output"
print("shared weights equal")
engine = Engine.load(EDIT, zac=[str(PLAIN.parent / "zac-keep2.gguf")]); c = engine.config; spec = c.text_tokenizer_spec
SHIFT = spec["phonemes"]["open_id"] - 8197
IPA = "\ue000həlˈoʊ\ue001".replace("ˈ", "")
TEXTS = ["No markers here.", "\ue002Right away, please.", "Wait.\ue003 Now\ue004 go,\ue005 then stop.\ue006", f"Say {IPA} to them.",
         f"\ue002{IPA}\ue004 friends, \ue000t̃ɕː\ue001!", "一\ue003二，\ue004三。", "é\ue003ñ \ue000a\ue001\ue000b\ue001"]
BAD = ["\ue000\ue001", "\ue000ab", "ab\ue001", "\ue000G\ue001", "a\ue002b", "\ue002\ue002a", "a\ue007", "\ue000a\ue003b\ue001"]
unshift = lambda ids: [i - SHIFT if i >= 8197 else i for i in ids]
meta = {"shift": SHIFT, "texts": [], "refused": [], "short": [], "normalize": []}
for i, t in enumerate(TEXTS):
    ids = text_ids(t, spec); n = c.n_codebooks
    prompt = np.full((len(ids), n + 1), c.audio_pad_id, np.int32); prompt[:, n] = ids
    plain = prompt.copy(); plain[:, n] = unshift(ids); plain[:, :n] = 4097
    assert c.audio_pad_id in (4097, 4098)
    out = np.array(engine.lm.forward(prompt, LMState()).logits).reshape(len(ids), n, -1)
    np.save(OUT / f"ids_{i}.npy", plain); np.save(OUT / f"logits_{i}.npy", out[:, :, :4097].astype(np.float32))
    # upstream's own spread on this prompt (first row in a forward of its own): 4-bit experts leave near-tied routes
    st = LMState(); two = np.concatenate([np.array(engine.lm.forward(p, st).logits).reshape(len(p), n, -1) for p in (prompt[:1], prompt[1:])])[:, :, :4097]
    drift = float(np.linalg.norm(two - out[:, :, :4097]) / np.linalg.norm(out[:, :, :4097]))
    chars = token_char_ranges(t, spec); at = lambda k: len(t[:k].encode())
    meta["texts"].append({"text": t, "ids": unshift(ids), "split_drift": drift, "bytes": [[at(p), at(q)] for p, q in chars]})
emb = np.load(EMB).reshape(-1).astype(np.float32); np.save(OUT / "speaker_embedding.npy", emb)
for i, t in enumerate(TEXTS):
    p = plan_request(engine, {"text": t, "language": "en_us", "stream": False, "seed": 0, "speaker_mode": "embedding", "short_text": "off"}, Speaker("embedding", embedding=torch.from_numpy(emb)))
    b_, ids = p.cond, p.cond.input_ids.numpy().astype(np.int32)
    out = np.array(engine.lm.forward(ids, LMState(), speaker_rows=b_.speaker_rows(), condition_rows=b_.condition_rows()).logits[-1]).reshape(c.n_codebooks, -1)
    ids[:, -1] = unshift(ids[:, -1].tolist()); assert c.audio_pad_id == 4097
    np.save(OUT / f"request_ids_{i}.npy", ids); np.save(OUT / f"request_logits_{i}.npy", out[:, :4097].astype(np.float32))
for t in BAD:
    try: text_ids(t, spec); raise SystemExit(f"accepted {t!r}")
    except ValueError as e: meta["refused"].append({"text": t, "error": str(e)})
tn = TTSTextNormalizer(); langs = json.loads((UP / "model/src/zonos3/registries/languages.json").read_text())["server"]
SAMPLES = ["$5.32", "Meet me at 3:45 on 12/05/2026.", "It costs 1,250 and weighs 7 kg.\nCall 555-0123.", "wait\ue004 25%", "\ue00225 \ue000ab\ue001 7"]
words = {l["code"]: short_text.registry().fillers[l["code"]].strip() for l in langs}
for l in langs:
    code = l["code"]
    for t in SAMPLES + [words[code] + " 42"]: meta["normalize"].append({"language": code, "text": t, "out": normalize_request_text(t, code, tn)})
    first = words[code].split()[0][:6]
    for t in [first, "OK.", "42", words[code], "one two three"]:
        r = short_text.prompt(t, code, spec)
        meta["short"].append({"language": code, "text": t, "prompt": r and r[0], "filler": r and r[1]})
json.dump(meta, open(OUT / "meta.json", "w"), ensure_ascii=False, indent=1)
print(len(meta["texts"]), len(meta["refused"]), len(meta["normalize"]), len(meta["short"]), sum(s["prompt"] is not None for s in meta["short"]))
