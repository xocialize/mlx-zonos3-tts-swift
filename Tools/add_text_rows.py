"""Add Zyphra's pause / start / pronunciation rows and the short-text tables to a converted checkpoint.
  <upstream venv>/bin/python Tools/add_text_rows.py <checkpoint dir> <pause_tokens_s5000.pt> <upstream ZONOS3-Mini checkout> <out dir>
Every existing file is copied unchanged (APFS clone); two things are added:
  lm/text_rows.safetensors  `rows` [143, 1024], float16 as in upstream's own GGUF, appended to `text_embd.weight` at load
  config.json `text`        the ids and symbols of the rows, languages, alignment heads and the short-text registry"""
import sys, json, pathlib, hashlib, subprocess
import torch, mlx.core as mx, numpy as np
from zonos3.models.text_extra import TextExtraRows

SRC, ROWS, UP, OUT = map(pathlib.Path, sys.argv[1:5])
assert not OUT.exists(), f"{OUT} exists"
subprocess.run(["cp", "-RcL", str(SRC), str(OUT)], check=True)
extra = TextExtraRows.load(ROWS)
config = json.loads((OUT / "config.json").read_text())
lm = config["files"]["lm/model.safetensors"]["meta"]
spec = extra.spec(json.loads(lm["zonos3.text_tokenizer_spec"]), text_vocab=lm["zonos3.text_vocab"], existing=0)
mx.save_safetensors(str(OUT / "lm/text_rows.safetensors"), {"rows": mx.array(extra.rows.numpy().astype(np.float16))}, metadata={"format": "mlx"})
reg = UP / "model/src/zonos3/registries"
langs, short = json.loads((reg / "languages.json").read_text()), json.loads((reg / "short_text.json").read_text())
heads = {}
for l in langs["server"]:
    p = UP / "assets/laci_heads" / ("zonos3_mini_heads.json" if l["speech"] == "en" else f"zonos3_mini_heads_{l['speech']}.json")
    if p.is_file(): heads[l["code"]] = [[h["layer"], h["head"]] for h in json.loads(p.read_text())["heads"]]
config["files"]["lm/text_rows.safetensors"] = {"source": "lm/zonos3_mini/text_rows/" + ROWS.name, "source_sha256": hashlib.sha256(ROWS.read_bytes()).hexdigest(), "meta": {}, "quantized": {}, "tensors": 1}
config["text"] = {
    "phonemes": {"open_id": spec["phonemes"]["open_id"], "close_id": spec["phonemes"]["close_id"], "symbols": spec["phonemes"]["symbols"]},
    "start_id": spec["start"]["id"], "pause_ids": spec["pauses"]["ids"], "pause_seconds": spec["pauses"]["seconds"],
    "languages": [{"code": l["code"], "label": l["label"], "speech": l["speech"], "normalizer": l["nemo"]} for l in langs["server"]],
    "alignment_heads": heads,
    "short_text": {"pause": ord(short["pause_marker"]) - 0xE003, "max_words": short["max_words"], "max_ratio": short["max_ratio"], **short["cut"],
                   "fillers": short["fillers"], "silence_threshold": int(short["silence"]["threshold"]), "silence_weights": short["silence"]["weights"]},
}
(OUT / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=1))
print(f"{extra.count} rows, {len(langs['server'])} languages, heads for {len(heads)}")
