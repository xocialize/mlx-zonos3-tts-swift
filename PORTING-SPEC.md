# mlx-zonos3-tts-swift — porting spec

Swift-MLX port of Zyphra's ZONOS3-Mini (E30, AB-D-0225). Oracle: Zyphra's own Python-MLX implementation
(`servers/mlx`, upstream `4c66ceac`) on the release GGUFs; goldens from `Tools/oracle_dump.py`.

## Scope of this cut

In: the 192-d embedding voice (or no voice), the three condition rows, default sampler, `keep2_plain` and `full_mr`
decoders, incremental decode with early first chunk, the speaker encoder. The engine package offers `keep2_plain` only
(the measured configuration), the 27 shipped voices by name, cloning from a clip, and frame streaming.

In since 0.2.0: LACI's alignment readout (`zonos3/tts/probe.py` `readout`, unwindowed) as a word-timing stream
(`WordTiming.swift`, AB-A-0288). Heads (7, 14) + (7, 4): two of upstream's four `mect_60k` heads, re-picked on the
released `rate30_20k_r2grpo` LM this port converts.

In since 0.3.0 (2026-12-23, AB-T-0780, upstream `afa8e4b`): the 143 extra text rows `zonos-text-extra/1`
(138 pronunciation, 1 start, 4 pause; `TextMarkers.swift`), short texts (`ShortText.swift`: a filler sentence after a one-
or two-word text, cut on the language's alignment heads), and text normalization with `zyphra-textnorm` 0.3.2 (the version
upstream Mini pins; `Zonos3TextNorm`, a static library built by `Tools/build_textnorm.sh`). Differences from upstream: a
short text runs without the LACI detector (only run-ons are retaken); normalization and short texts need a language, and
without one the text is spoken as written.

The sampler needed no change: upstream's `1b56a3d8` corrects its ggml server to match the reference; its MLX sampler, the
one ported here, is identical at `4c66ceac` and `afa8e4b`.

Out (not ported): raw-reference prefix + its 4 GB encoder and SSL teacher, speaker CFG, LACI rollback / retry (the
detector, ACI masks, stop boost) and duration targets,
activation steering, accent adapters, speech editing (and its LoRA).

Seeds: upstream draws sampling noise from a `torch.Generator`; this port draws from MLXRandom. A seed is reproducible
here; it does not reproduce upstream's takes.

## Phases

| phase | gate (`zonos3-gates`) | status |
|---|---|---|
| S0 key contract | `--s0`: backbone 190 / 190 keys; `--s1-codec`: decoder 238 / 238 | PASSED 2026-11-11 |
| S1 backbone | `--s1-lm`: 183 prefill captures, worst rel 6.2e-4 (`ffn_out_10`); last-row logits rel 2.1e-4, argmax 10 / 10; 11 teacher-forced decode steps, argmax 110 / 110 | PASSED 2026-11-11 |
| S1 tokenizer | `--s1-tok`: 15 texts (11 scripts / edge cases) id-for-id | PASSED 2026-11-11 |
| S1 speaker encoder | `--s1-spk`: fbank max_abs 0; four stage features rel ≤ 6.1e-4; embedding cosine 1.000000 | PASSED 2026-11-11 |
| S1 codec decoder | `--s1-codec`: stream vs oracle stream SNR 61.4 dB; one chunk vs oracle whole decode 65.4 dB; chunking invariance max_abs 1.9e-3 | PASSED 2026-11-11 |
| S2 prompt | `--s2-prompt`: 32 rows identical, speaker / condition rows identical | PASSED 2026-11-11 |
| S2 generation | `--s2-gen`: oracle noise, teacher-forced: 1 flipped code of 980 (row 42); free-running identical up to that row | PASSED 2026-11-11 |
| S2b end to end | 30 takes scored with the fleet scorers — see MEASUREMENTS.md | PASSED 2026-11-11 |
| T1 probe readout | `--laci-probe`: Swift readout of heads (7,14)+(7,4) vs upstream zonos3_mlx on 4 oracle takes teacher-forced (352 rows): worst centroid diff 0.013 tokens, max abs 2.0e-2 of 2.0; word positions vs upstream's character ranges identical | PASSED 2026-11-15 |
| T2 timing rules | `swift test --filter WordTimingTests`: the tracker vs `Tools/laci/laci_timing_ref.py` on 3 takes, whole request and streamed at three decode lags, 1e-9 | PASSED 2026-11-15 |
| X1 markers | `--text`: 7 texts vs upstream's MLX runtime on `backbone-ptq-edit.gguf` (same shared weights and rows, asserted by `Tools/oracle_text.py`): ids and byte ranges equal; logits rel 3.6e-4 – 2.3e-2, each within upstream's own drift when the same prompt is split over two forwards (2.6e-3 – 5.3e-2). As whole requests (speaker, condition and prefill rows): rows equal, last-row logits rel ≤ 8.1e-4, argmax 10 / 10 on all 7. 8 malformed texts refused | PASSED 2026-12-23 |
| X2 normalizer | `--normalize`: 264 texts over the 44 language codes equal to the Python wheel 0.3.2 | PASSED 2026-12-23 |
| X3 short texts | `--text`: 220 prompts (130 short) equal, filler token included; `--short-replay`: upstream's `laci-replay` cut and run-on fixtures end on the same frame | PASSED 2026-12-23 |
| S7 engine wrap | `MLXZonos3TTS` on `Capability.tts`: `swift test` 35 / 35 (manifest, MAT, CAN, request plane, text update); `zonos3-gates validate` 43 / 43 through MLXServeEngine | PASSED 2026-11-11, again with the text update 2026-12-23 |

Gates run as CLI modes on the GPU stream (quantized matmuls are Metal-only).

## Checkpoint layout (`Tools/convert_gguf.py`)

`lm/model.safetensors` (backbone: Q4_0 experts, Q8_0 mixers and logits head as MLX affine, group 32, exact repack),
`codec/` (`keep2_plain`), `codec-full/` (`full_mr`), `speaker_encoder/`, `config.json` (every GGUF metadata key +
quantized tensors' bit widths), `tokenizer.json`. `Tools/add_text_rows.py` adds `lm/text_rows.safetensors` and
`config.json` `text`; every other file stays byte-identical. A checkpoint without them still loads and refuses markers.

## Engine package (`MLXZonos3TTS`)

`Zonos3Package` on `tts`, streaming by audio chunk; one tier (`.int4` — Zyphra's quantized release). Voices: `.named`
(27 ids from `voices.json`, "none" for no voice), `.referenceAudio` (192-d embedding, no transcript), `.auto` =
"savannah". Declares no emotion, duration or multi-speaker control, so the engine refuses those. metaData: `seed`,
`temperature`, `topK`, `topP`, `speakingRate`, `loudnessLUFS`, `fmaxHz`, `maxFrames`, `voiceCacheKey`,
`evictVoiceCacheKeys` (caller-keyed voice cache, 4 keys); `language` (turns on normalization and short texts),
`textNormalization`, `shortText`, `startImmediately` (booleans). Word timings name the normalized words.

**Word timings (0.2.0, contract 1.65.0):** the surface declares `TTSTimingDeclaration(source: .native, wordResolution:
1/15, streamed: true)`; `timingDetail: .words` fills `TTSResponse.timings` and the chunks' timings (STR-8 in
`zonos3-gates validate`); `.phonemes` is refused.

**Published 2026-11-11:** weights `mlx-community/ZONOS3-Mini-swift-ptq` @ `a95067477f04c1feff6c3a16a431a7e409bee72a`
(without `codec-full/`; LFS SHA-256s equal to the gated local files, and a fresh download through the engine passes
`zonos3-gates validate-store` 27 / 27); code `xocialize/mlx-zonos3-tts-swift` v0.1.0.

**0.3.0, published 2026-12-24:** the same repository @ `6cfab0bb03478def1ac81efdf01735b96679417c` (adds
`lm/text_rows.safetensors` and `config.json` `text`; the three weight files are unchanged). Fresh download through the
engine: `validate-store` 44 / 44. A store filled by 0.2.0 is reported incomplete, fetches only the changed files and passes
too: the text rows are named in full in `Zonos3Configuration.files`, because the old store already satisfies
`lm/*.safetensors`. The normalizer's static library is a release asset (`ZyphraTextNorm.xcframework.zip`), pinned by
checksum in `Package.swift`.

Download globs name each weight directory (`codec/*.safetensors` …): a glob without a `/` also matches on the basename, and
a bare `model.safetensors` would pull the 2.2 GB full decoder as well. The backbone lives in `lm/` for that reason.
