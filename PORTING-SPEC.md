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

Out (not ported): raw-reference prefix + its 4 GB encoder and SSL teacher, speaker CFG, LACI rollback / retry (the
detector, ACI masks, stop boost) and duration targets,
activation steering, accent adapters, speech editing, phoneme input, **text normalization** (text is tokenized as
written; upstream normalizes 9 languages with `zyphra-textnorm`).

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
| T2 timing rules | `swift test --filter WordTimingTests`: the tracker vs `WIP/zonos3-eval/harness/laci_timing_ref.py` on 3 takes, whole request and streamed at three decode lags, 1e-9 | PASSED 2026-11-15 |
| S7 engine wrap | `MLXZonos3TTS` on `Capability.tts`: `swift test` 25 / 25 (manifest, MAT, CAN, request plane); `zonos3-gates validate` 26 / 26 through MLXServeEngine | PASSED 2026-11-11 |

Gates run as CLI modes on the GPU stream (quantized matmuls are Metal-only).

## Checkpoint layout (`Tools/convert_gguf.py`)

`lm/model.safetensors` (backbone: Q4_0 experts, Q8_0 mixers and logits head as MLX affine, group 32, exact repack),
`codec/` (`keep2_plain`), `codec-full/` (`full_mr`), `speaker_encoder/`, `config.json` (every GGUF metadata key +
quantized tensors' bit widths), `tokenizer.json`.

## Engine package (`MLXZonos3TTS`)

`Zonos3Package` on `tts`, streaming by audio chunk; one tier (`.int4` — Zyphra's quantized release). Voices: `.named`
(27 ids from `voices.json`, "none" for no voice), `.referenceAudio` (192-d embedding, no transcript), `.auto` =
"savannah". Declares no emotion, duration or multi-speaker control, so the engine refuses those. metaData: `seed`,
`temperature`, `topK`, `topP`, `speakingRate`, `loudnessLUFS`, `fmaxHz`, `maxFrames`, `voiceCacheKey`,
`evictVoiceCacheKeys` (caller-keyed voice cache, 4 keys).

**Word timings (0.2.0, contract 1.65.0):** the surface declares `TTSTimingDeclaration(source: .native, wordResolution:
1/15, streamed: true)`; `timingDetail: .words` fills `TTSResponse.timings` and the chunks' timings (STR-8 in
`zonos3-gates validate`); `.phonemes` is refused.

**Published 2026-11-11:** weights `mlx-community/ZONOS3-Mini-swift-ptq` @ `a95067477f04c1feff6c3a16a431a7e409bee72a`
(without `codec-full/`; LFS SHA-256s equal to the gated local files, and a fresh download through the engine passes
`zonos3-gates validate-store` 27 / 27); code `xocialize/mlx-zonos3-tts-swift` v0.1.0.

Download globs name each weight directory (`lm/*.safetensors` …): a glob without a `/` also matches on the basename, and
a bare `model.safetensors` would pull the 2.2 GB full decoder as well. The backbone lives in `lm/` for that reason.
