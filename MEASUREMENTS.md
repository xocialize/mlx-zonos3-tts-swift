# mlx-zonos3-tts-swift — measurements

M5 Max / 128 GB, macOS 27.3, release build, `zonos3-gates --synth`, PTQ backbone, MLX buffer pool uncapped.
All numbers below were read from runs on 2026-11-11.

## End to end (S2b): 10 English dub lines × 3 seeds, voice = Roxy (embedding)

Scored with the fleet's unchanged scorers (`WIP/dia-eval/harness/score_dia.py`).

| system | word err | fail > 0.30 | cos to Roxy (min) | OVRL | trimmed s |
|---|---|---|---|---|---|
| this port | 0.002 | 0 % | 0.794 (0.731) | 3.37 | 4.75 |
| upstream MLX server (E30 V0) | 0.005 | 0 % | 0.800 (0.670) | 3.42 | 4.73 |

Different sampling noise, so takes differ; the distributions agree.

## Speed (warm, in process, one request at a time)

| configuration | × real time | first audio |
|---|---|---|
| `keep2_plain`, 6 s lines | 8.9–9.6 | 26–33 ms |
| `keep2_plain`, 10–11 s lines | 9.8–10.1 | 29–49 ms |
| `full_mr`, 6 s lines | 5.5–5.6 | 68 ms |

Component speeds: teacher-forced LM 208 rows/s (15 rows = 1 s of audio); `keep2_plain` decode alone 35× real time;
speaker embedding 0.09 s warm (0.63 s first call) for a 10.2 s clip.

## Memory (`/usr/bin/time -l`, peak memory footprint of the CLI process)

| configuration | peak |
|---|---|
| backbone + `keep2_plain` + speaker encoder, 12 takes of 10–11 s | 3.28 GB |
| backbone + `full_mr` + speaker encoder, 6 takes of 6 s | 5.47 GB |

Those are uncapped-pool CLI peaks. The manifest is declared from the engine run below.

## Through MLXServeEngine (`zonos3-gates validate`, MLX cache 1 GiB) — the manifest's source

Three runs, 26 / 26 checks each time in the last two (the first predates the re-prepare check).

| point | phys_footprint |
|---|---|
| after `prepare` (resident) | 1.60 GB, all runs |
| lifetime peak after the short requests (named, cloned, fast, slow, French, streamed) | 2.75 – 2.79 GB |
| lifetime peak after a 67.8 s request | 2.76 – 2.79 GB (activation 1.16 – 1.19 GB; no growth with length) |
| after evict | 1.45 – 1.49 GB with MLX active 0.00 GB; a second prepare lands at 1.69 GB, a second evict at 0.56 GB |

Declared: 1.75 GB resident + 1.5 GB activation.

Speed through the engine: 8.2 – 9.3× real time on 6 s lines, 10.4× on the 67.8 s request; first streamed chunk after
92 – 95 ms (engine stream, first request of that kind); cancel returns 4 – 8 ms after the request. The first request
after load took 9.6 s (kernel compilation) — the package has no load-time warm-up.

The same seed returns the same bytes; `run()` and the stream of the same seed agree to 16-bit rounding (4.3e-5).

Engine-path takes scored with the fleet scorers (one take each): cloned from the 24 kHz reference through
AVAudioConverter, cosine to Roxy 0.792 / 0.813; `speakingRate` 24 vs 9 gives 3.93 s vs 5.70 s for the same line; word
error 0 on all six.

## Fresh download (`zonos3-gates validate-store`, empty models root)

The engine materialized the published checkpoint in 252.6 s (1.28 GB; only the three declared weight files, not the
full decoder), then passed 27 / 27; resident 1.61 GB, activation 1.17 GB. The downloaded weight files hash-equal the
local conversion.

## Word timings (0.2.0, AB-A-0288) — 2026-11-15

Yardstick: Qwen3-ForcedAligner-0.6B (bf16, mlx-audio Python; its timestamps sit on an 80 ms grid) run on each take with
the known text. Lines: the 10 E19 English dub lines, voice = Roxy cloned from `ref_s1.wav` (embedding). Machine: M5 Max,
shared with other sessions' builds (load average 7–8), so speeds below are paired, not absolute.

**Head choice (upstream oracle, `Tools/laci/laci_capture.py` + `laci_score.py`).** Upstream's heads were
selected on `lm/mect_60k`; the release LM (and this port's PTQ GGUF) is the sibling fine-tune `rate30_20k_r2grpo`. On 30
oracle takes, every global-attention head's text softmax was read by a teacher-forced pass; rules fitted on seed 0,
scored on seeds 1–2 (344 words):

| readout | onset median | p90 |
|---|---|---|
| upstream's 4 heads (7,11)(7,14)(7,4)(3,6), centroid crossing only | 55 ms | 436 ms |
| (7,14)+(7,4), crossing only | 38 ms | 179 ms |
| (7,14)+(7,4) + smoothing + silence snap (−50 dBFS) + tie spread — **shipped** | 27 ms | 76 ms |
| upstream's 4 heads with the same rules | 38 ms | 206 ms |
| no probe: onsets by character position over the take | 244 ms | 457 ms |

Quantization: the f16 backbone (converted from `lm/zonos3_mini/model.pth` with upstream's `convert_gguf.py`) read on the
same rows gives the same score (55.5 vs 55.4 ms median for the 4-head readout); the PTQ vs f16 centroid differs by 0.03
tokens median, 0.31 p99. The heads survive Q4/Q8.

**This port, end to end** (`zonos3-gates --timings`, fresh takes, 3 seeds × 10 lines, 516 words, scored by
`Tools/laci/score_swift_timings.py`):

| | median | p90 | mean (signed) |
|---|---|---|---|
| onset | 32 ms | 81 ms | +0.5 ms |
| end | 33 ms | 93 ms | +5.5 ms |

No zero-length words; the streamed words equal the whole-request words on all 30 takes. The timeline's origin is the
first output sample (generated frame 0); upstream's offline decode keeps the 3 silence-prefill frames in front, which is
why the fitted offset is −0.5 rows here and 2.5 rows on upstream output.

**Cost.** Paired on the same takes (timings off, then on, 20 takes): time ratio median 1.006 (0.92–1.23, noise of the
shared machine). Through MLXServeEngine (`validate`): resident 1.60 GB, activation 1.22 GB (declared 1.75 + 1.5 GB,
unchanged).

**Streaming lag.** A word finalizes once the next word's onset is known. With a player starting at the first chunk, every
word but the first had its timing before playback reached it (median 1.7 s ahead, 172 words); the first word's timing
arrived 0.01–0.14 s after its start in 10 takes. Delay playback by ~150 ms, or start the mouth on the first chunk.

Aligner speed for reference (Python, warm): 34 ms per 5 s line (bf16), 37 ms (8-bit).

## Text update (0.3.0, 2026-12-23, AB-T-0780)

M5 Max, one cloned voice (Roxy's clip), seeds 0–3, this port and upstream's MLX runtime (`afa8e4b`) side by side; the seeds
do not correspond. Whisper-large-v3-turbo transcripts.

**Short texts** ("Yes.", "Stop!", "Hello?", "Thank you.", "Tuesday."; 20 takes per cell), word error:

| | filler and cut (default with a language) | generated alone |
|---|---|---|
| this port | 0.00 (all cut at a silence, first attempt) | 5.4 – 8.3 per line: the takes run on into invented words |
| upstream | 0.00 | 0.8 – 6.8 per line |

**Pause markers**: longest gap inside the take (50 ms windows, 25 dB under the peak), mean of 12 takes over 3 lines:

| | no marker | 0.5 s marker | 2 s marker |
|---|---|---|---|
| this port | 0.21 s | 0.34 s | 0.49 s |
| upstream | 0.20 s | 0.35 s | 0.52 s |

The markers lengthen a pause but fall well short of their nominal seconds, in upstream's runtime as here.

Other languages, one word each ("Merci.", "Danke.", "Gracias.", "ありがとう。", "谢谢。"; 3 seeds, English reference voice): all 15
cut at a silence on the first attempt, 13 transcribed exactly (one German and one Japanese take not).

**Normalizer memory**: 56 MB after the first English text, 118 MB after five languages, 560 MB once all 43 were used. The
process keeps it, also after the package unloads (declared resident raised from 1.75 to 1.9 GB).

Scripts: `Tools/text/` (upstream takes, scoring, line lists) and `zonos3-gates --synth … --language en [--no-short]`.
