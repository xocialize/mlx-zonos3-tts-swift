# Notices

This package is a Swift-MLX port of ZONOS3-Mini.

- **Model weights** — Zyphra, Inc., Apache-2.0 (`Zyphra/ZONOS3-Mini`). Converted without change of values from the
  release GGUFs (`Tools/convert_gguf.py`) and published as `mlx-community/ZONOS3-Mini-swift-ptq`.
- **Port source** — Zyphra's ZONOS3-Mini runtime, MIT, Copyright (c) 2026 Zyphra, Inc.
  (`github.com/Zyphra/ZONOS3-Mini` @ `4c66ceac`). The Swift files are translations of Zyphra's own
  `servers/mlx/src/zonos3_mlx` (backbone, codec decoder, speaker encoder, sampler, scheduler) and of
  `model/src/zonos3/{tts,codec/stream_host.py}` (prompt, delay, stream decode, host iSTFT / resampler). Nothing here
  derives from `model/src/zonos3/codec/s1dac/vendor` or `model/src/zonos3/models/third_party/antspeaker`.
- **Text rows and tables** — `lm/text_rows.safetensors` and `config.json` `text`: Zyphra's `pause_tokens_s5000.pt`
  (Apache-2.0) and the registries and alignment heads of its runtime (MIT, `afa8e4b`).
- **Text normalizer** — `zyphra-textnorm` 0.3.2 (`github.com/Zyphra/zyphra-textnorm` @ `bc3157c`), linked as a static
  library: MIT AND Apache-2.0 (NVIDIA NeMo grammars) AND Unicode-3.0. Its LICENSE, NOTICE and licence texts travel in
  `ZyphraTextNorm.xcframework/licenses`; an app that ships this package carries them too.
- **Gated-delta Metal kernel** — `Sources/Zonos3Core/GatedDeltaKernel.swift`, from mlx-lm
  (`mlx_lm/models/gated_delta.py`), MIT, Copyright © 2025 Apple Inc., as adapted by Zyphra.
- **NPY / WAV helpers** — lifted from `xocialize/mlx-step-audio-editx-swift` via `mlx-sam-audio-swift`.
