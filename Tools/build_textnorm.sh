#!/bin/bash
# Artifacts/ZyphraTextNorm.xcframework from a zyphra-textnorm checkout (Rust, github.com/Zyphra/zyphra-textnorm):
#   Tools/build_textnorm.sh <checkout at bc3157c = v0.3.2, the version ZONOS3-Mini pins>
# One arm64 object with every symbol but the C ABI made local, so another Rust library in the same app cannot collide.
set -euo pipefail
src=$(cd "$1" && pwd); root=$(cd "$(dirname "$0")/.." && pwd); os=26.0
[[ $(git -C "$src" rev-parse --short=7 HEAD) == bc3157c ]] || { echo "expected zyphra-textnorm bc3157c" >&2; exit 1; }
# panic messages carry source paths: remap them, so the builder's home folder does not ship in the binary
remap="--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo --remap-path-prefix=$src=/zyphra-textnorm --remap-path-prefix=$HOME=/home"
(cd "$src" && RUSTFLAGS="$remap" MACOSX_DEPLOYMENT_TARGET=$os cargo rustc --release --lib --features capi --crate-type staticlib)
work=$(mktemp -d); syms=$(grep -oE 'zyphra_textnorm_[a-z_]+\(' "$src/include/zyphra_textnorm.h" | tr -d '(' | sort -u)
sed 's/^/_/' <<<"$syms" > "$work/exported"
xcrun ld -r -arch arm64 -platform_version macos $os $os $(sed 's/^/-u /' "$work/exported") -exported_symbols_list "$work/exported" \
  "$src/target/release/libzyphra_textnorm.a" -o "$work/textnorm.o"
xcrun strip -S -x "$work/textnorm.o"
xcrun libtool -static -o "$work/libZyphraTextNorm.a" "$work/textnorm.o"
mkdir "$work/include"; cp "$src/include/zyphra_textnorm.h" "$work/include/"
printf 'module CZyphraTextNorm {\n    header "zyphra_textnorm.h"\n    export *\n}\n' > "$work/include/module.modulemap"
out="$root/Artifacts/ZyphraTextNorm.xcframework"; rm -rf "$out"; mkdir -p "$root/Artifacts"
xcodebuild -create-xcframework -library "$work/libZyphraTextNorm.a" -headers "$work/include" -output "$out" >/dev/null
mkdir -p "$out/licenses"; cp "$src"/LICENSE* "$src"/NOTICE* "$out/licenses/" 2>/dev/null || true; [[ -d "$src/licenses" ]] && cp -R "$src/licenses/." "$out/licenses/"
rm -rf "$work"
if strings -a "$out"/macos-arm64/*.a | grep -qF "$HOME"; then echo "the library names $HOME" >&2; exit 1; fi
# the release asset Package.swift names by URL and checksum
(cd "$root/Artifacts" && rm -f ZyphraTextNorm.xcframework.zip && zip -qrX ZyphraTextNorm.xcframework.zip ZyphraTextNorm.xcframework)
(cd "$root" && swift package compute-checksum Artifacts/ZyphraTextNorm.xcframework.zip); du -sh "$root"/Artifacts/*
