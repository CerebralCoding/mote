#!/bin/sh
# One command, no build.zig. `./build.sh` builds ./mote in Debug (0:01, the dev loop: the work is on the GPU),
# `./build.sh release` in ReleaseFast (benchmarks), `./build.sh test` builds and runs tests/quants.zig.
# It builds with the pinned Zig below, downloaded once into .zig-toolchain/ (mlx-serve's scripts/fetch-zig.sh).
set -e
cd "$(dirname "$0")"
ZIG_VERSION=0.17.1
ZIG_SHA256=75f1bc7a1e9852f17ec9a0c1895f767c4ec56d46bc8a834920eece1d0359dd8d
ZIG=.zig-toolchain/zig
if [ "$(cat .zig-toolchain/.version 2>/dev/null)" != "$ZIG_VERSION" ] || [ ! -x "$ZIG" ]; then
    if [ "$(uname -sm)" != "Darwin arm64" ]; then echo "mote builds on Apple Silicon Macs only" >&2; exit 1; fi
    ASSET="zig-aarch64-macos-$ZIG_VERSION"
    TMP="$(mktemp -d)"
    trap 'rm -rf "$TMP"' EXIT
    echo "downloading Zig $ZIG_VERSION into .zig-toolchain"
    curl -fsSL --retry 3 -o "$TMP/$ASSET.tar.xz" "https://ziglang.org/download/$ZIG_VERSION/$ASSET.tar.xz"
    echo "$ZIG_SHA256  $TMP/$ASSET.tar.xz" | shasum -a 256 -c - >/dev/null
    tar xf "$TMP/$ASSET.tar.xz" -C "$TMP"
    # The cache holds paths of the toolchain it was built with.
    rm -rf .zig-toolchain .zig-cache
    mv "$TMP/$ASSET" .zig-toolchain
    echo "$ZIG_VERSION" > .zig-toolchain/.version
fi
MODE=Debug
if [ "$1" = release ] || [ "$1" = test ]; then MODE=ReleaseFast; fi
FLAGS="-O $MODE -lc -lobjc -framework Metal -framework IOKit -framework Foundation -framework CoreGraphics -framework ImageIO"
if [ "$1" = test ]; then
    MOTE_KERNELS="$PWD/kernels" "$ZIG" test --dep mote -Mroot=tests/quants.zig -Mmote=src/main.zig $FLAGS
else
    "$ZIG" build-exe src/main.zig $FLAGS -femit-bin=mote
fi
