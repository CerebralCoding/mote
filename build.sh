#!/bin/sh
# One command, no build.zig. `./build.sh` builds ./mote in Debug (0:01, the dev loop: the work is on the GPU),
# `./build.sh release` in ReleaseFast (benchmarks), `./build.sh test` builds and runs tests/quants.zig.
set -e
cd "$(dirname "$0")"
MODE=Debug
if [ "$1" = release ] || [ "$1" = test ]; then MODE=ReleaseFast; fi
FLAGS="-O $MODE -lc -lobjc -framework Metal -framework Foundation -framework CoreGraphics -framework ImageIO"
if [ "$1" = test ]; then
    MOTE_KERNELS="$PWD/kernels" zig test --dep mote -Mroot=tests/quants.zig -Mmote=src/main.zig $FLAGS
else
    zig build-exe src/main.zig $FLAGS -femit-bin=mote
fi
