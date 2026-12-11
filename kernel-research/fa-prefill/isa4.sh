#!/bin/bash
# dump the device ISA of fa_prefill4.hip (DEFS as for build4.sh) into logs/<name>.s and split out one kernel: isa4.sh <name> <kernel-regex>
cd "$(dirname "$(readlink -f "$0")")"; mkdir -p logs
/usr/lib/llvm-21/bin/clang++ -x hip --offload-arch=gfx1151 -O3 -DNDEBUG -std=gnu++17 -Wno-unused-result -Wno-unused-value --cuda-device-only -S $DEFS fa_prefill4.hip -o logs/$1.all.s 2>/dev/null
awk -v re="$2" '/^_Z.*:/{on = ($0 ~ re)} on{print}' logs/$1.all.s > logs/$1.s; wc -l logs/$1.s
