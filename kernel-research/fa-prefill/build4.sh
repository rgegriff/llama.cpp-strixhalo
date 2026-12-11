#!/bin/bash
# build fa_prefill4 (or fa_prefill4_<SUFFIX> with DEFS="-D..."); prints the kernels' register / LDS use. Does not touch the GPU.
cd "$(dirname "$(readlink -f "$0")")"; mkdir -p logs
OUT=fa_prefill4${SUFFIX:+_$SUFFIX}
/usr/lib/llvm-21/bin/clang++ -x hip --offload-arch=gfx1151 -O3 -DNDEBUG -std=gnu++17 -Wno-unused-result -Wno-unused-value \
  -Rpass-analysis=kernel-resource-usage $DEFS fa_prefill4.hip -o $OUT 2> logs/build_$OUT.log || { grep -m5 -B2 -A6 'error' logs/build_$OUT.log; exit 1; }
grep -E "Function Name|VGPRs:|Occupancy|LDS Size|ScratchSize" logs/build_$OUT.log | sed -E 's/.*(Function Name: |VGPRs: |Occupancy \[waves\/SIMD\]: |LDS Size \[bytes\/block\]: |ScratchSize \[bytes\/lane\]: )([^ ]*).*/\2/' | paste - - - - - | awk '{printf "%-70.70s vgpr %s scratch %s occ %s lds %s\n",$1,$2,$3,$4,$5}' | grep -v "flags\|combine\|q8_0"
