"""Which functions of an eca_deg._core .so use instructions beyond baseline x86-64 (SSE2)? Only the C++ cores
built for newer CPUs (ed::k_avx2, k_znver2, k_avx512, k_znver4) may; anything else would crash on a CPU that
lacks them, before or regardless of the run-time dispatch (as in eca-umap and eca-leiden). Functions GCC cloned
inside one object ("[clone .isra.0]", ".constprop.0": internal to it, so called only by the build that made them)
count with the cores; a template the builds share (one copy kept at link time) does not.
python3 bench/isa_check.py eca_deg._core*.so   (needs objdump from binutils)"""

import re
import subprocess
import sys

KERNELS = re.compile(r"ed::k_(avx2|znver2|avx512|znver4)::")
# not in baseline x86-64: VEX/EVEX (mnemonics starting with v), wide or mask registers, BMI/ABM/MOVBE/POPCNT and
# SSE3..SSE4.2 instructions
BEYOND = re.compile(
    r"^(v\w+|(popcnt|lzcnt|tzcnt|movbe)[wlq]?|(andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx"
    r"|adcx|adox)[lq]?|crc32[bwlq]?|pshufb|palignr|pmulld|pminsd|pmaxsd|pminud|pmaxud|pminsb|pmaxsb|pminuw|pmaxuw"
    r"|ptest|round[sp][sd]|blendv?p[sd]|pblendvb|pblendw|insertps|extractps|pextr[bdq]|pinsr[bdq]|dpp[sd]"
    r"|h(add|sub)p[sd]|addsubp[sd]|movddup|movs[hl]dup|lddqu|pabs[bwd]|psign[bwd]|ph(add|sub)(w|d|sw)|pmaddubsw"
    r"|pmulhrsw|pcmpeqq|pcmpgtq|packusdw|pmov[zs]x\w+|mpsadbw|phminposuw|pcmp[ei]str[im]|movntdqa)$"
)
WIDE = re.compile(r"%(ymm|zmm)\d+|%k[0-7]\b")

out = subprocess.run(
    ["objdump", "-d", "-C", "--no-show-raw-insn", sys.argv[1]],
    capture_output=True,
    text=True,
    check=True,
).stdout
func, bad = None, {}
for line in out.splitlines():
    m = re.match(r"^[0-9a-f]+ <(.*)>:$", line)
    if m:
        func = m.group(1)
        continue
    m = re.match(r"^\s+[0-9a-f]+:\s+(\S+)\s*(.*)$", line)
    if not m or func is None:
        continue
    mnem, ops = m.group(1), m.group(2)
    if BEYOND.match(mnem) or WIDE.search(ops):
        bad.setdefault(func, set()).add(mnem)
LOCAL = re.compile(r"\[clone \.")
kernel = {f: s for f, s in bad.items() if KERNELS.search(f) or LOCAL.search(f)}
other = {f: s for f, s in bad.items() if f not in kernel}
print(f"{len(kernel)} functions of the newer cores (or cloned inside one) use newer instructions (expected)")
print(
    f"{len(other)} other functions do"
    + (":" if other else " (none: baseline everywhere else)")
)
for f, s in sorted(other.items()):
    print(f"  {f}: {' '.join(sorted(s)[:12])}")
sys.exit(1 if other else 0)
