"""libeca_deg.so: the engine with its C entry (src/eca_deg_capi.h, src/capi.cpp) and no Python, for callers such as
eca-olap's Rust service.

    python tools/build_capi.py <out dir> [jobs]

Compiles what setup.py compiles, with setup.py's own flags (VARIANTS and COMMON are read from it): the engine and the
table's vector math once per CPU family, the rest for baseline x86-64. libstdc++ and libgcc are linked in and only the
C entry is exported, so the library needs only libgomp.so.1, libm and libc, of the build machine's glibc or newer. CXX names the compiler (default g++).
The library reports pyproject.toml's version; a build that is not that release's tag adds +g<commit>, and .dirty when
the tree has uncommitted changes. The out dir gets libeca_deg.so, eca_deg_capi.h and BUILD (version, commit, compiler).
"""

import ast
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
out = os.path.abspath(sys.argv[1])
jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
cxx = os.environ.get("CXX", "g++")
os.makedirs(out + "/obj", exist_ok=True)

flags = {"os": os}  # setup.py's VARIANTS and COMMON, without running the rest of it
for node in ast.parse(open("setup.py").read()).body:
    if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in ("VARIANTS", "COMMON"):
        exec(compile(ast.Module([node], []), "setup.py", "exec"), flags)
common = flags["COMMON"] + ["-fPIC", "-Isrc"]


def git(*args, check=False):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=check).stdout.strip()


# the version is the library's only name for its code (callers key cached results on it): no checkout, no build
if git("rev-parse", "--is-inside-work-tree") != "true":
    sys.exit("build_capi.py: not in a git checkout; the version could not name the commit")


version = re.search(r'^version = "([^"]+)"', open("pyproject.toml").read(), re.M).group(1)
dirty = bool(git("status", "--porcelain"))
if dirty or git("describe", "--exact-match", "--tags", "HEAD") != "v" + version:
    version += "+g" + git("rev-parse", "--short=7", "HEAD", check=True) + (".dirty" if dirty else "")

units = [(f"{ns}_{src}", [f"src/{src}.cpp", f"-DED_NS={ns}", *arch.split()]) for ns, arch in flags["VARIANTS"] for src in ("engine", "vmath")]
units += [(src, [f"src/{src}.cpp", "-march=x86-64"]) for src in ("dispatch", "table")]
units.append(("capi", ["src/capi.cpp", "-march=x86-64", f'-DECA_DEG_VERSION="{version}"']))


def compile_one(unit):
    name, args = unit
    subprocess.run([cxx, *common, "-c", *args, "-o", f"{out}/obj/{name}.o"], check=True)
    return f"{out}/obj/{name}.o"


with ThreadPoolExecutor(jobs) as pool:
    objects = list(pool.map(compile_one, units))
# only the C entry is exported: the standard library's templates instantiated here (default visibility whatever
# -fvisibility says, two of them STB_GNU_UNIQUE) would otherwise meet the libstdc++ of whoever loads the library
with open(out + "/obj/exports.map", "w") as f:
    f.write("{ global: eca_deg_*; local: *; };\n")
subprocess.run([cxx, "-shared", "-o", out + "/libeca_deg.so", *objects, "-fopenmp", "-static-libstdc++", "-static-libgcc",
                f"-Wl,--version-script={out}/obj/exports.map", "-Wl,-soname,libeca_deg.so"], check=True)
subprocess.run(["cp", "src/eca_deg_capi.h", out], check=True)
compiler = subprocess.run([cxx, "--version"], capture_output=True, text=True).stdout.splitlines()[0]
with open(out + "/BUILD", "w") as f:
    f.write(f"eca-deg {version}\ncommit {git('rev-parse', 'HEAD')}{' (with uncommitted changes)' if dirty else ''}\ncompiler {compiler}\n")
print(open(out + "/BUILD").read(), end="")
