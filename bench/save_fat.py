"""Fat round-2 buffers as plain npy (CSR parts, codes and comparisons of r1.0 and r2.0) for engine-only runs."""
import json, os, numpy as np
import ecarsi.stages.common as C
from msp.integrate.deg import MIN_DE_GROUP_SIZE
REF = dict(path=os.environ["FAT_REF"], sha256=os.environ["FAT_REF_SHA256"])  # an MSP round's prepared.json
bundle, plan, loaded = C._deg_buffers(REF)
X = loaded.X
out = os.environ["FAT_OUT"]
for name in ("data", "indices", "indptr"):
    np.save(f"{out}/{name}.npy", np.asarray(getattr(X, name)))
meta = {"shape": list(X.shape), "var_names": list(map(str, loaded.var_names)), "keys": []}
for item in plan:
    cats = list(item["cats"]); pos = {c: i for i, c in enumerate(cats)}
    codes = np.array([pos[x] for x in loaded.obs[item["key"]].astype(str)], np.int32)
    np.save(f"{out}/codes-{item['key']}.npy", codes)
    sizes = np.bincount(codes, minlength=len(cats))
    glob = [[pos[g], None] for g in item["valid"]]
    loc = [[pos[c], [pos[n] for n in nb]] for c, nb in item["top3"].items() if nb and sizes[pos[c]] >= MIN_DE_GROUP_SIZE]
    meta["keys"].append({"key": item["key"], "cats": cats, "globals": glob, "locals": loc})
json.dump(meta, open(f"{out}/meta.json", "w"))
print("saved", X.shape, X.nnz)
