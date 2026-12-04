"""Fat round-2 buffers as plain npy (CSR parts, codes and comparisons of r1.0 and r2.0) for engine-only runs."""
import json, numpy as np
import ecarsi.stages.common as C
from msp.integrate.deg import MIN_DE_GROUP_SIZE
REF = dict(path="/scratch/groups/lei/chensj16/eca/pool/requests/Fat-ts-20261028-78e44cf194443932282c.compute-round-54532d8e11b126d8/f7ee501db2e24e2dad619d2a8b76963c/outputs/prepared.json",
           sha256="07d46d54a7ccd3bab4e74f806069215ea5d61c48b445502b6d2ae2d7371b7260")
bundle, plan, loaded = C._deg_buffers(REF)
X = loaded.X
out = "/scratch/groups/lei/chensj16/eca/runs/deg-dev-20261203/fat"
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
