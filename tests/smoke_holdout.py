"""Execute the full notebook from a fresh checkout with a noninteractive backend."""
import json
import os
from pathlib import Path
os.environ["MPLBACKEND"] = "Agg"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
root = Path(__file__).resolve().parents[1]
os.chdir(root)
nb = json.loads((root / "code.ipynb").read_text(encoding="utf-8"))
scope = {}
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] == "code":
        exec(compile("".join(c["source"]), f"cell-{i}", "exec"), scope)
assert len(scope["results"]) == 4
for result in scope["results"]:
    assert result["test_n"] == 48
    assert sum(map(sum, result["confusion_matrix"])) == 48
print(scope["summary"].to_string(index=False))
