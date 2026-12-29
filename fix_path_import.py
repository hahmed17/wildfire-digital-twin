"""Move `from pathlib import Path` to the top of the first code cell of both
Border 2 notebooks, above the line that uses it. Run from the repo root."""
import json

for nb_path in ["border2_experiment.ipynb", "border2_prepare_data.ipynb"]:
    nb = json.load(open(nb_path))
    cell = next(c for c in nb["cells"] if c["cell_type"] == "code")
    lines = "".join(cell["source"]).split("\n")
    lines = [l for l in lines if l.strip() != "from pathlib import Path"]
    lines.insert(0, "from pathlib import Path")
    text = "\n".join(lines)
    cell["source"] = [l + "\n" for l in text.split("\n")[:-1]] + [text.split("\n")[-1]]
    with open(nb_path, "w") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"{nb_path}: Path now imported on line 1 of the first code cell")
