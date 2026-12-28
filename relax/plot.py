"""Plot archived measurements only. Usage: python plot.py output.png"""
import csv
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with Path(__file__).with_name("measurements.csv").open() as source:
    rows = [r for r in csv.DictReader(source) if r["role"] == "DYNAMIC_PRIMARY"]
if [r["frame"] for r in rows] != [f"frame_{i:02d}" for i in range(1, 11)]:
    raise ValueError("Expected the 10 primary frames in order")
navy, pale, teal, red = "#142e46", "#aac3d7", "#007c76", "#b44324"
plt.rcParams.update({"font.size": 10, "text.color": navy, "axes.labelcolor": navy,
                     "xtick.color": navy, "ytick.color": navy, "axes.titlecolor": navy})
fig, grid = plt.subplots(2, 2, figsize=(12, 7.7))
fig.subplots_adjust(left=.065, right=.98, bottom=.135, top=.82, wspace=.18, hspace=.42)
fig.text(.065, .927, "10177    /    Local relaxation of the K, P and R chains", weight="bold", fontsize=19)
fig.text(.065, .879, "10 dynamic frames    •    Corrected topology and caps    •    Restrained backbone    •    150 ps in explicit water", fontsize=11)
for ax, (title, key, suffix, color) in zip(grid.flat, [
        ("All-atom clashscore", "clashscore", "", teal),
        ("Side-chain rotamer outliers (%)", "rot_out", "_pct", teal),
        ("Twisted peptides  (30° ≤ |ω| < 150°)", "twisted_pep", "_n", teal),
        ("Non-Pro cis peptides  (|ω| < 30°)", "cis_nonpro", "_n", red)]):
    for stage, shift, shade in [("before", -.19, pale), ("after", .19, color)]:
        values = [float(r[f"{key}_{stage}{suffix}"]) for r in rows]
        ax.bar([x + shift for x in range(10)], values, width=.36, color=shade, label=stage.title())
    ax.set_title(title, loc="left", weight="bold", pad=10)
    ax.set_xticks(range(10), [f"F{i:02d}" + ("*" if i == 9 else "") for i in range(1, 11)])
    ax.set_xlim(-.6, 9.6)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
    ax.grid(axis="y", color="#e1e7eb")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=9)
fig.text(.065, .060, "* F09 starts after upstream NVT. The other nine start before it. Reference and extra F09 control excluded.")
fig.text(.065, .025, "After relaxation, 8/10 frames have Cα inversions. All 10 retain non-Pro cis peptides and fail the local quality gate.", weight="bold")
with open(sys.argv[1], "xb") as out:
    fig.savefig(out, dpi=125, format="png")
