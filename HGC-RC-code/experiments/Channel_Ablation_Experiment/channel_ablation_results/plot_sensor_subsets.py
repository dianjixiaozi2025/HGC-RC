"""Rebuild the manuscript figure and supporting table from the per-seed results."""

import ast
import csv
import itertools
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


source = Path(__file__).resolve().parent
output = source.parent / "output" / "pdf"
output.mkdir(parents=True, exist_ok=True)
channels = (2, 3, 4, 5)
seeds = (42, 123, 2024, 3407, 10007)
subsets = [s for k in range(1, 5) for s in itertools.combinations(channels, k)]
runs = {}
with (source / "per_seed.csv").open(newline="") as handle:
    for row in csv.DictReader(handle):
        key = (tuple(ast.literal_eval(row["channels"])), int(row["seed"]))
        if key in runs:
            raise ValueError(f"Duplicated run: {key}")
        runs[key] = row
if set(runs) != set(itertools.product(subsets, seeds)):
    raise ValueError("Expected all 15 subsets evaluated with the same five seeds")


def scores(subset, metric):
    return [100 * float(runs[subset, seed][metric]) for seed in seeds]


plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
fig = plt.figure(figsize=(7.15, 4.85))
grid = fig.add_gridspec(1, 4, width_ratios=[0.9, 1.3, 3.35, 1.28],
                        left=0.025, right=0.985, bottom=0.12, top=0.91, wspace=0.10)
group, matrix, chart, values = [fig.add_subplot(grid[0, j]) for j in range(4)]
ink = "#203B50"
for axis in (group, matrix, chart, values):
    axis.set_ylim(14.65, -0.65)
    axis.set_yticks([])
    axis.spines[:].set_visible(False)
    for y in (3.5, 9.5, 13.5):
        axis.axhline(y, color="#c6cfd4", linewidth=0.65, zorder=0)

for axis in (group, values):
    axis.set_xlim(0, 1)
    axis.set_xticks([])
group.set_title("Subset", loc="left", fontsize=9)
for y, label in [(1.5, "Single"), (6.5, "Pair"), (11.5, "Triple"), (14, "All four")]:
    group.text(0.02, y, label, va="center", color=ink)
matrix.set_xlim(1.55, 5.45)
matrix.set_xticks(channels, [str(i) for i in channels])
matrix.xaxis.tick_top()
matrix.tick_params(length=0, pad=1)
matrix.set_title("Channel ID", pad=3, fontsize=9)
chart.set_xlim(94.55, 100.12)
chart.set_xticks(range(95, 101))
chart.set_xlabel("Test accuracy (%)")
chart.grid(axis="x", linewidth=0.45, color="#dce2e5")
chart.tick_params(axis="x", length=3, color="#81929a")
chart.spines["bottom"].set_visible(True)
chart.spines["bottom"].set_color("#81929a")
chart.set_title("Five training runs per subset", fontsize=9)
values.set_title("Mean ± SD (%)", fontsize=9)
for index, subset in enumerate(subsets):
    acc = scores(subset, "accuracy")
    for ch in channels:
        included = ch in subset
        matrix.scatter(ch, index, s=24, color=ink if included else "white",
                       edgecolor=ink if included else "#b9c4c9", linewidth=0.75)
    chart.scatter(acc, [index + j for j in (-0.23, -0.115, 0, 0.115, 0.23)],
                  s=13, color="#7d919e", linewidth=0, zorder=2)
    mean = statistics.mean(acc)
    sd = statistics.stdev(acc)
    chart.scatter(mean, index, s=34, marker="D", color="#a84722",
                  edgecolor="white", linewidth=0.45, zorder=3)
    values.text(0.5, index, f"{mean:.2f} ± {sd:.2f}", ha="center", va="center", color=ink)

fig.savefig(output / "hit_acceleration_channel_subsets.pdf")
plt.close(fig)

table = [r"\begin{table*}[tbp]", r"\centering",
         r"\caption{HIT acceleration-channel subsets at $-2$ dB using the CrossSense residual backbone. Values are means and sample standard deviations across five seeds. The final column gives the mean paired accuracy difference (subset minus all four channels), in percentage points.}",
         r"\label{tab:hit_channel_subsets}", r"\begin{tabular}{lrrr}", r"\toprule",
         r"Channels & Accuracy (\%) & Macro-F1 (\%) & Difference (pp) \\", r"\midrule"]
for subset in subsets:
    acc, f1 = [scores(subset, m) for m in ("accuracy", "macro_f1")]
    delta = statistics.mean(x - y for x, y in zip(acc, scores(channels, "accuracy")))
    cells = [", ".join(map(str, subset))]
    cells.extend(f"{statistics.mean(xs):.2f} $\\pm$ {statistics.stdev(xs):.2f}" for xs in (acc, f1))
    cells.append(f"{delta:.2f}")
    table.append(" & ".join(cells) + r" \\")
table.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
(output / "hit_channel_subset_table.tex").write_text("\n".join(table) + "\n", encoding="utf-8")
