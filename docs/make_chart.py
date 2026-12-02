Usage: .venv/bin/python docs/make_chart.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

models = ["v1 · 18M", "v2 · 19M", "v2 wide · 30M", "v2 deep · 30M"]
loss = [3.9337, 3.8330, 3.7961, 3.7773]           # fair loss on the data v1 val poems
taste = [4.24, 4.62, 4.73, 4.78]                   # LLM judge, 150 poems per model, pooled
se = [0.08, 0.09, 0.10, 0.09]
REAL = 6.86                                        # random real poems, same rounds
BLUE, INK, INK2, GRID, SURF = "#2a78d6", "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6), facecolor=SURF)
y = range(len(models))
for ax in (a, b):
    ax.set_facecolor(SURF)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_yticks(list(y))
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(models) - 0.5, -1.0)            # same rows in both panels; room above the first

a.plot(loss, y, "o", color=BLUE, markersize=8, markeredgecolor=SURF, markeredgewidth=2)
for v, yy in zip(loss, y):
    a.annotate(f"{v:.3f}", (v, yy), textcoords="offset points", xytext=(0, 9), ha="center", color=INK2, fontsize=9)
a.set_yticklabels(models)
a.set_xlim(3.98, 3.72)                             # reversed: better (lower) to the right
a.set_xlabel("fair loss (lower is better → right; axis zoomed)")
a.set_title("Loss: every step is a real gain\n(noise ≈ ±0.01)", loc="left", fontsize=11, color=INK)

b.errorbar(taste, y, xerr=se, fmt="o", color=BLUE, markersize=8, markeredgecolor=SURF, markeredgewidth=2,
           ecolor=BLUE, elinewidth=2, capsize=0)
b.axvline(REAL, color=INK2, linestyle=(0, (4, 3)), linewidth=1.5)
b.text(REAL + 0.15, -0.75, f"real poems\n{REAL}", ha="left", va="center", color=INK2, fontsize=9)
for v, yy in zip(taste, y):
    b.annotate(f"{v:.2f}", (v, yy), textcoords="offset points", xytext=(0, 9), ha="center", color=INK2, fontsize=9)
b.set_yticklabels([])
b.set_xlim(1, 10)
b.set_xlabel("taste, blind LLM judge (1–10, ±1 standard error)")
b.set_title("Taste: more data helps, size barely\n(still far below real poems)", loc="left", fontsize=11, color=INK)

fig.tight_layout()
fig.savefig("docs/loss_vs_taste.png", facecolor=SURF, dpi=160)
