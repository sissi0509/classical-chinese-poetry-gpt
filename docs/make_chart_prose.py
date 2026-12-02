"""Chart for FINDINGS question 8: poems-only vs + prose (data v3), fair loss and free-poem taste.
Numbers: judge/round5/README.md. Usage: .venv/bin/python docs/make_chart_prose.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

models = ["v2-60k · poems", "v2-40k · poems", "v3 wide512", "v3 win256", "v3 150k steps", "v3 deep12", "v3-60k"]
prose = [False, False, True, True, True, True, True]
loss = [3.707, 3.737, 3.730, 3.763, 3.736, 3.720, 3.799]   # fair combined loss, v2 val poems
taste = [4.85, 4.51, 4.50, 4.38, 4.24, 4.17, 3.99]          # round 5, 150 free poems per model
se = [0.09, 0.09, 0.09, 0.09, 0.08, 0.08, 0.08]
REAL = 6.85
BLUE, GOLD, INK, INK2, GRID, SURF = "#2a78d6", "#c98a1b", "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
col = [GOLD if p else BLUE for p in prose]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 4.2), facecolor=SURF)
y = list(range(len(models)))
for ax in (a, b):
    ax.set_facecolor(SURF)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_yticks(y)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(models) - 0.5, -1.0)

for v, yy, c in zip(loss, y, col):
    a.plot(v, yy, "o", color=c, markersize=8, markeredgecolor=SURF, markeredgewidth=2)
    a.annotate(f"{v:.3f}", (v, yy), textcoords="offset points", xytext=(0, 9), ha="center", color=INK2, fontsize=9)
a.set_yticklabels(models)
a.set_xlim(3.82, 3.69)
a.set_xlabel("fair loss (lower is better → right; axis zoomed)")
a.set_title("Loss: no prose model beats poems-only", loc="left", fontsize=11, color=INK)

for v, s, yy, c in zip(taste, se, y, col):
    b.errorbar(v, yy, xerr=s, fmt="o", color=c, markersize=8, markeredgecolor=SURF, markeredgewidth=2,
               ecolor=c, elinewidth=2, capsize=0)
    b.annotate(f"{v:.2f}", (v, yy), textcoords="offset points", xytext=(0, 9), ha="center", color=INK2, fontsize=9)
b.axvline(REAL, color=INK2, linestyle=(0, (4, 3)), linewidth=1.5)
b.text(REAL + 0.15, -0.75, f"real poems\n{REAL}", ha="left", va="center", color=INK2, fontsize=9)
b.set_yticklabels([])
b.set_xlim(1, 10)
b.set_xlabel("taste, blind LLM judge (1–10, ±1 standard error)")
b.set_title("Taste: poems-only still best", loc="left", fontsize=11, color=INK)
b.plot([], [], "o", color=BLUE, label="poems only")
b.plot([], [], "o", color=GOLD, label="+ prose (v3)")
b.legend(loc="lower right", frameon=False, fontsize=9)

fig.tight_layout()
fig.savefig("docs/prose_vs_poems.png", facecolor=SURF, dpi=160)
