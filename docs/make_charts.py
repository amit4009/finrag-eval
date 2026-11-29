"""
docs/make_charts.py -- the README's charts, drawn from the saved snapshots.

    uv run python docs/make_charts.py

Writes docs/img/<chart>-light.png and -dark.png; the README shows the one that
matches the reader's GitHub theme. Colors are the dataviz reference palette's
first two categorical slots (documented there as validated all-pairs, both modes) and its ink.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "img"

THEMES = {
    "light": {"surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781",
              "grid": "#e1e0d9", "axis": "#c3c2b7", "s1": "#2a78d6", "s2": "#eb6834"},
    "dark": {"surface": "#1a1a19", "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#898781",
             "grid": "#2c2c2a", "axis": "#383835", "s1": "#3987e5", "s2": "#d95926"},
}

# the accepted Phase 3 steps (105 dev questions), in order
JOURNEY = [
    ("phase3_e5_baseline", "E5\npage chunks"),
    ("phase3_e6_baseline", "E6\nanswer last"),
    ("phase3_e7_baseline", "E7\nLLM rerank"),
    ("phase3_e10_baseline", "E10\n50 candidates"),
    ("phase3_e11_baseline", "E11\nabstain rule"),
    ("phase3_e12_baseline", "E12\nfallback rule"),
    ("phase3_e15_baseline", "E15\ngpt-5.4-mini"),
    ("baseline", "E17\nrules declined"),
]
CORRECTNESS = "application.correctness_[geval].avg_score"
HIT5 = "retriever.hit_at_5.avg_score"

DEV_TEST = [   # (label, metric)
    ("hit@5", HIT5),
    ("doc hit@5", "retriever.doc_hit_at_5.avg_score"),
    ("faithfulness", "generator.faithfulness.avg_score"),
    ("answer rate", "pipeline.answer_rate.avg_score"),
    ("correctness", CORRECTNESS),
    ("numeric match", "application.numeric_match_stated.avg_score"),
]


def metrics(name):
    return json.loads((ROOT / "baselines" / f"{name}.json").read_text())["metrics"]


def frame(ax, t):
    ax.set_facecolor(t["surface"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(t["axis"])
    ax.tick_params(colors=t["muted"], labelcolor=t["ink2"], length=0)
    ax.grid(axis="y" if ax.name == "rectilinear" else "both", color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def journey(t, path):
    runs = [metrics(name) for name, _ in JOURNEY]
    x = list(range(len(runs)))
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=150, facecolor=t["surface"])
    frame(ax, t)
    for key, color, label in ((HIT5, t["s2"], "hit@5 (retrieval)"), (CORRECTNESS, t["s1"], "correctness")):
        ys = [m[key] for m in runs]
        ax.plot(x, ys, color=color, linewidth=2, marker="o", markersize=8,
                markeredgecolor=t["surface"], markeredgewidth=2, label=label, zorder=3)
        ax.annotate(f"{label}  {ys[-1]:.2f}", (x[-1], ys[-1]), xytext=(12, 0), textcoords="offset points",
                    va="center", color=t["ink"], fontsize=10)
        ax.annotate(f"{ys[0]:.2f}", (x[0], ys[0]), xytext=(-10, 0), textcoords="offset points",
                    va="center", ha="right", color=t["ink2"], fontsize=9)
    ax.set_xticks(x, [label for _, label in JOURNEY], fontsize=9)
    ax.set_xlim(-0.6, len(x) - 1 + 2.3)
    ax.set_ylim(0.4, 0.9)
    ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ax.legend(loc="upper left", frameon=False, labelcolor=t["ink2"], fontsize=9)
    ax.set_title("Accepted Phase 3 experiments, 105 dev questions", loc="left", color=t["ink"],
                 fontsize=12, pad=12)
    fig.tight_layout()
    fig.savefig(path, facecolor=t["surface"])
    plt.close(fig)


def dev_vs_test(t, path):
    dev, test = metrics("baseline"), metrics("phase3_test_final")
    labels = [label for label, _ in DEV_TEST]
    y = list(range(len(labels)))[::-1]
    h = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150, facecolor=t["surface"])
    frame(ax, t)
    ax.grid(axis="x", color=t["grid"], linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.barh([v + h / 2 + 0.02 for v in y], [dev[k] for _, k in DEV_TEST], height=h, color=t["s1"],
            label="dev, 105 questions (tuned on)")
    ax.barh([v - h / 2 - 0.02 for v in y], [test[k] for _, k in DEV_TEST], height=h, color=t["s2"],
            label="test, 45 questions (held out, run once)")
    ax.set_yticks(y, labels, fontsize=10)
    ax.set_xlim(0, 1)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_color(t["axis"])
    ax.spines["left"].set_visible(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False,
              labelcolor=t["ink2"], fontsize=9)
    fig.tight_layout()
    fig.savefig(path, facecolor=t["surface"])
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for mode, t in THEMES.items():
        journey(t, OUT / f"journey-{mode}.png")
        dev_vs_test(t, OUT / f"dev-vs-test-{mode}.png")
    print(f"wrote {sorted(p.name for p in OUT.glob('*.png'))}")


if __name__ == "__main__":
    main()
