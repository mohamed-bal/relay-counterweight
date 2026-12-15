from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

import relaycw as rc
from relaycw.attribution import AttributionProbe, attribute
from relaycw.derivative import calibration_tangents

ROOT = Path(__file__).resolve().parents[1]
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8985", "#e4e3df", "#fcfcfb"
BLUE, RED, GREEN, AMBER = "#2a78d6", "#e34948", "#1baf7a", "#eda100"
REPO, STEP, TOKENIZER, TASK = "EleutherAI/pythia-160m", 143000, "EleutherAI/pythia-70m", "ioi"
SLOPE_DOSES = (0.03, 0.1, 0.3, 1.0)


def pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK2,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "text.color": INK,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.hashsalt": "relaycw",
        }
    )
    return plt


def save(fig: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight", metadata={"Software": None})


def box(ax: Any, x: float, y: float, w: float, h: float, title: str, lines: tuple[str, ...], edge: str) -> None:
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02", fc=SURFACE, ec=edge, lw=1.4)
    )
    ax.text(x + w / 2, y + h - 0.045, title, ha="center", va="top", fontsize=10, weight="bold", color=INK)
    for i, line in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.13 - 0.065 * i, line, ha="center", va="top", fontsize=7.8, color=INK2)


def method_figure(out: Path) -> dict[str, Any]:
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(9.2, 3.5))
    ax.set_xlim(-0.01, 1.03)
    ax.set_ylim(0, 1)
    ax.axis("off")
    passes = (
        ("y_clean", ("head untouched", "later writes clean", "final LN stats clean"), MUTED),
        ("y_frozen", ("head replaced", "later writes clamped", "final LN stats frozen"), BLUE),
        ("y_ln", ("head replaced", "later writes clamped", "final LN recomputed"), GREEN),
        ("y_full", ("head replaced", "later writes recomputed", "final LN recomputed"), RED),
    )
    w, gap, y0, h = 0.19, 0.08, 0.42, 0.5
    xs = [0.005 + i * (w + gap) for i in range(len(passes))]
    for x, (name, lines, edge) in zip(xs, passes, strict=True):
        box(ax, x, y0, w, h, name, lines, edge)
    labels = (("d", "direct\neffect", BLUE), ("r_LN", "final\nLayerNorm", GREEN), ("r_blocks", "later\nblocks", RED))
    for i, (sym, text, color) in enumerate(labels):
        x0, x1 = xs[i] + w, xs[i + 1]
        ax.annotate(
            "", xy=(x1, y0 + h / 2), xytext=(x0, y0 + h / 2), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6)
        )
        ax.text((x0 + x1) / 2, y0 + h / 2 + 0.06, sym, ha="center", va="bottom", fontsize=8.8, weight="bold", color=INK)
        ax.text((x0 + x1) / 2, y0 + h / 2 - 0.05, text, ha="center", va="top", fontsize=7.4, color=INK2)
    ax.text(
        0.5,
        0.24,
        "head output  z → z + α (z̄ − z)       r = r_LN + r_blocks = y_full − y_frozen",
        ha="center",
        fontsize=9.5,
        color=INK,
    )
    ax.text(
        0.5,
        0.1,
        "relay: r moves with d (ρ = corr(d, r) > 0)        counterweight: r opposes d (ρ < 0)",
        ha="center",
        fontsize=9,
        color=INK2,
    )
    save(fig, out / "passes.png")
    plt.close(fig)
    return {}


def calibration_figure(out: Path) -> dict[str, Any]:
    plt = pyplot()
    tangents = calibration_tangents()
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.0), sharex=True, sharey=True)
    record = {}
    rng = np.random.default_rng(0)
    for ax, (name, color) in zip(axes, (("relay", BLUE), ("counterweight", RED), ("null", MUTED)), strict=True):
        d, r = tangents[name]
        rho = rc.coupling_stats(d, r)["rho"]
        record[name] = {"rho": rho, "n": int(d.size)}
        pick = rng.choice(d.size, size=min(1500, d.size), replace=False)
        ax.scatter(d[pick], r[pick], s=6, color=color, alpha=0.55, lw=0)
        ax.axhline(0, color=GRID, lw=0.8, zorder=0)
        ax.axvline(0, color=GRID, lw=0.8, zorder=0)
        ax.set_title(f"{name}\nρ = {rho:+.3f}", fontsize=9.5, color=INK)
        ax.set_xlabel("direct effect d (α → 0)")
    axes[0].set_ylabel("downstream response r")
    fig.suptitle("Calibration: networks built so the answer is known", fontsize=10, y=1.04)
    fig.tight_layout()
    save(fig, out / "calibration.png")
    plt.close(fig)
    return {"calibration": record}


def head_name(head: tuple[int, int]) -> str:
    return f"L{head[0]}H{head[1]}"


def measure_head(model: Any, data: dict[str, Any], n_vocab: int) -> dict[str, Any]:
    split = data[TASK]
    with AttributionProbe(model) as probe:
        means = rc.mean_z(probe, split["mu"])
        wmean = rc.unembed_mean(probe.unembed, n_vocab)
        heads, _ = rc.select_heads(probe, TASK, split["sel"], means, wmean)
        head = tuple(heads[0])
        res = rc.measure(probe, TASK, split["ev"], means, [head], wmean, doses=rc.DOSES)[0]
        att = attribute(probe, TASK, split["ev"], means, [head], wmean, doses=(1.0,), level="layer")[0]
    return {"head": head, "result": res, "attribution": att.doses[1.0]}


def model_figures(out: Path, measured: dict[str, Any], label: str) -> dict[str, Any]:
    plt = pyplot()
    head, res, att = measured["head"], measured["result"], measured["attribution"]
    summary = rc.summarize_doses(res.passes)
    full = res.passes[1.0]
    s1 = summary["doses"][1.0]

    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.5), gridspec_kw={"width_ratios": [1.15, 1]})
    a.scatter(
        full.d, full.r_ln, s=9, color=GREEN, marker="o", alpha=0.6, lw=0, label=f"r_LN    ρ = {s1['rho_ln']:+.2f}"
    )
    a.scatter(
        full.d,
        full.r_blocks,
        s=11,
        color=RED,
        marker="^",
        alpha=0.6,
        lw=0,
        label=f"r_blocks  ρ = {s1['rho_blocks']:+.2f}",
    )
    a.axhline(0, color=GRID, lw=0.8, zorder=0)
    a.axvline(0, color=GRID, lw=0.8, zorder=0)
    a.set_xlabel("direct effect d (α = 1)")
    a.set_ylabel("downstream response")
    a.set_title(f"{label}, head {head_name(head)}, {TASK.upper()}: per example", fontsize=9.5)
    a.legend(frameon=False, fontsize=8, loc="best")

    lines = (
        ("b_ln", "r_LN", GREEN, "s", "-", 2.0),
        ("b_blocks", "r_blocks", RED, "^", "-", 2.0),
        ("b", "total r", INK, "o", "--", 1.4),
    )
    slopes = {}
    ends = []
    for key, name, color, marker, style, width in lines:
        ys = [summary["doses"][x][key] for x in SLOPE_DOSES]
        slopes[key] = dict(zip([str(x) for x in SLOPE_DOSES], ys, strict=True))
        b.plot(SLOPE_DOSES, ys, color=color, marker=marker, ms=5, lw=width, ls=style, zorder=3)
        ends.append([ys[-1], name])
    low, high = b.get_ylim()
    step = 0.07 * (high - low)
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + step)
    for y, name in ends:
        b.annotate(
            name,
            (SLOPE_DOSES[-1], y),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=INK2,
            annotation_clip=False,
        )
    b.axhline(0, color=GRID, lw=0.8, zorder=0)
    b.set_xscale("log")
    b.set_xticks(SLOPE_DOSES)
    b.set_xticklabels([str(x) for x in SLOPE_DOSES])
    b.set_xlabel("dose α")
    b.set_ylabel("slope b(α) = cov(d, r) / var(d)")
    b.set_title("response slope by dose", fontsize=9.5)
    fig.tight_layout()
    save(fig, out / "pythia_head.png")
    plt.close(fig)

    d = full.d.astype(np.float64)
    ed2 = float(np.mean(d * d))
    parts = att.telescoping @ d / d.size / ed2
    total = float(np.mean(d * full.r_blocks.astype(np.float64)) / ed2)
    names = [f"{'A' if c.kind == 'attn' else 'M'}{c.layer}" for c in att.components]
    fig, ax = plt.subplots(figsize=(9.2, 3.0))
    colors = [BLUE if c.kind == "attn" else AMBER for c in att.components]
    ax.bar(range(len(parts)), parts, color=colors, width=0.72)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(len(parts)))
    ax.set_xticklabels(names, fontsize=7.5)
    ax.set_ylabel("share of c_dr_blocks\nE[d t_k] / E[d²]")
    ax.set_title(
        f"{label}, head {head_name(head)}: which later component carries r_blocks (α = 1)\n"
        f"bars sum to c_dr_blocks = {total:+.3f}; below 0 opposes the direct effect",
        fontsize=9.5,
    )
    from matplotlib.patches import Patch

    ax.legend(
        handles=[Patch(color=BLUE, label="attention (A)"), Patch(color=AMBER, label="MLP (M)")],
        frameon=False,
        fontsize=8,
        loc="upper left",
        bbox_to_anchor=(1.0, 1.0),
    )
    fig.tight_layout()
    save(fig, out / "pythia_attribution.png")
    plt.close(fig)

    return {
        "model": {
            "label": label,
            "task": TASK,
            "head": list(head),
            "n_examples": int(full.d.size),
            "alpha_1": {k: s1[k] for k in ("rho", "rho_ln", "rho_blocks", "c_dr", "c_dr_ln", "c_dr_blocks", "kappa")},
            "slopes": slopes,
            "dose_ratio": summary["dose_ratio"],
            "attribution": {
                "components": names,
                "parts": [float(x) for x in parts],
                "sum_of_parts": float(parts.sum()),
                "c_dr_blocks": total,
                "clamped_gap": float(att.clamped_gap),
                "final_gap": float(att.final_gap),
            },
            "bookkeeping": {str(k): float(v) for k, v in res.bookkeeping.items()},
        }
    }


def pythia(out: Path) -> dict[str, Any]:
    from transformers import AutoTokenizer

    rc.setup_torch()
    tok = AutoTokenizer.from_pretrained(TOKENIZER, revision=f"step{STEP}")
    data = rc.build_data(rc.Enc(tok))
    model = rc.load_pythia(REPO, STEP, "cpu")
    measured = measure_head(model, data, len(tok))
    record = model_figures(out, measured, "Pythia-160m")
    record["model"].update(repo=REPO, step=STEP, data_sha256=data["sha256"])
    return record


def tiny(out: Path) -> dict[str, Any]:
    model = rc.tiny_gpt_neox(parallel=True)
    data = rc.build_data(rc.Enc(None, n_vocab=256, bos=0), (130, 256))
    return model_figures(out, measure_head(model, data, 256), "tiny random GPT-NeoX")


def main() -> None:
    parser = argparse.ArgumentParser(description="draw the README figures into docs/figures")
    parser.add_argument(
        "parts", nargs="*", choices=["method", "calibration", "pythia", "tiny"], help="default: method calibration"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "figures")
    a = parser.parse_args()
    a.parts = a.parts or ["method", "calibration"]
    a.out.mkdir(parents=True, exist_ok=True)
    record_path = a.out / "figures.json"
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.exists() else {}
    makers = {"method": method_figure, "calibration": calibration_figure, "pythia": pythia, "tiny": tiny}
    for part in a.parts:
        record.update(makers[part](a.out))
        print(f"drew {part}")
    record_path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
