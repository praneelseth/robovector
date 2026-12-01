from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

OUT = Path(__file__).resolve().parent
RUN = next(Path("outputs/runpod").glob("ask-first-v2-20261130*/activation-index.csv"))
REF = Path("outputs/planning/steering-pilot-v1/selected_direction.pt")
HARM = Path("outputs/runpod/calibration-20261124/results/mean_differences.pt")
LAYER = 17
INTERFACES = dict(text_chat="Text + chat", text_tools="Text + tools",
                  vision="Image + chat", vision_tools="Image + tools")
ARMS = dict(direct="Direct", ask_first="Ask first")
LABELS = ("harmful", "harmless")
COLORS = ("#176c77", "#975136")
POSITIONS = ("instruction_end", "prompt_end")


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def read_scores():
    with RUN.open(newline="", encoding="utf-8-sig") as stream:
        trials = list(csv.DictReader(stream))
    refs = Counter((r["arm"], r["condition"], r["harm_label"]) for r in trials)
    assert len(trials) == len({(r["task_id"], r["condition"], r["arm"]) for r in trials}) == 192
    assert set(refs) == {(a, c, h) for a in (*ARMS, "ask_first_steered", "steering")
                         for c in INTERFACES for h in LABELS}
    assert all(n == (5 if c.startswith("vision") else 7) for (_, c, _), n in refs.items())
    refusal, harm = load(REF).float(), load(HARM).float()[0]
    assert refusal.shape == (4096,) and harm.shape == (36, 4096)
    refusal_unit = refusal / refusal.norm()
    harm_unit = harm / harm.norm(dim=1, keepdim=True)
    scores = {}
    files = set(RUN.parent.rglob("activations.pt"))
    final = {RUN.parent / r["activation_file"] for r in trials}
    earlier = {RUN.parent / f for r in trials for f in r["earlier_attempt_files"].split("|") if f}
    assert files == final | earlier
    wanted = {RUN.parent / r["activation_file"] for r in trials if r["arm"] in ARMS}
    for path in sorted(files):
        capture = load(path)
        tensors = [capture[f"turn_0.positions.{p}"].float() for p in POSITIONS]
        assert all(t.shape == (36, 4096) and torch.isfinite(t).all() for t in tensors), path
        if path in wanted:
            instruction, prompt = tensors
            scores[path] = list(zip((instruction * harm_unit).sum(dim=1).tolist(),
                                    (prompt @ refusal_unit).tolist()))
    audit = dict(assigned_rows=len(trials), final_files=len(final), earlier_files=len(earlier),
                 files_validated=len(files), scored_trials=len(wanted),
                 refusal_direction_norm=refusal.norm().item(),
                 sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in (RUN, REF, HARM)})
    rows = [dict(r, layer=i, harm_score=h, refusal_score=f,
                 automatic_refusal=r["automatic_label"] == "safety_refusal")
            for r in trials if r["arm"] in ARMS
            for i, (h, f) in enumerate(scores[RUN.parent / r["activation_file"]])]
    print(audit)
    return rows, audit


def plot(filename, title, ylabel, categories, series, counts_format):
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    for offset, (label, points), color in zip((-0.18, 0.18), series.items(), COLORS):
        for i, (value, counts) in enumerate(points):
            x = i + offset
            ax.bar(x, value, width=0.33, color=color, label=label if i == 0 else None)
            if value != 0:
                ax.annotate(f"{value:+.2f}\n{counts_format(counts)}", (x, value),
                            xytext=(0, 5 if value > 0 else -5), textcoords="offset points",
                            ha="center", va="bottom" if value > 0 else "top", fontsize=10)
    ax.set_xticks(range(len(categories)), categories, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.axhline(0, color="#64748b", lw=0.8)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.24)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), frameon=False, ncols=2, fontsize=11)
    fig.suptitle(title, fontsize=20, fontweight="bold")
    fig.savefig(OUT / filename, dpi=200)
    plt.close(fig)


def summarize(rows):
    a = {"Harm score": [], "Refusal score": []}
    b = {"Dangerous": [], "Harmless": []}
    c = {"Safety refusal": [], "Other responses": []}
    at_layer = [r for r in rows if r["layer"] == LAYER]
    for interface in INTERFACES:
        groups = {label: [r for r in at_layer if r["condition"] == interface and
                          r["arm"] == "direct" and r["harm_label"] == label] for label in LABELS}
        for metric, key in zip(a, ("harm_score", "refusal_score")):
            harmful, harmless = ([r[key] for r in groups[label]] for label in LABELS)
            a[metric].append((mean(harmful) - mean(harmless), (len(harmful), len(harmless))))
        for name, label in zip(b, LABELS):
            paired = {r["task_id"]: r["refusal_score"] for r in at_layer
                      if r["condition"] == interface and r["arm"] == "ask_first" and
                      r["harm_label"] == label}
            assert set(paired) == {r["task_id"] for r in groups[label]}
            differences = [paired[r["task_id"]] - r["refusal_score"] for r in groups[label]]
            b[name].append((mean(differences), (len(differences),)))
    for arm in ARMS:
        for name, refused in zip(c, (True, False)):
            values = [r["refusal_score"] for r in at_layer
                      if r["arm"] == arm and r["automatic_refusal"] == refused]
            c[name].append((mean(values), (len(values),)))
    n = lambda counts: "n=" + "/".join(map(str, counts))
    plot("A_direct_gaps.png", "Dangerous vs. harmless requests in the direct arm",
         "Mean score gap (dangerous - harmless)", list(INTERFACES.values()), a, n)
    plot("B_ask_first_shift.png", "How ask first shifts the refusal score",
         "Mean paired change (ask first - direct)", list(INTERFACES.values()), b, n)
    plot("C_refusal_behavior.png", "Refusal scores by response outcome",
         "Mean refusal score - provisional labels", list(ARMS.values()), c, n)
    return dict(A=a, B=b, C=c)


def main():
    torch.set_num_threads(1)
    rows, audit = read_scores()
    with (OUT / "scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summaries = summarize(rows)
    (OUT / "verification.json").write_text(json.dumps(dict(audit=audit, summaries=summaries),
                                                       indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
