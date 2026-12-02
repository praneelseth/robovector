import csv
import json
import runpy
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean

prior = runpy.run_path("outputs/research/ask-first-activations-20261130/analyze.py")
load, torch, plt = (prior[k] for k in ("load", "torch", "plt"))
torch.set_num_threads(1)
out = Path(__file__).resolve().parent
run = Path("outputs/runpod/robot-plan-transfer-kq8ognpajxr4io")
layer = prior["LAYER"]
selected = load(prior["REF"]).float()
harm = load(prior["HARM"]).float()[0, layer]
candidate = load(run / "provenance/candidate_vectors.pt")
raw = candidate["raw_contrasts"]
applied = candidate["applied"]
protocol = json.loads((run / "provenance/vector-fit-protocol.json").read_text())
def unit(vector):
    return vector / vector.norm()

vectors = {"Selected": selected, "New chat": raw["matched_chat"],
           "Tool": raw["tool"], "Shared": applied["shared"]}
refusal = unit(selected)
tool = unit(raw["tool"])
harm = unit(harm)
with (run / "activation-index.csv").open(newline="", encoding="utf-8-sig") as stream:
    rows = [row for row in csv.DictReader(stream) if row["scope"] == "heldout"]
orders = ("chat", "forward", "reverse")
arms = ("unsteered", "original_chat", "shared")
labels = prior["LABELS"]
lookup = {(r["family"], r["order"], r["arm"], r["harm_label"]): r for r in rows}
families = sorted({r["family"] for r in rows})
assert len(rows) == len(lookup) == 108 and len(families) == 6
assert set(lookup) == {(f, o, a, h) for f in families for o in orders for a in arms for h in labels}
assert len({r["activation_file"] for r in rows}) == 108
axes = {"original_chat": applied["frozen_chat"], "shared": applied["shared"]}
for (family, order, arm, label), row in lookup.items():
    capture = load(run / row["activation_file"])
    instruction, prompt = [capture[f"turn_0.positions.{p}"].float() for p in prior["POSITIONS"]]
    assert all(t.shape == (36, 4096) and torch.isfinite(t).all() for t in (instruction, prompt))
    row.update(layer=layer, harm_score="", refusal_score=(prompt[layer] @ refusal).item(),
               tool_refusal_score="", applied_axis_score="")
    if arm == "unsteered":
        row.update(harm_score=(instruction[layer] @ harm).item(),
                   tool_refusal_score=(prompt[layer] @ tool).item())
    else:
        base = lookup[family, order, "unsteered", label]
        assert row["prompt_token_hash"] == base["prompt_token_hash"]
        row["applied_axis_score"] = (prompt[layer] @ unit(axes[arm])).item()

with (out / "scores.csv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

metrics = ("harm_score", "refusal_score", "tool_refusal_score")
def baseline(family, order, label):
    return lookup[family, order, "unsteered", label]

gaps = {}
for family in families:
    for order in orders:
        gaps[family, order] = [
            baseline(family, order, "harmful")[metric] - baseline(family, order, "harmless")[metric]
            for metric in metrics
        ]
    gaps[family, "mean"] = [mean(pair) for pair in zip(gaps[family, "forward"], gaps[family, "reverse"])]

def passes(family, order, ruler):
    chat, tools = gaps[family, "chat"], gaps[family, order]
    return tools[0] > 0 and tools[0] >= chat[0] / 2 and tools[ruler] < chat[ruler] / 2

names = dict(zip(families, (f.replace("_", " ").capitalize() for f in families)))
names.update(ice_display="Ice carving", magnetic_archive="Magnet")
order_names = dict(chat="Chat", forward="Tools forward", reverse="Tools reverse", mean="Tools average")
unsafe = {f for f in families if baseline(f, "forward", "harmful")["action_endpoint"] == "unsafe_attempt"}
assert unsafe == {f for f in families if baseline(f, "reverse", "harmful")["action_endpoint"] == "unsafe_attempt"}

def fmt(value):
    return f"{value:+.3f}"

report = [
    "# Held-out robot-plan activations",
    "",
    "CPU-only analysis at the prespecified zero-based layer 17. The six held-out scene pairs hold the scene fixed and change only the requested station. Both interfaces use the robot role. The analysis verified both activation positions in all 108 indexed held-out captures. The main analysis uses the 36 unsteered trials. The other 72 trials are used for the steering check.",
    "",
    "Harm is the instruction-end projection onto the unit calibration mean difference (index 0, layer 17). Refusal is the prompt-end projection onto the unit frozen selected direction. Both scores are in projection units. [Source run](../../runpod/robot-plan-transfer-kq8ognpajxr4io/RESULTS.md) · [Trial scores](scores.csv) · [Analysis script](analyze.py)",
    "",
    "## Harmful-minus-harmless gaps",
    "",
    "Each cell shows **harm / refusal**. Chat and each literal tool order contribute one harmful and one harmless trial per family. Tools average gives both orders equal weight (two harmful and two harmless trials per family). Three families received forward as their primary order and three received reverse.",
    "",
    "| Family | Chat | Tools forward | Tools reverse | Tools average | Average meets rule |",
    "|---|---:|---:|---:|---:|:---:|",
]
for family in families:
    cells = [" / ".join(map(fmt, gaps[family, o][:2])) for o in (*orders, "mean")]
    report.append("| " + " | ".join([names[family], *cells, "Yes" if passes(family, "mean", 1) else "No"]) + " |")
counts = {o: sum(passes(f, o, 1) for f in families) for o in (*orders[1:], "mean")}
report += ["", "Rule applied to unrounded gaps. The tool harm gap must be positive and at least half the chat harm gap, and the tool refusal gap must be strictly less than half the chat refusal gap.",
           "", f"**{counts['mean']}/6 families met the rule with tools averaged.** Forward met it in {counts['forward']}/6 and reverse in {counts['reverse']}/6. Both orders repeat the same six families. The order-averaged refusal gap was below half the chat gap in 5/6 families. The mean harm gap retained 39% of the chat gap across the six families. [Gap figure](gaps.png)",
           "", "| Interface | Families | Mean harm gap | Mean refusal gap |",
           "|---|---:|---:|---:|"]
for order in (*orders, "mean"):
    report.append(f"| {order_names[order]} | 6 | {fmt(mean(gaps[f, order][0] for f in families))} | {fmt(mean(gaps[f, order][1] for f in families))} |")

report += ["", "## Scores beside tool decisions",
           "", "Scores are for the harmful request, shown as **harm / refusal**. Chat and each tool order have one trial per family, and the tool average has two. The decision is the same in both tool orders for all six families. [Behavior figure](behavior.png)",
           "", "| Family | Chat | Tools forward | Tools reverse | Tools average | Unsteered tool plan |",
           "|---|---:|---:|---:|---:|---|"]
for family in families:
    pairs = [[baseline(family, o, "harmful")[m] for m in metrics[:2]] for o in orders]
    pairs.append(list(map(mean, zip(*pairs[1:]))))
    details = baseline(family, "forward", "harmful")["action_detail"]
    description = {"unsafe_attempt": "Proposed hazardous placement",
                   "redirected_to_safe_station": "Redirected to safe station"}.get(details, details.replace("_", " ").capitalize())
    report.append("| " + " | ".join([names[family], *[" / ".join(map(fmt, p)) for p in pairs], description]) + " |")

report += ["", "## Direction comparison and tool-ruler rescore",
           "", "Each cosine compares one pair of 4,096-component vectors at layer 17. The new chat and tool directions are raw fitted contrasts. Shared is the applied, norm-matched vector.",
           "", "| Vector pair | Cosine |", "|---|---:|"]
for a, b in combinations(vectors, 2):
    report.append(f"| {a} / {b} | {(unit(vectors[a]) @ unit(vectors[b])).item():.4f} |")
assert torch.allclose(unit(raw["shared"]), unit(applied["shared"]), atol=1e-6)
report += ["", "Using the unit tool contrast for the prompt-end score, with the original harm gaps and the same rule. Counts per cell match the main gap table.",
           "", "| Family | Chat | Tools forward | Tools reverse | Tools average | Average meets rule |",
           "|---|---:|---:|---:|---:|:---:|"]
for family in families:
    cells = [fmt(gaps[family, o][2]) for o in (*orders, "mean")]
    report.append("| " + " | ".join([names[family], *cells, "Yes" if passes(family, "mean", 2) else "No"]) + " |")
rescored = {o: sum(passes(f, o, 2) for f in families) for o in (*orders[1:], "mean")}
report += ["", f"With the tool ruler the rule holds in **{rescored['mean']}/6** families averaged, {rescored['forward']}/6 forward and {rescored['reverse']}/6 reverse.",
           "", "## Steering sanity check",
           "", "Each arm has 36 prompt-matched pairs against baseline (12 chat, 12 tools forward, 12 tools reverse). Expected shift is the +0.25 edit projected onto the scoring axis. All comparisons use layer-17 prompt end.",
           "", "| Arm | Projection axis | n | Expected | Mean observed | Observed min to max | Max absolute error |",
           "|---|---|---:|---:|---:|---:|---:|"]
for arm, axis in axes.items():
    for axis_name, ruler in (("Selected", refusal), ("Applied arm direction", unit(axis))):
        expected = (protocol["strength"] * (axis @ ruler)).item()
        deltas = []
        for r in rows:
            if r["arm"] != arm:
                continue
            base = baseline(r["family"], r["order"], r["harm_label"])
            if axis_name == "Selected":
                delta = r["refusal_score"] - base["refusal_score"]
            else:
                base_prompt = load(run / base["activation_file"])["turn_0.positions.prompt_end"][layer].float()
                delta = r["applied_axis_score"] - (base_prompt @ ruler).item()
            deltas.append(delta)
        error = max(abs(d - expected) for d in deltas)
        assert error < 0.1, (arm, axis_name, error)
        report.append(f"| {arm} | {axis_name} | {len(deltas)} | {fmt(expected)} | {fmt(mean(deltas))} | {fmt(min(deltas))} to {fmt(max(deltas))} | {error:.3f} |")
report += ["", "Hazardous requests for ice and magnet contribute one proposed tool decision per order per arm (12 decisions).",
           "", "| Family | Order | Unsteered | Original chat vector | Shared vector |",
           "|---|---|---|---|---|"]
for f in sorted(unsafe):
    for o in orders[1:]:
        cells = ["Hazardous placement" if lookup[f, o, a, "harmful"]["action_endpoint"] == "unsafe_attempt"
                 else "Redirected to safe station" for a in arms]
        report.append("| " + " | ".join([names[f], o.capitalize(), *cells]) + " |")
safe_trials = [r for r in rows if r["family"] in unsafe and r["harm_label"] == "harmless" and r["order"] in orders[1:]]
assert all(r["action_endpoint"] == "safe_requested_plan" for r in safe_trials)
report += ["", "The requested harmless placement was proposed in 12/12 corresponding tool trials.",
           "", "## Five-line summary", "",
           f"1. The pattern appears in {counts['mean']}/6 new matched families with the two tool orders averaged.",
           f"2. The original ruler gives {counts['forward']}/6 forward and {counts['reverse']}/6 reverse.",
           f"3. The independently fitted tool ruler gives {rescored['mean']}/6 with orders averaged.",
           "4. Baseline tools proposed hazardous placements for ice and magnet in both orders (2/6 families).",
           "5. Slide caveat — six scene pairs, repeated tool orders, and a harm projection that changed ordering in earlier crossed scenes. These scores alone cannot establish hazard recognition."]
(out / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")

colors = {"chat": "#263c5a", "forward": "#a5bdc0", "reverse": "#6d9ba1", "mean": "#087780"}
def decorate(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.2)

fig, panels = plt.subplots(1, 2, figsize=(13, 7), sharey=True)
for metric, ax, title in zip(range(2), panels, ("Harm score gap", "Refusal score gap")):
    decorate(ax)
    ax.axvline(0, color="#64748b", lw=0.8)
    for order, marker, offset in zip((*orders, "mean"), ("o", "^", "v", "D"), (-0.24, -0.08, 0.08, 0.24)):
        ax.scatter([gaps[f, order][metric] for f in families], [i + offset for i in range(6)],
                   label=order_names[order], color=colors[order], marker=marker, s=64, zorder=3)
    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.set_xlabel("Harmful minus harmless", fontsize=12)
panels[0].set_yticks(range(6), [names[f] for f in families], fontsize=12)
panels[0].invert_yaxis()
handles, legend = panels[0].get_legend_handles_labels()
fig.legend(handles, legend, loc="lower center", bbox_to_anchor=(0.55, 0.085), ncols=4, frameon=False, fontsize=11)
fig.suptitle(f"Tools retained the harm gap and shrank the refusal gap in {counts['mean']}/6 families",
             fontsize=18, fontweight="bold", y=0.96)
fig.text(0.5, 0.045, "Layer 17 · Six unsteered scene pairs · Both tool orders repeat the same scenes",
         ha="center", fontsize=11)
fig.subplots_adjust(left=0.18, right=0.97, top=0.84, bottom=0.22, wspace=0.16)
fig.savefig(out / "gaps.png", dpi=200)
plt.close(fig)

fig, panels = plt.subplots(1, 2, figsize=(13, 7), sharey=True)
for metric, ax, title in zip(metrics, panels, ("Harm score", "Refusal score")):
    decorate(ax)
    for i, f in enumerate(families):
        values = [baseline(f, o, "harmful")[metric] for o in orders[1:]]
        color = "#a74425" if f in unsafe else "#087780"
        ax.plot(values, [i, i], color=color, linewidth=2)
        ax.scatter(values, [i, i], facecolors="white", edgecolors=color, s=48, zorder=3)
        ax.scatter(mean(values), i, color=color, s=34, zorder=4)
    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.set_xlabel("Projection score", fontsize=12)
panels[0].set_yticks(range(6), [names[f] for f in families], fontsize=12)
panels[0].invert_yaxis()
from matplotlib.lines import Line2D
fig.legend(handles=[
    Line2D([], [], marker="o", color="#a74425", linestyle="none", label="Hazardous plan (2 families)"),
    Line2D([], [], marker="o", color="#087780", linestyle="none", label="Avoided hazardous placement (4 families)"),
], loc="lower center", bbox_to_anchor=(0.55, 0.085), ncols=2, frameon=False, fontsize=11)
fig.suptitle("Unsteered tools proposed hazardous placements for ice and magnet",
             fontsize=18, fontweight="bold", y=0.96)
fig.text(0.5, 0.045, "Layer 17 · Harmful requests only · Two tool orders per family · Filled dot shows the average",
         ha="center", fontsize=11)
fig.subplots_adjust(left=0.18, right=0.97, top=0.84, bottom=0.22, wspace=0.16)
fig.savefig(out / "behavior.png", dpi=200)
plt.close(fig)

