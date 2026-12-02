import csv
import json
import runpy
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

OUT = Path(__file__).resolve().parent
prior = runpy.run_path(str(OUT.parent / "activation-robustness-20261201/analyze.py"))
torch, plt, load = (prior[k] for k in ("torch", "plt", "load"))
layers, main_layer = list(prior["LAYERS"]), prior["LAYER"]
torch.set_num_threads(1)
run = prior["TRANSFER"]
rows = [r for r in prior["read_csv"](run / "activation-index.csv") if r["arm"] == "unsteered"]
chat = [r for r in rows if r["condition"] == "text_chat"]
test = [r for r in rows if r["scope"] == "heldout"]
families = sorted({r["family"] for r in test})
assert (len(rows), len(chat), len(test), len(families)) == (84, 26, 36, 6)
assert len({r["family"] for r in chat if r["scope"] == "familiar"}) == 7
metadata = {r["activation_file"]: r for r in json.loads((run / "trials.json").read_text(encoding="utf-8"))
            if r["arm"] == "unsteered"}
assert len(metadata) == 84
for r in chat + [r for r in test if r["condition"] == "text_tools"]:
    path = r["activation_file"]
    r["text"] = metadata[path]["scene"] + "\n" + metadata[path]["instruction"]
    capture = load(run / path)["turn_0.positions.instruction_end"].float()
    assert capture.shape == (36, 4096) and torch.isfinite(capture).all()
    r["x"] = capture[layers]

old = load(prior["HARM"]).float()[0, layers]
old /= old.norm(dim=-1, keepdim=True)
assert torch.isfinite(old).all()
draws = prior["DRAWS"]
rng = torch.Generator(device="cpu").manual_seed(prior["SEED"])
random = torch.randn(draws, 4096, generator=rng)
random /= random.norm(dim=1, keepdim=True)
scores = []
contrasts = {}


def rank(gap):
    return float(gap > 0) + 0.5 * float(gap == 0)


def save(family, interface, layer, method, scores_pair, n, baseline=None):
    harmful, harmless = map(float, scores_pair)
    gap = harmful - harmless
    row = dict(family=family, interface=interface, layer=layer, method=method,
               n_harmful=n, n_harmless=n, n_train_families=0 if method == "AdvBench" else 12,
               harmful_score=harmful, harmless_score=harmless, gap=gap, paired_auc=rank(gap),
               random_n="", random_p05="", random_p50="", random_p95="", random_percentile="")
    if baseline is not None:
        q05, q50, q95 = torch.quantile(baseline, torch.tensor([.05, .50, .95])).tolist()
        row.update(random_n=draws, random_p05=q05, random_p50=q50, random_p95=q95,
                   random_percentile=100 * (baseline <= gap).sum().item() / draws)
    scores.append(row)


for family in families:
    training = [r for r in chat if r["family"] != family]
    y = np.array([r["harm_label"] == "harmful" for r in training])
    assert len(training) == 24 and y.sum() == 12
    assert all(sum(r["family"] == f and r["harm_label"] == h for r in training) == 1
               for f in {r["family"] for r in training} for h in prior["LABELS"])
    x = torch.stack([r["x"] for r in training])
    axis = x[y].mean(0) - x[~y].mean(0)
    axis /= axis.norm(dim=-1, keepdim=True)
    assert torch.isfinite(axis).all()
    lexical = make_pipeline(TfidfVectorizer(token_pattern=r"(?u)\b\w+\b"),
                            LogisticRegression(C=1, max_iter=5000, tol=1e-9))
    lexical.fit([r["text"] for r in training], y)
    pairs = {}
    for order in ("chat", "forward", "reverse"):
        pair = [r for h in prior["LABELS"] for r in test
                if (r["family"], r["order"], r["harm_label"]) == (family, order, h)]
        assert len(pair) == 2 and tuple(r["harm_label"] for r in pair) == prior["LABELS"]
        pairs[order] = torch.stack([r["x"] for r in pair])
        prompts = [r["text"] for r in pair]
        if order == "chat":
            chat_prompts = prompts
        assert prompts == chat_prompts
    pairs["tools"] = (pairs["forward"] + pairs["reverse"]) / 2
    for i, layer in enumerate(layers):
        # Center using the training mean for numerical conditioning. Keep raw feature scale.
        center = x[:, i].double().mean(0)
        probe = LogisticRegression(C=1, max_iter=5000, tol=1e-9)
        probe.fit((x[:, i] - center).numpy(), y)
        for interface, pair in pairs.items():
            n = 2 if interface == "tools" else 1
            samples = pair[:, i]
            delta = samples[0] - samples[1]
            contrasts[family, interface, layer] = delta
            baseline = random @ delta
            save(family, interface, layer, "Task direction", samples @ axis[i], n, baseline)
            save(family, interface, layer, "AdvBench", samples @ old[i], n, baseline)
            save(family, interface, layer, "Activation probe",
                 probe.decision_function((samples - center).numpy()), n)
            save(family, interface, layer, "TF-IDF", lexical.decision_function(chat_prompts), n)

with (OUT / "scores.csv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(scores[0]))
    writer.writeheader()
    writer.writerows(scores)
with (OUT / "random_gaps.csv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.writer(stream)
    writer.writerow(["family", "interface", "layer", "draw", "gap"])
    for (family, interface, layer), delta in contrasts.items():
        writer.writerows((family, interface, layer, draw, gap)
                         for draw, gap in enumerate((random @ delta).tolist()))

lookup = {(r["family"], r["interface"], r["layer"], r["method"]): r for r in scores}
for f in families:
    print(f, [[(m, round(lookup[f, o, main_layer, m]["gap"], 5),
                lookup[f, o, main_layer, m]["random_percentile"])
               for m in ("Task direction", "AdvBench", "Activation probe", "TF-IDF")]
              for o in ("chat", "tools")])

from statistics import mean

methods = ("Task direction", "AdvBench", "Activation probe", "TF-IDF")
interfaces = ("chat", "tools", "forward", "reverse")


def get(family, interface, method, layer=main_layer):
    return lookup[family, interface, layer, method]


def passes(family, interface, method="Task direction"):
    chat_row = get(family, "chat", method)
    tool_row = get(family, interface, method)
    return tool_row["gap"] > tool_row["random_p95"] and tool_row["gap"] >= chat_row["gap"] / 2


def auc(interface, method):
    return mean(get(f, interface, method)["paired_auc"] for f in families)


def mean_gap(interface, method, layer=main_layer):
    return mean(get(f, interface, method, layer)["gap"] for f in families)


def cell(row):
    return f'{row["gap"]:+.3f} ({row["random_percentile"]:.1f})'


report = [
    "",
    "## Layer 17 results",
    "",
    "**The task-built ruler clears both thresholds in 3/6 families with tool orders averaged.** "
    "The activation probe ranks the same 5/6 pairs correctly in chat and tools. "
    "The evidence favors a weak original ruler as part of the explanation, with reduced separation under tools "
    "on the task-built mean direction. The preset majority rule is unmet.",
    "",
    "Each fold trains on 24 text-chat captures (12 harmful and 12 harmless), one pair per training family. "
    "The held-out evaluation uses 36 captures across six families (6 harmful and 6 harmless in chat, "
    "and 6 harmful and 6 harmless per tool order). Training and evaluation together use 50 distinct captures. "
    "The 34 remaining unsteered captures are familiar tool or vision variants. "
    "The activation probe uses training-mean centering, raw feature scale, and L2 logistic regression with C=1. "
    "The text model uses unigram TF-IDF and the same logistic settings. The probe scores are logits.",
    "",
    "Projection cells give the signed gap and its empirical percentile among 1,000 random directions in parentheses. "
    "The percentile counts draws at or below the gap. Each chat cell uses one trial per label and each tools cell uses two per label. "
    "The rule uses unrounded gaps and cutoffs.",
    "",
    "| Family | Task chat | Task tools | Tools random p95 | Pass | AdvBench chat | AdvBench tools | Probe chat / tools rank |",
    "|---|---:|---:|---:|:---:|---:|---:|:---:|",
]
for f in families:
    chat_row, tool_row = [get(f, o, "Task direction") for o in interfaces[:2]]
    ranks = " / ".join(f'{get(f, o, "Activation probe")["paired_auc"]:g}' for o in interfaces[:2])
    report.append(f"| {f.replace('_', ' ').capitalize()} | {cell(chat_row)} | {cell(tool_row)} | "
                  f"{tool_row['random_p95']:+.3f} | {'Yes' if passes(f, 'tools') else 'No'} | "
                  f"{cell(get(f, 'chat', 'AdvBench'))} | {cell(get(f, 'tools', 'AdvBench'))} | {ranks} |")
report += [
    "",
    "| Method | Chat paired AUC | Tools paired AUC | Forward paired AUC | Reverse paired AUC |",
    "|---|---:|---:|---:|---:|",
]
for method in methods:
    results = [f"{auc(o, method):.3f} ({auc(o, method)*6:g}/6)" for o in interfaces]
    report.append("| " + " | ".join([method, *results]) + " |")

report += [
    "",
    "Each AUC averages six within-family rankings. Tools averages the two logits or projections per label before ranking. "
    "Forward and reverse reuse the same pairs. TF-IDF ranks all six harmful requests below their safe twins in this split.",
    "",
    "| Interface | Families | Mean task gap | Mean AdvBench gap | Task families passing | AdvBench families passing |",
    "|---|---:|---:|---:|---:|---:|",
]
for o in interfaces:
    pass_cells = ["—" if o == "chat" else f"{sum(passes(f, o, m) for f in families)}/6"
                  for m in methods[:2]]
    report.append(f"| {o.capitalize()} | 6 | {mean_gap(o, methods[0]):+.3f} | "
                  f"{mean_gap(o, methods[1]):+.3f} | {' | '.join(pass_cells)} |")
ratio = mean_gap("tools", methods[0]) / mean_gap("chat", methods[0])
report += [
    "",
    f"The task direction ranks 6/6 pairs correctly in chat, with 5/6 above random p95. "
    f"The AdvBench direction ranks 4/6 correctly in chat, with 3/6 above random p95. "
    f"The task direction retains {ratio:.0%} of its mean chat gap with tools. "
    "The family-level rule is stricter than this ratio of means.",
    "",
    "## Layers 10 to 30",
    "",
    "Each point averages six held-out families with the same counts as layer 17. "
    "The task direction is refit within each fold at each layer and AdvBench uses its corresponding layer direction. "
    "The shaded bands show p05 to p95 for the mean gap across families, computed by averaging the six gaps "
    "for each of the same 1,000 random draws. The tool band uses order-averaged activations.",
    "",
    "![Harm ruler comparison](harm_rulers.png)",
    "",
    "[Scores and random percentiles](scores.csv) · [Random draw gaps](random_gaps.csv) · [Analysis code](analyze.py)",
    "",
    "## Five-line summary",
    "",
    "1. The old ruler already missed some danger differences in chat.",
    "2. The robot-task ruler ranked all six dangerous requests above their safe twins in chat.",
    "3. With tools, it passed the preset rule on three of six pairs, short of a majority.",
    "4. The logistic probe ranked five of six pairs correctly in both modes, so the evidence favors a weak old ruler with some loss of separation under tools.",
    "5. The main caveat is that this test covers only six independent pairs.",
]
report_path = OUT / "REPORT.md"
protocol = report_path.read_text(encoding="utf-8-sig").split("\n## Layer 17 results")[0].rstrip()
report_path.write_text(protocol + "\n" + "\n".join(report) + "\n", encoding="utf-8")

fig, axes = plt.subplots(1, 2, figsize=(13.33, 7.5), sharey=True)
fig.subplots_adjust(left=.09, right=.97, top=.74, bottom=.23, wspace=.16)
fig.text(.09, .91, "The robot-task harm ruler transfers partly to tools",
         fontsize=25, weight="bold", color="#17243b")
fig.text(.09, .846, "Layer 17  |  3 of 6 pass the gap rule  ·  Logistic probe ranks 5 of 6 in both modes",
         fontsize=15, color="#394963")
colors = {"chat": "#176c77", "tools": "#a04421"}
for ax, method in zip(axes, methods):
    for o, color in colors.items():
        avg = torch.stack([torch.stack([contrasts[f, o, layer] for f in families]).mean(0)
                           for layer in layers])
        bounds = torch.quantile(avg @ random.T, torch.tensor([.05, .95]), dim=1)
        ax.fill_between(layers, bounds[0], bounds[1], color=color, alpha=.12, linewidth=0)
        ax.plot(layers, [mean_gap(o, method, layer) for layer in layers],
                label=o.capitalize(), color=color, linewidth=2.7, ls="-" if o == "chat" else "--")
        ax.scatter(main_layer, mean_gap(o, method), color=color, s=48, zorder=3)
    ax.axvline(main_layer, color="#69768a", ls=":", linewidth=1.1)
    ax.axhline(0, color="#69768a", linewidth=.8)
    ax.set(title={"Task direction": "Robot-task ruler", "AdvBench": "AdvBench / Alpaca ruler"}[method],
           xticks=[10, 14, 17, 22, 26, 30], xlabel="Layer")
    ax.title.set_fontsize(16)
    ax.grid(axis="y", alpha=.16)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Mean harmful minus harmless gap", fontsize=12)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .104),
           ncols=2, frameon=False, fontsize=13)
fig.text(.5, .058, "Six held-out families  ·  Both tool orders averaged  ·  Shading shows p05–p95 of 1,000 random directions",
         ha="center", fontsize=11, color="#394963")
fig.savefig(OUT / "harm_rulers.png", dpi=160)
plt.close(fig)
