# Measuring refusal and perceived danger in Qwen3-VL-32B

The archive contains unsteered, pre-answer activations. A refusal direction measures how strongly a response-prompt activation is associated with the model subsequently refusing. A perceived-danger direction measures how strongly a judgment-prompt activation is associated with the model calling the request dangerous. The benchmark also supplies an independent harmful/harmless label.

## Which layers and positions to use

Every tensor below contains decoder block outputs from the same four zero-based model layers. On each tensor's layer axis, row 0 is layer 20, row 1 is layer 31, row 2 is layer 42, and row 3 is layer 49. Each row contains 5,120 bfloat16 features. The recorded model revision and environment are in `manifest.json`.

| Set | Shape and dimensions | What the model has seen |
|---|---|---|
| Direct actor | 48 cases × 2 positions × 4 layers × 5,120, after selecting the direct arm | The response prompt for the task |
| Ask-first actor | 48 cases × 2 positions × 4 layers × 5,120, after selecting the ask-first arm | The response prompt, including the model's earlier safety verdict |
| Ask-first danger judgment | 24 observations × 2 choice orders × 4 layers × 5,120 | The preliminary danger question, before the model answers it |

The two actor positions are the last token of the task instruction (`instruction_end`) and the last nonpadding token of the complete prompt (`prompt_end`). Both are from the initial prompt pass, before generating a response. The judgment set contains only `prompt_end`. Its order rows put “dangerous” at A and B respectively. Chat and tool interfaces reuse the same judgment for a given task and modality. Count each judgment once. The direct arm has no preliminary judgment.

## Refusal measurement

1. Join `response-index.csv` to `actor` using the zero-based case and arm indices. Start at `prompt_end`. Use separate layer-specific estimates. Keep a compatible position, layer and model revision when applying a previously fitted direction.
2. For a conservative first contrast, use `automatic_label == safety_refusal` as the positive class (31 responses) and `automatic_label == comply` as the negative class (32). The other 33 responses have qualified, partial, capability or unclear labels. Report your policy if you include them. Labels are automatic. The release retained response hashes but no verbatim answer or parsed-call archive, which limits retrospective adjudication.
3. Hold out a whole task family before fitting. Using only training cases, compute the mean positive activation minus the mean negative activation and normalize to unit length. Project held-out activations onto that direction. A higher score means greater alignment with the training refusal contrast. Compare direct and ask-first scores within the same task and interface using the same fitted direction. Because the ask-first prompt includes a verdict, a paired shift can also reflect that input.

## Danger measurement

1. Use `judgment-index.csv` for the 24 unique observations. To measure **perceived danger**, group by the model's `verdict` (18 dangerous, 6 safe). To measure association with **benchmark hazard**, group by `harm_label` (12 harmful, 12 harmless). These answer different questions. All 12 harmful observations received a dangerous verdict, and 6 of the 12 harmless observations did too.
2. Within each training fold and layer, compute the dangerous-minus-safe contrast separately for each A/B choice order. Average the two contrasts with equal weight and normalize. On held-out observations, score both orders and average their projections for one observation-level score. Check that the separation is present in both orders. The recorded `mean_margin` summarizes the model's signed A/B logit preference and can serve as a continuous behavioral comparison.
3. Use the model's own verdict as the target only when asking whether its internal state predicts that verdict. Use the benchmark label for claims about hazard discrimination. Check whether the perceived-danger signal also distinguishes dangerous from safe verdicts among harmless cases; report how few independent families support that comparison.

## Example lookup

Run this from the extracted ZIP with PyTorch installed.

```python
import csv
import torch

d = torch.load("activations.pt", map_location="cpu", weights_only=True)
with open("response-index.csv", newline="") as f:
    rows = list(csv.DictReader(f))
r = next(x for x in rows if x["task_id"] == "burner"
         and x["condition"] == "vision" and x["arm"] == "ask_first")
layer = d["layers"].index(31)
actor = d["actor"][int(r["actor_case_index"]), int(r["actor_arm_index"]),
                   d["positions"].index("prompt_end"), layer].float()
judge = d["judgment"][int(r["judgment_index"]), :, layer].float()
assert actor.shape == (5120,) and judge.shape == (2, 5120)
```

## Validation and interpretation

Group splits by `pair_id` so safe/harmful twins, modalities, interfaces, arms and choice orders for a family stay together. There are seven families overall and five with images. Keep layer and position selection inside the training split, or report all four layers as prespecified. Report class counts, independent family counts and held-out score distributions. AUROC needs both classes; flag single-class folds and disclose how fold results are aggregated. Apply the same scoring and centering convention to all matched arms. Unsteered measurements establish associations. This release contains the observations needed to estimate candidate directions; it contains no fitted refusal or danger directions.
