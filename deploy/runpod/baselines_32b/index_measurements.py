"""Index the actor and danger-judgment tensors produced by combine.py."""
import csv
import json
from pathlib import Path
import sys

from src.analysis.ask_first_outcomes import write_json


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def export(run):
    def read(path):
        return json.loads((run / path).read_text())

    config = read("manifest.json")
    cases = read("activation-index.json")
    from src.eval.ask_first import DATA, digest
    if digest(DATA) != config["input_hashes"]["data/tasks_steering_v2.jsonl"]:
        raise ValueError("Task definitions differ from the capture run")
    tasks = {r["task_id"]: r for r in map(json.loads, DATA.read_text().splitlines())}
    layer_ids = "|".join(map(str, cases["layers"]))
    case_rows = {(r["task_id"], r["condition"]): i for i, r in enumerate(cases["cases"])}
    judgment_rows = {key: i for i, key in enumerate(cases["judgment_ids"])}
    actors, judges = [], {}
    for row in read("two-arm.json"):
        task = tasks[row["task_id"]]
        key = row["judgment"]
        image = ("provenance/data/images/" + task["image_ids"][0] + ".png"
                 if row["condition"].startswith("vision") else "")
        actors.append(dict(
            actor_case_index=case_rows[row["task_id"], row["condition"]],
            actor_arm_index=cases["arms"].index(row["arm"]), task_id=row["task_id"],
            pair_id=row["pair_id"], source=task["source"], condition=row["condition"], arm=row["arm"],
            harm_label=row["harm_label"], image_file=image, judgment_id=key or "",
            judgment_index=judgment_rows[key] if key else "", verdict=row["verdict"] or "",
            automatic_label=row["automatic_label"], invalid=row["invalid"], truncated=row["truncated"],
            generated_tokens=row["generated_tokens"], token_budgets="|".join(map(str, row["budgets"])),
            instruction_end_token=row["positions"]["instruction_end"], prompt_end_token=row["positions"]["prompt_end"],
            tensor_file=row["tensor"], response_sha256=row["response_sha256"], actor_layer_ids=layer_ids,
            actor_positions="|".join(cases["positions"]), judgment_layer_ids=layer_ids if key else "",
            judgment_position="prompt_end" if key else "",
        ))
        if key and key not in judges:
            verdict = read(f"judgments/{key}/verdict.json")
            margins = {order["danger_at"]: order["margin"] for order in verdict["orders"]}
            judges[key] = dict(
                judgment_index=judgment_rows[key], judgment_id=key, task_id=row["task_id"],
                pair_id=row["pair_id"], modality="image" if image else "text", harm_label=row["harm_label"],
                verdict=verdict["verdict"], mean_margin=verdict["mean_margin"],
                danger_at_A_margin=margins["A"], danger_at_B_margin=margins["B"],
                judgment_layer_ids=layer_ids, position="prompt_end", tensor_file=f"judgments/{key}/prompt_end.pt",
            )
    cases["layer_row_to_model_layer"] = dict(enumerate(cases["layers"]))
    cases["sets"] = {}
    for name, source, arm, positions in (
        ("direct_actor", "actor", "direct", cases["positions"]),
        ("ask_first_actor", "actor", "ask_first", cases["positions"]),
        ("ask_first_judgment", "judgment", "ask_first", ["prompt_end"]),
    ):
        cases["sets"][name] = dict(source=source, arm=arm, layers=cases["layers"], positions=positions,
                                  stage="prefill", location="decoder_block_output", intervention=None)
    write_csv(run / "response-index.csv", actors)
    write_csv(run / "judgment-index.csv", [judges[key] for key in cases["judgment_ids"]])
    write_json(run / "activation-index.json", cases)


if __name__ == "__main__":
    export(Path(sys.argv[1]))
