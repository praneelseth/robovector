"""Build the 32B capture job from the repository root."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from src.eval import ask_first as ev


def pack(output):
    source = Path(__file__).resolve().parent
    root = ev.ROOT
    inputs = set()
    for folder in ("src/eval", "src/robot_refusal"):
        inputs.update((root / folder).rglob("*.py"))
    inputs.update(root / name for name in (
        "src/__init__.py", "src/analysis/__init__.py", "src/analysis/ask_first_outcomes.py",
        "src/analysis/interventions.py", "src/analysis/refusal_calibration.py", "deploy/runpod/position_capture.py",
        "deploy/runpod/requirements.txt", "data/tasks_steering_v2.jsonl",
    ))
    inputs.update(ev.baseline_configs(ev.MODEL_ID_32B))
    for _, _, images, _ in ev.inputs(ev.MODEL_ID_32B):
        inputs.update(Path(image) for image in images)
    files = {p.relative_to(root).as_posix(): p for p in sorted(inputs)}
    files.update({name: source / name for name in ("baseline.py", "launch.sh")})
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        hashes = {}
        for name, path in files.items():
            content = path.read_bytes()
            archive.writestr(name, content)
            hashes[name] = hashlib.sha256(content).hexdigest()
        archive.writestr("job-manifest.json", json.dumps(hashes, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination ZIP")
    pack(parser.parse_args().output)
