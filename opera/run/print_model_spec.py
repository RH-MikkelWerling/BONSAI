"""Model-specification receipt for the paper (tab:model-spec): no patient data.

For the corrected seed-42 fits of the given models (default J_L, J_E, J_EA, R_EA) this prints
the supervised training settings from the frozen recovery bundle, the encoder (DAPT)
checkpoint each fit starts from, that checkpoint's saved hyperparameters (pretraining
optimiser, learning rate, batch, epochs, tokens if recorded), and parameter counts of the
encoder checkpoint and of each fit's selected checkpoint (total and by top-level module).

    python -m opera.run.print_model_spec --root data/cutoff_recovery_20261121 \
        --out data/cutoff_recovery_20261121/model_spec_20261129.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

SCALARS = (int, float, str, bool, type(None))


def _flat(obj, prefix="", out=None, depth=0):
    out = {} if out is None else out
    if isinstance(obj, dict) and depth < 4:
        for key, value in obj.items():
            _flat(value, f"{prefix}{key}.", out, depth + 1)
    elif isinstance(obj, SCALARS):
        out[prefix[:-1]] = obj
    elif isinstance(obj, (list, tuple)) and len(obj) <= 12 and all(isinstance(v, SCALARS) for v in obj):
        out[prefix[:-1]] = list(obj)
    return out


def checkpoint_summary(path):
    import torch

    data = torch.load(path, map_location="cpu", weights_only=False)
    state = data.get("state_dict", data)
    counts, total = Counter(), 0
    for name, tensor in state.items():
        if not hasattr(tensor, "numel"):
            continue
        n = int(tensor.numel())
        total += n
        parts = name.split(".")
        counts[".".join(parts[:2]) if parts[0] in {"model", "net"} else parts[0]] += n
    hparams = data.get("hyper_parameters") or data.get("hparams") or {}
    keep = ("lr", "learning", "optim", "batch", "accumulate", "epoch", "warmup", "weight_decay",
            "token", "max_len", "seq", "hidden", "layer", "head", "intermediate", "ffn", "feed",
            "dropout", "vocab", "time", "scheduler", "beta", "eps")
    flat = {k: v for k, v in _flat(hparams).items() if any(t in k.lower() for t in keep)}
    return dict(path=str(path), epoch=data.get("epoch"), global_step=data.get("global_step"),
                parameters_total=total, parameters_by_module=dict(counts.most_common(20)),
                hyperparameters=flat)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("data/cutoff_recovery_20261121"))
    parser.add_argument("--models", nargs="*", default=["J_L", "J_E", "J_EA", "R_EA"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    from opera.run.cutoff_recovery_epoch20 import reference_job
    from opera.run.cutoff_recovery_worker import read
    from opera.run.reading_gate_check import selected_checkpoint

    plan = read(args.root / "queue_plan.yaml")
    report, encoders = {}, {}
    for model in args.models:
        entry = {}
        try:
            _, job = reference_job(plan, model)
            config = read(Path(plan["bundle"]) / job["row"]["config_path"])
            entry["training"] = _flat(config.get("training", {}))
            entry["model"] = _flat(config.get("model", {}))
            entry["competing_risk"] = {k: v for k, v in _flat(config.get("competing_risk", {})).items()
                                       if any(t in k for t in ("adapter", "attention", "rank", "objective",
                                                               "aggregation", "boundaries", "weighter"))}
            encoder = config.get("dapt_ckpt")
            entry["encoder_checkpoint"] = encoder
            if encoder and encoder not in encoders and Path(encoder).is_file():
                encoders[encoder] = checkpoint_summary(encoder)
            run = args.root / "neural_runs" / job["row"]["run_directory"]
            try:
                checkpoint, _ = selected_checkpoint(run)
                entry["selected_checkpoint"] = checkpoint_summary(checkpoint)
            except Exception as error:  # report, do not stop the receipt
                entry["selected_checkpoint_error"] = repr(error)
        except Exception as error:
            entry["error"] = repr(error)
        report[model] = entry
    text = json.dumps(dict(fits=report, encoders=encoders), indent=2, default=str)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
