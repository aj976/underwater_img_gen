"""Test weak NOMAD scattering supervision using the Stage 4b protocol."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
STAGES = HERE.parent
STAGE4B = STAGES / "stage_04b_two_input_cvae"
spec = importlib.util.spec_from_file_location("two_input_cvae_training", STAGE4B / "train.py")
two_input = importlib.util.module_from_spec(spec)
spec.loader.exec_module(two_input)
CHECKPOINT, SEED, STAGE2 = two_input.CHECKPOINT, two_input.SEED, two_input.STAGE2
evaluate_draws, fit_model = two_input.evaluate_draws, two_input.fit_model
load_model, pilot = two_input.load_model, two_input.pilot
read_csv, write_csv = two_input.read_csv, two_input.write_csv

OUT = HERE / "results"
ANCHORS = (450, 550, 650)


def assigned_targets():
    values = {}
    for row in read_csv(pilot.DATA):
        if row["source"] != "NOMAD" or row["jerlov_type"] not in ("II","III"):
            continue
        if all(row[f"s_origin{w}"] == "type_modeled" and row[f"mask_s{w}"] == "1"
               and row[f"mask_s_target{w}"] == "0" for w in ANCHORS):
            values[row["sample_id"]] = [float(row[f"s{w}"]) for w in ANCHORS]
    assert values
    return values


def main():
    torch.set_num_threads(2)
    original, ckpt = load_model(CHECKPOINT)
    digest = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    pilot.WAVES = ckpt["waves"]
    records = pilot.load_records()
    manifest = json.loads((STAGE2/"paired_campaign_manifest.json").read_text())
    assigned = assigned_targets()
    results = read_csv(STAGE4B/"results/by_campaign.csv")
    histories = []
    settings_records = []
    OUT.mkdir(exist_ok=True)
    for fraction in (.01,.05):
        # Stage 4b weights the campaign scattering objective at 0.25.
        torch.manual_seed(SEED)
        model,settings,history = fit_model(original,ckpt,records,manifest,assigned,.25*fraction)
        name = f"nomad_weak_{int(100*fraction)}pct"
        for row in evaluate_draws(model,settings,manifest,ckpt):
            if row["method"].startswith("two_input"):
                suffix = "_standard_normal" if row["method"].endswith("standard_normal") else ""
                results.append(dict(row, method=name+suffix))
        histories.extend(dict(trial=name,**row) for row in history)
        torch.save(dict(settings,model=model.state_dict(),absorption_waves=ckpt["waves"],
                        absorption_center=ckpt["center"],absorption_scale=ckpt["scale"],
                        source_sha256=digest),OUT/f"{name}.pt")
        details = {key:value for key,value in settings.items() if not isinstance(value,torch.Tensor)}
        settings_records.append(dict(trial=name,campaign_loss_weight=.25,**details))
    summary = []
    for kind in ("II","III"):
        methods = dict.fromkeys(r["method"] for r in results if r["type"]==kind)
        for method in methods:
            group = [r for r in results if r["type"]==kind and r["method"]==method]
            cruises = sorted({r["cruise"] for r in group})
            scores = {k:float(np.mean([np.mean([float(r[k]) for r in group if r["cruise"]==c]) for c in cruises]))
                      for k in ("joint_energy","absorption_energy","scattering_energy","scattering_80_coverage")}
            summary.append(dict(type=kind,method=method,**scores))
    write_csv(OUT/"by_campaign.csv",results)
    write_csv(OUT/"summary.csv",summary)
    write_csv(OUT/"training.csv",histories)
    (OUT/"runs.json").write_text(json.dumps(settings_records,indent=2),encoding="utf-8")
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()==digest
    for row in summary:
        if row["method"] in ("frozen_joint","deployed_type_mean","two_input_matched_sampler") or row["method"].startswith("nomad"):
            print(row["type"],row["method"],*(round(row[k],5) for k in
                  ("joint_energy","absorption_energy","scattering_energy","scattering_80_coverage")))
    print([(r["trial"],r["weak_training_by_type"],r["epoch"],r["validation_absorption_mae"]) for r in settings_records])


if __name__ == "__main__":
    main()

