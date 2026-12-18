"""Fit a scattering decoder on frozen absorption latents and score by cruise."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
STAGE2 = HERE.parent / "stage_02_baselines"
ABSORPTION = HERE.parents[1] / "absorption_only"
sys.path.insert(0, str(ABSORPTION))
sys.path.insert(0, str(STAGE2))
from evaluate import read_csv, score, write_csv
from fit_absorption_samplers import load_model
import train_absorption_cvae as pilot

OUT = HERE / "results"


def design(waves, kind, latent):
    features = np.r_[[kind == "II", kind == "III"], latent]
    shape = np.log(np.asarray(waves) / 550)
    return np.concatenate((np.broadcast_to(features, (len(shape), len(features))),
                           -shape[:, None] * features), axis=1)


def fit(rows, latents, penalty):
    z = np.array([latents[row["sample_id"]] for row in rows])
    center = z.mean(0)
    scale = np.maximum(z.std(0), 0.1)
    designs, targets = [], []
    for row in rows:
        # Weight each type and cruise equally before weighting its campaigns and bands.
        same_type = [r for r in rows if r["type"] == row["type"]]
        cruises = {r["cruise"] for r in same_type}
        count = sum(r["cruise"] == row["cruise"] for r in same_type)
        weight = (len(cruises) * count * len(row["b_nm"])) ** -0.5
        latent = (latents[row["sample_id"]] - center) / scale if penalty is not None else []
        designs.append(weight * design(row["b_nm"], row["type"], latent))
        targets.extend(weight * np.log(row["b_per_m"]))
    x = np.concatenate(designs)
    diagonal = np.ones(x.shape[1])
    half = len(diagonal) // 2
    diagonal[[0, 1, half, half+1]] = 0
    weights = np.linalg.solve(x.T @ x + np.diag(diagonal * (penalty or 0)), x.T @ targets)
    return center, scale, weights


def predict(fitted, waves, kind, latent):
    center, scale, weights = fitted
    z = (latent - center) / scale if len(weights) > 4 else []
    return np.exp(design(waves, kind, z) @ weights)


def summaries(rows, keys):
    groups = {}
    for row in rows:
        group = tuple(row[key] for key in keys)
        groups.setdefault(group, []).append(row)
    output = []
    for group, records in sorted(groups.items()):
        cruises = {row["cruise"] for row in records}
        metrics = {}
        for key in ("mae", "mse", "bias"):
            metrics[key] = float(np.mean([np.mean([float(row[key]) for row in records
                                                  if row["cruise"] == cruise]) for cruise in sorted(cruises)]))
        metrics["rmse"] = metrics.pop("mse") ** .5
        output.append(dict(zip(keys, group), campaigns=len(records), cruises=len(cruises),
                           scored_bands=sum(int(row["bands"]) for row in records), **metrics))
    return output


def main():
    checkpoint = ABSORPTION / "models/absorption_cvae_low_mae.pt"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    model, ckpt = load_model(checkpoint)
    pilot.WAVES = ckpt["waves"]
    manifest = json.loads((STAGE2 / "results/paired_campaign_manifest.json").read_text())
    source = {r["id"]: r for r in pilot.load_records()}
    x, mask, condition, _ = pilot.tensors([source[r["sample_id"]] for r in manifest],
                                           ckpt["center"], ckpt["scale"])
    with torch.inference_mode():
        z = model.mean(model.encoder(torch.cat([x, mask, condition], 1))).numpy()
    latents = {row["sample_id"]: latent for row, latent in zip(manifest, z)}
    dev = [r for r in manifest if r["split"] == "train_dev"]
    baselines = read_csv(STAGE2 / "results/per_campaign.csv")
    bands = {}
    for row in read_csv(STAGE2 / "results/band_predictions.csv"):
        if row["method"] == "shared_fixed":
            bands.setdefault(row["sample_id"], []).append((int(row["wavelength_nm"]), float(row["measured"])))

    def run(protocol, candidates, penalty, method):
        detail, predictions = [], []
        fits = {}
        for row in candidates:
            key = None if protocol == "held_out_test" else row["cruise"]
            if key not in fits:
                donors = [r for r in dev if r["cruise"] != key]
                fits[key] = fit(donors, latents, penalty)
            waves, measured = map(np.array, zip(*bands[row["sample_id"]]))
            predicted = predict(fits[key], waves, row["type"], latents[row["sample_id"]])
            assert np.isfinite(predicted).all()
            detail.append(dict(protocol=protocol, method=method, bands=len(waves),
                               **{k: row[k] for k in ("type", "sample_id", "cruise")},
                               **score(predicted[None, :], measured)))
            predictions.extend(dict(protocol=protocol, method=method, sample_id=row["sample_id"],
                                    wavelength_nm=int(w), measured=float(m), predicted=float(p))
                               for w, m, p in zip(waves, measured, predicted))
        return detail, predictions

    development = "leave_one_cruise_out_development"
    trials = []
    for penalty in (.03, .3, 3., 30.):
        detail, _ = run(development, dev, penalty, "frozen_scattering_decoder")
        trial = summaries(detail, ("type",))
        trials.append(dict(penalty=penalty, type_II_mae=trial[0]["mae"], type_III_mae=trial[1]["mae"],
                           mean_type_mae=float(np.mean([r["mae"] for r in trial]))))
    penalty = min(trials, key=lambda row: row["mean_type_mae"])["penalty"]
    test = [r for r in manifest if r["split"] == "test"]
    assert not ({r["cruise"] for r in dev} & {r["cruise"] for r in test})
    details = [{k: row[k] for k in ("protocol", "type", "sample_id", "cruise", "method", "bands",
                                   "mae", "mse", "bias")} for row in baselines]
    predictions = []
    for protocol, campaigns in ((development, dev), ("held_out_test", test)):
        for method, strength in (("frozen_scattering_decoder", penalty), ("type_only_power_law", None)):
            detail, prediction = run(protocol, campaigns, strength, method)
            details.extend({k: row[k] for k in details[0]} for row in detail)
            predictions.extend(prediction)

    OUT.mkdir(exist_ok=True)
    write_csv(OUT / "validation_trials.csv", trials)
    write_csv(OUT / "per_campaign.csv", details)
    write_csv(OUT / "band_predictions.csv", predictions)
    write_csv(OUT / "by_cruise.csv", summaries(details, ("protocol", "type", "cruise", "method")))
    summary = summaries(details, ("protocol", "type", "method"))
    write_csv(OUT / "summary.csv", summary)
    center, scale, weights = fit(dev, latents, penalty)
    artifact = dict(penalty=penalty, center=center.tolist(), scale=scale.tolist(),
                    weights=weights.tolist(), reference_nm=550, coefficient_units="m^-1",
                    absorption_checkpoint_sha256=digest, training_campaigns=[r["sample_id"] for r in dev])
    (OUT / "scattering_decoder.json").write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == digest
    print("Selected penalty", penalty)
    for row in summary:
        print(row["protocol"], row["type"], row["method"], f"{row['mae']:.5f}", f"{row['rmse']:.5f}")
    for row in summaries(details, ("protocol", "type", "cruise", "method")):
        if row["protocol"] == "held_out_test":
            print(row["cruise"], row["type"], row["method"], f"{row['mae']:.5f}")


if __name__ == "__main__":
    main()
