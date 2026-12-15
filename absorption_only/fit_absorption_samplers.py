"""Fit and evaluate water-type latent samplers for a frozen absorption CVAE."""
import csv
import json

import torch

import train_absorption_cvae as pilot
from compare_absorption_cvae_errors import evaluate, physical


def load_model(path):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    model = pilot.CVAE(len(checkpoint["waves"]), checkpoint["latent"], checkpoint["hidden"])
    model.load_state_dict(checkpoint["state"])
    return model.eval().requires_grad_(False), checkpoint


def draw(model, checkpoint, kind, latent):
    label = torch.eye(2)[kind].expand(len(latent), 2)
    return physical(model.generate(latent, label), checkpoint["center"], checkpoint["scale"])


def score(draws, data, kind):
    _, mask, labels, target = data
    rows = labels[:, kind].bool()
    observed = mask[rows].bool()
    measured = target[rows]
    quantiles = torch.quantile(draws, torch.tensor([0.1, 0.5, 0.9]), dim=0)
    covered = (measured >= quantiles[0]) & (measured <= quantiles[2])
    width = quantiles[2] - quantiles[0]
    # Use disjoint draw pairs to estimate the pairwise term in the energy score.
    left, right = draws.chunk(2)
    energy, crps = [], []
    for values, bands in zip(measured, observed):
        samples = draws[:, bands]
        error = samples - values[bands]
        difference = left[:, bands] - right[:, bands]
        energy.append(error.square().mean(1).sqrt().mean()
                      - 0.5 * difference.square().mean(1).sqrt().mean())
        crps.append(error.abs().mean() - 0.5 * difference.abs().mean())
    return {
        "spectra": len(measured),
        "energy_score": float(torch.stack(energy).mean()),
        "mean_band_crps": float(torch.stack(crps).mean()),
        "median_mae": float((measured - quantiles[1]).abs()[observed].mean()),
        "coverage_80_percent": float(covered[observed].float().mean()),
        "mean_80_interval_width": float(width.expand_as(measured)[observed].mean()),
    }


def fit_parameters(model, training, kind):
    x, mask, labels, _ = training
    rows = labels[:, kind].bool()
    hidden = model.encoder(torch.cat([x[rows], mask[rows], labels[rows]], dim=1))
    means = model.mean(hidden)
    within = model.logvar(hidden).clamp(-8, 8).exp().mean(0).diag()
    return means.mean(0), torch.cov(means.T), within, int(rows.sum())


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    model, checkpoint = load_model(pilot.MODEL_DIR / "absorption_cvae_low_mae.pt")
    original, original_checkpoint = load_model(pilot.MODEL_DIR / "absorption_cvae_pilot.pt")
    waves = checkpoint["waves"]
    assert waves == original_checkpoint["waves"]
    pilot.WAVES = waves
    records = pilot.load_records()
    validation_cruises = set(checkpoint["validation_cruises"])
    groups = {
        "training": [r for r in records if r["split"] == "train_dev" and r["cruise"] not in validation_cruises],
        "validation": [r for r in records if r["split"] == "train_dev" and r["cruise"] in validation_cruises],
        "test": [r for r in records if r["split"] == "test"],
    }
    cruises = [{r["cruise"] for r in group} for group in groups.values()]
    assert sum(map(len, cruises)) == len(set.union(*cruises))
    datasets = {key: pilot.tensors(group, checkpoint["center"], checkpoint["scale"])
                for key, group in groups.items()}
    report = {"sample_counts": {key: len(group) for key, group in groups.items()},
              "frozen_reconstruction_test": evaluate(model, datasets["test"], checkpoint["center"], checkpoint["scale"]),
              "types": {}}
    parameters = {}
    comparisons = []
    with (pilot.OUT_DIR / "absorption_generated_spectra.csv").open(newline="") as file:
        rendered_draws = list(csv.DictReader(file))
    for kind, water_type in enumerate(("II", "III")):
        mean, between, within, count = fit_parameters(model, datasets["training"], kind)
        identity = torch.eye(len(mean))
        rng = torch.Generator().manual_seed(pilot.SEED + kind)
        noise = torch.randn(8192, len(mean), generator=rng)
        old_noise = torch.randn(8192, original.mean.out_features, generator=rng)
        samples = {"frozen_standard_normal": draw(model, checkpoint, kind, noise),
                   "pilot_standard_normal": draw(original, original_checkpoint, kind, old_noise)}
        validation = {name: score(curves, datasets["validation"], kind) for name, curves in samples.items()}
        fitted = {}
        # The aggregate posterior includes both between-record and within-record uncertainty.
        for within_weight in (0.0, 0.5, 1.0):
            for shrinkage in (0.05, 0.25, 0.5):
                name = f"fitted_within_{within_weight:g}_shrink_{shrinkage:g}"
                covariance = (1 - shrinkage) * (between + within_weight * within) + shrinkage * identity
                factor = torch.linalg.cholesky(covariance)
                fitted[name] = factor
                curves = draw(model, checkpoint, kind, mean + noise @ factor.T)
                validation[name] = score(curves, datasets["validation"], kind)
        winner = min(fitted, key=lambda name: validation[name]["energy_score"])
        factor = fitted[winner]
        samples["selected_fitted"] = draw(model, checkpoint, kind, mean + noise @ factor.T)
        parameters[water_type] = {"mean": mean.tolist(), "cholesky": factor.tolist(),
                                  "training_spectra": count, "selected": winner}
        test = {name: score(curves, datasets["test"], kind) for name, curves in samples.items()}
        existing = torch.tensor([[float(row[f"a{w}"]) for w in waves]
                                 for row in rendered_draws if row["type"] == water_type])
        assert len(existing) == 5
        _, masks, labels, targets = datasets["test"]
        observed = masks.bool() & labels[:, kind:kind+1].bool()
        for name, curves in {**samples, "five_existing_turtle_draws": existing}.items():
            quantiles = torch.quantile(curves, torch.tensor([0.1, 0.5, 0.9]), dim=0)
            for j, wave in enumerate(waves):
                actual = targets[observed[:, j], j]
                empirical = torch.quantile(actual, torch.tensor([0.1, 0.5, 0.9])).tolist() if len(actual) >= 5 else [""] * 3
                comparisons.append([water_type, wave, name, len(actual), *empirical, *quantiles[:, j].tolist()])
        report["types"][water_type] = {"selected_fitted": winner, "validation": validation, "test": test}
    (pilot.OUT_DIR / "absorption_sampler_evaluation.json").write_text(json.dumps(report, indent=2))
    (pilot.MODEL_DIR / "absorption_cvae_low_mae_samplers.json").write_text(json.dumps(parameters, indent=2))
    with (pilot.OUT_DIR / "absorption_sampler_band_comparison.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["type", "wavelength_nm", "sampler", "measured_count", "measured_p10",
                         "measured_median", "measured_p90", "draw_p10", "draw_median", "draw_p90"])
        writer.writerows(comparisons)
    for kind, results in report["types"].items():
        selected = results["selected_fitted"]
        print(kind, selected)
        print("validation", {key: round(results["validation"][key]["energy_score"], 6)
                             for key in ("frozen_standard_normal", "pilot_standard_normal", selected)})
        print("test", json.dumps(results["test"], indent=2))
    print("frozen reconstruction", report["frozen_reconstruction_test"])


if __name__ == "__main__":
    main()
