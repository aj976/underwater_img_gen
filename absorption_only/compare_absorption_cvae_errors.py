"""Compare absorption CVAEs on the pilot's frozen cruise split."""

import json

import torch

import train_absorption_cvae as pilot


def masked_mean(values, mask):
    return ((values * mask).sum(1) / mask.sum(1)).mean()


def physical(prediction, center, scale):
    return (prediction * scale + center).exp()


def fit(training, validation, center, scale, latent, physical_weight, kl_weight):
    torch.manual_seed(pilot.SEED)
    model = pilot.CVAE(len(center), latent=latent)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    x, mask, labels, measured = training
    best = float("inf")
    for epoch in range(1, 401):
        for idx in torch.randperm(len(x)).split(32):
            pred, mean, logvar = model(x[idx], mask[idx], labels[idx])
            loss = masked_mean((pred - x[idx]).square(), mask[idx])
            if physical_weight:
                error = (physical(pred, center, scale) - measured[idx]).abs()
                loss = loss + physical_weight * masked_mean(error, mask[idx])
            kl = -0.5 * (1 + logvar - mean.square() - logvar.exp()).sum(1).mean()
            loss = loss + kl_weight * min(1, epoch / 50) * kl
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            score = evaluate(model, validation, center, scale)["mae"]
        if score < best:
            best = score
            best_epoch = epoch
            best_state = {key: value.clone() for key, value in model.state_dict().items()}
        if epoch - best_epoch >= 55:
            break
    model.load_state_dict(best_state)
    return model, {"latent": latent, "physical_weight": physical_weight,
                   "kl_weight": kl_weight, "epoch": best_epoch, "validation_mae": best}


@torch.no_grad()
def predict(model, x, mask, labels, center, scale):
    hidden = model.encoder(torch.cat([x, mask, labels], dim=1))
    return physical(model.generate(model.mean(hidden), labels), center, scale)


def metrics(error, mask):
    return {"mae": float(masked_mean(error.abs(), mask)),
            "rmse": float(masked_mean(error.square(), mask).sqrt())}


def evaluate(model, data, center, scale):
    x, mask, labels, measured = data
    return metrics(predict(model, x, mask, labels, center, scale) - measured, mask)


@torch.no_grad()
def diagnostics(model, data, records, waves, center, scale):
    x, mask, labels, measured = data
    err = predict(model, x, mask, labels, center, scale) - measured
    cruise_names = sorted({r["cruise"] for r in records})
    cruise_metrics = {}
    for name in cruise_names:
        ids = [i for i, r in enumerate(records) if r["cruise"] == name]
        cruise_metrics[name] = {"count": len(ids), **metrics(err[ids], mask[ids])}
    bands = {}
    for j, wave in enumerate(waves):
        valid = mask[:, j].bool()
        values = err[valid, j]
        if len(values):
            bands[wave] = {"count": len(values), "mae": float(values.abs().mean()),
                           "bias": float(values.mean()), "rmse": float(values.square().mean().sqrt())}
    by_type = {name: metrics(err[labels[:, t].bool()], mask[labels[:, t].bool()])
               for t, name in enumerate(("II", "III"))}
    return {"bands": bands, "cruises": cruise_metrics, "types": by_type}


@torch.no_grad()
def interpolation_comparison(models, data, waves, center, scale):
    x, mask, labels, measured = data
    errors = {name: [] for name in ("linear_interpolation", *models)}
    for i in range(len(x)):
        observed = mask[i].nonzero().flatten().tolist()
        for left, j, right in zip(observed, observed[1:], observed[2:]):
            weight = (waves[j] - waves[left]) / (waves[right] - waves[left])
            estimate = torch.lerp(measured[i, left], measured[i, right], weight)
            errors["linear_interpolation"].append(float(abs(estimate - measured[i, j])))
            held, seen = x[i:i+1].clone(), mask[i:i+1].clone()
            held[0, j] = seen[0, j] = 0
            for name, model in models.items():
                estimate = predict(model, held, seen, labels[i:i+1], center, scale)[0, j]
                errors[name].append(float(abs(estimate - measured[i, j])))
    return {"interior_points": len(errors["linear_interpolation"]),
            "pointwise_mae": {name: sum(vals) / len(vals) for name, vals in errors.items()}}


@torch.no_grad()
def draw_comparison(model, latent, data, center, scale):
    _, mask, labels, measured = data
    results = {}
    generator = torch.Generator().manual_seed(pilot.SEED)
    probabilities = torch.tensor([0.1, 0.5, 0.9])
    for t, name in enumerate(("II", "III")):
        condition = torch.eye(2)[t].expand(4096, 2)
        z = torch.randn(4096, latent, generator=generator)
        draws = physical(model.generate(z, condition), center, scale)
        quantiles = torch.quantile(draws, probabilities, dim=0)
        include = mask.bool() & labels[:, t:t+1].bool()
        coverage = ((measured >= quantiles[0]) & (measured <= quantiles[2]))[include]
        empirical = []
        supported = []
        for j in range(len(center)):
            observations = measured[include[:, j], j]
            if len(observations) >= 5:
                supported.append(j)
                empirical.append(torch.quantile(observations, probabilities))
        delta = (quantiles[:, supported] - torch.stack(empirical, dim=1)).abs()
        results[name] = {"coverage_80_percent": float(coverage.float().mean()),
                         "quantile_mae": float(delta.mean()),
                         "bands_with_at_least_5_records": len(supported)}
    return results


def main():
    torch.set_num_threads(2)
    checkpoint = torch.load(pilot.MODEL_DIR / "absorption_cvae_pilot.pt", weights_only=True, map_location="cpu")
    waves, center, scale = checkpoint["waves"], checkpoint["center"], checkpoint["scale"]
    pilot.WAVES = waves
    records = pilot.load_records()
    validation_cruises = set(checkpoint["validation_cruises"])
    groups = {
        "train": [r for r in records if r["split"] == "train_dev" and r["cruise"] not in validation_cruises],
        "validation": [r for r in records if r["split"] == "train_dev" and r["cruise"] in validation_cruises],
        "test": [r for r in records if r["split"] == "test"],
    }
    cruises = {name: {r["cruise"] for r in group} for name, group in groups.items()}
    assert sum(map(len, cruises.values())) == len(set.union(*cruises.values()))
    training, validation = (pilot.tensors(groups[name], center, scale) for name in ("train", "validation"))
    original = pilot.CVAE(len(waves), latent=checkpoint["latent"], hidden=checkpoint["hidden"])
    original.load_state_dict(checkpoint["state"])
    best = {"validation_mae": evaluate(original, validation, center, scale)["mae"], "name": "pilot"}
    winner = original
    trials = [best]
    for latent in (3, 6):
        for physical_weight in (0, 5, 20):
            for kl_weight in (0.02, 0.005):
                model, trial = fit(training, validation, center, scale, latent, physical_weight, kl_weight)
                trials.append(trial)
                print(trial, flush=True)
                if trial["validation_mae"] < best["validation_mae"]:
                    best, winner = trial, model
    test = pilot.tensors(groups["test"], center, scale)
    report = {"samples": {name: len(group) for name, group in groups.items()},
              "trials": trials, "selected": best,
              "interior_band_holdout": interpolation_comparison(
                  {"pilot": original, "selected": winner}, test, waves, center, scale)}
    for name, model in (("pilot", original), ("selected", winner)):
        report[name] = {"validation": evaluate(model, validation, center, scale),
                        "test": evaluate(model, test, center, scale),
                        "test_detail": diagnostics(model, test, groups["test"], waves, center, scale),
                        "test_prior_draws": draw_comparison(model, model.mean.out_features, test, center, scale)}
    (pilot.OUT_DIR / "absorption_cvae_error_experiments.json").write_text(json.dumps(report, indent=2))
    if winner is not original:
        torch.save({**checkpoint, "state": winner.state_dict(), "latent": best["latent"],
                    "experiment": best}, pilot.MODEL_DIR / "absorption_cvae_low_mae.pt")
    print(json.dumps({name: {k: report[name][k] for k in ("validation", "test", "test_prior_draws")}
                      for name in ("pilot", "selected")}, indent=2))
    print(report["interior_band_holdout"])


if __name__ == "__main__":
    main()
