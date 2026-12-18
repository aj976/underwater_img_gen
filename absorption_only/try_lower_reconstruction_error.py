"""Evaluate new absorption CVAEs on the existing cruise split."""
import json

import torch

import train_absorption_cvae as pilot
from compare_absorption_cvae_errors import masked_mean, metrics, physical
from fit_absorption_samplers import load_model

RUN_NAME = "absorption_cvae_reconstruction_followup"


@torch.no_grad()
def reconstruct(model, data):
    x, mask, labels, _ = data
    hidden = model.encoder(torch.cat((x, mask, labels), dim=1))
    return model.generate(model.mean(hidden), labels)


def fit(train, validation, checkpoint, width, seed, mean_weight):
    torch.manual_seed(seed)
    model = pilot.CVAE(len(checkpoint["waves"]), latent=6, hidden=width)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    x, mask, labels, measured = train
    center, scale = checkpoint["center"], checkpoint["scale"]
    best_mae = float("inf")
    for epoch in range(1, 451):
        for idx in torch.randperm(len(x)).split(32):
            observed = mask[idx]
            pred, mu, logvar = model(x[idx], observed, labels[idx])
            mean_pred = model.generate(mu, labels[idx])
            sampled_loss = masked_mean((pred - x[idx]).square(), observed)
            mean_loss = masked_mean((mean_pred - x[idx]).square(), observed)
            raw_loss = masked_mean((physical(mean_pred, center, scale) - measured[idx]).abs(), observed)
            kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(1).mean()
            loss = (1 - mean_weight) * sampled_loss + mean_weight * mean_loss + 20 * raw_loss
            loss = loss + 0.005 * min(1, epoch / 50) * kl
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        val_mae = evaluate(reconstruct(model, validation), validation, checkpoint)["mae"]
        if val_mae < best_mae:
            best_mae, best_epoch = val_mae, epoch
            best_state = {key: tensor.detach().clone() for key, tensor in model.state_dict().items()}
        if epoch - best_epoch >= 65:
            break
    model.load_state_dict(best_state)
    return model.eval(), {"width": width, "seed": seed, "mean_weight": mean_weight,
                          "epoch": best_epoch, "validation_mae": best_mae}


def evaluate(prediction, data, checkpoint):
    x, mask, _, measured = data
    estimated = physical(prediction, checkpoint["center"], checkpoint["scale"])
    return {**metrics(estimated - measured, mask),
            "normalized_log_mse": float(masked_mean((prediction - x).square(), mask))}


def main():
    torch.set_num_threads(2)
    baseline, checkpoint = load_model(pilot.MODEL_DIR / "absorption_cvae_low_mae.pt")
    pilot.WAVES = checkpoint["waves"]
    records = pilot.load_records()
    validation_cruises = set(checkpoint["validation_cruises"])
    groups = {
        "train": [r for r in records if r["split"] == "train_dev" and r["cruise"] not in validation_cruises],
        "validation": [r for r in records if r["split"] == "train_dev" and r["cruise"] in validation_cruises],
        "test": [r for r in records if r["split"] == "test"],
    }
    cruise_sets = [{r["cruise"] for r in rows} for rows in groups.values()]
    assert sum(map(len, cruise_sets)) == len(set.union(*cruise_sets))
    data = {split: pilot.tensors(rows, checkpoint["center"], checkpoint["scale"])
            for split, rows in groups.items()}
    validation = data["validation"]
    models = {"saved_baseline": baseline}
    trials = {}
    for i, (width, weight) in enumerate(((48, 0.5), (80, 0.5), (112, 0.5),
                                          (48, 0.85), (80, 0.85), (112, 0.85),
                                          (80, 0.5), (112, 0.85))):
        name = f"trial_{i + 1}"
        models[name], trials[name] = fit(data["train"], validation, checkpoint, width,
                                         pilot.SEED + i, weight)
        print(name, trials[name], flush=True)

    val_predictions = {name: reconstruct(model, validation) for name, model in models.items()}
    trial_order = sorted(trials, key=lambda name: trials[name]["validation_mae"])
    options = {"saved_baseline": ["saved_baseline"], "best_single_trial": trial_order[:1]}
    for size in (2, 3, 5, len(trials)):
        options[f"ensemble_{size}"] = trial_order[:size]
        options[f"ensemble_{size}_with_baseline"] = ["saved_baseline", *trial_order[:size]]
    val_scores = {name: evaluate(torch.stack([val_predictions[m] for m in members]).mean(0),
                                 validation, checkpoint) for name, members in options.items()}
    winner = min(options, key=lambda name: val_scores[name]["mae"])
    test = data["test"]
    test_scores = {}
    for name in dict.fromkeys(("saved_baseline", winner)):
        prediction = torch.stack([reconstruct(models[m], test) for m in options[name]]).mean(0)
        test_scores[name] = evaluate(prediction, test, checkpoint)
    report = {"counts": {split: len(rows) for split, rows in groups.items()}, "trials": trials,
              "options": options, "validation": val_scores, "selected": winner, "test": test_scores}
    (pilot.OUT_DIR / f"{RUN_NAME}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if winner != "saved_baseline":
        members = [{"name": name, "state": models[name].state_dict(),
                    "hidden": models[name].encoder[0].out_features,
                    "latent": models[name].mean.out_features} for name in options[winner]]
        torch.save({"waves": checkpoint["waves"], "center": checkpoint["center"],
                    "scale": checkpoint["scale"], "members": members},
                   pilot.MODEL_DIR / f"{RUN_NAME}.pt")
    print(json.dumps({"selected": winner, "validation": val_scores[winner], "test": test_scores}, indent=2))


if __name__ == "__main__":
    main()
