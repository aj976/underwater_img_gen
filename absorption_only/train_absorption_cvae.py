"""Train a masked conditional VAE on strict Jerlov II/III absorption records."""
import csv
import json
import math
import random
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data/combined_optics/masked/optics_masked.csv"
SPLIT = ROOT.parent / "data/initial_cvae_split.csv"
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "outputs"
ALL_WAVES = json.loads((ROOT.parent / "data/combined_optics/masked/optics_masked_metadata.json").read_text())["wavelengths_nm"]["a"]
WAVES = ALL_WAVES
SEED = 20261214


def load_records():
    with SPLIT.open(newline="") as file:
        assignments = {row["sample_id"]: row["split"] for row in csv.DictReader(file)}
    records = []
    with DATA.open(newline="") as file:
        for row in csv.DictReader(file):
            if row["sample_id"] not in assignments:
                continue
            values = [float(row[f"a{wave}"]) for wave in WAVES]
            mask = [float(row[f"mask_a{wave}"]) for wave in WAVES]
            records.append({"id": row["sample_id"], "cruise": row["cruise_group"],
                            "type": 0 if row["jerlov_type"] == "II" else 1,
                            "split": assignments[row["sample_id"]],
                            "values": values, "mask": mask})
    return records


class CVAE(nn.Module):
    def __init__(self, bands, latent=3, hidden=48):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(2 * bands + 2, hidden), nn.ReLU(),
                                     nn.Linear(hidden, hidden), nn.ReLU())
        self.mean = nn.Linear(hidden, latent)
        self.logvar = nn.Linear(hidden, latent)
        self.decoder = nn.Sequential(nn.Linear(latent + 2, hidden), nn.ReLU(),
                                     nn.Linear(hidden, hidden), nn.ReLU(),
                                     nn.Linear(hidden, bands))

    def forward(self, values, mask, condition):
        hidden = self.encoder(torch.cat([values, mask, condition], dim=1))
        mean = self.mean(hidden)
        logvar = self.logvar(hidden).clamp(-8, 8)
        z = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)
        return self.decoder(torch.cat([z, condition], dim=1)), mean, logvar

    def generate(self, z, condition):
        return self.decoder(torch.cat([z, condition], dim=1))


def tensors(records, mean, scale):
    physical = torch.tensor([r["values"] for r in records], dtype=torch.float32)
    mask = torch.tensor([r["mask"] for r in records], dtype=torch.float32)
    logged = torch.log(physical.clamp_min(1e-8))
    normalized = torch.where(mask.bool(), (logged - mean) / scale, torch.zeros_like(logged))
    condition = torch.nn.functional.one_hot(torch.tensor([r["type"] for r in records]), 2).float()
    return normalized, mask, condition, physical


def statistics(records):
    values = torch.tensor([r["values"] for r in records], dtype=torch.float32)
    masks = torch.tensor([r["mask"] for r in records], dtype=torch.float32)
    logged = torch.log(values.clamp_min(1e-8))
    count = masks.sum(0)
    if (count < 2).any():
        raise ValueError("A training wavelength has fewer than two observations")
    center = (logged * masks).sum(0) / count
    variance = (((logged - center) * masks) ** 2).sum(0) / count
    return center, variance.sqrt().clamp_min(0.15), count


def reconstruction(model, records, center, scale):
    values, mask, condition, _ = tensors(records, center, scale)
    with torch.no_grad():
        hidden = model.encoder(torch.cat([values, mask, condition], dim=1))
        prediction = model.generate(model.mean(hidden), condition)
    return (((prediction - values).square() * mask).sum(1) / mask.sum(1)).mean().item()


def main():
    global WAVES
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    records = load_records()
    development = [r for r in records if r["split"] == "train_dev"]
    test = [r for r in records if r["split"] == "test"]
    supported = [i for i in range(len(ALL_WAVES)) if sum(r["mask"][i] for r in development) >= 10]
    WAVES = [ALL_WAVES[i] for i in supported]
    for record in records:
        record["values"] = [record["values"][i] for i in supported]
        record["mask"] = [record["mask"][i] for i in supported]
    cruises = sorted({r["cruise"] for r in development})
    random.shuffle(cruises)
    validation_cruises = set([cruise for cruise in cruises if cruise != "jes9906"][:10])
    train = [r for r in development if r["cruise"] not in validation_cruises]
    validation = [r for r in development if r["cruise"] in validation_cruises]
    center, scale, band_counts = statistics(train)
    x, mask, condition, _ = tensors(train, center, scale)
    model = CVAE(len(WAVES))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best = math.inf
    patience = 0
    best_epoch = 0
    for epoch in range(1, 401):
        model.train()
        for indices in torch.randperm(len(train)).split(32):
            prediction, mu, logvar = model(x[indices], mask[indices], condition[indices])
            rec = (((prediction - x[indices]).square() * mask[indices]).sum(1)
                   / mask[indices].sum(1)).mean()
            kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(1).mean()
            beta = 0.02 * min(1.0, epoch / 50)
            loss = rec + beta * kl
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        val = reconstruction(model, validation, center, scale)
        if val < best - 0.0005:
            best = val
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        if patience == 55:
            break
    model.load_state_dict(best_state)
    MODEL_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(exist_ok=True)
    torch.save({"state": best_state, "center": center, "scale": scale,
                "waves": WAVES, "latent": 3, "hidden": 48,
                "seed": SEED, "validation_cruises": sorted(validation_cruises)},
               MODEL_DIR / "absorption_cvae_pilot.pt")
    def baseline(group):
        target, observed, _, _ = tensors(group, center, scale)
        return (((target.square() * observed).sum(1)) / observed.sum(1)).mean().item()
    type_centers = []
    for type_index in (0, 1):
        members = [r for r in train if r["type"] == type_index]
        values, masks, _, _ = tensors(members, center, scale)
        type_centers.append((values * masks).sum(0) / masks.sum(0).clamp_min(1))
    def type_baseline(group):
        target, observed, _, _ = tensors(group, center, scale)
        predicted = torch.stack([type_centers[r["type"]] for r in group])
        return ((((predicted - target).square() * observed).sum(1)) / observed.sum(1)).mean().item()
    metrics = {"seed": SEED, "samples": {"train": len(train), "validation": len(validation),
                                            "test": len(test)},
               "cruises": {"train": len(set(r["cruise"] for r in train)),
                           "validation": len(validation_cruises),
                           "test": len(set(r["cruise"] for r in test))},
               "best_epoch": best_epoch, "wavelengths_nm": WAVES,
               "excluded_sparse_wavelengths_nm": sorted(set(ALL_WAVES) - set(WAVES)),
               "minimum_training_band_count": int(band_counts.min()),
               "normalized_log_mse": {
                   "validation_cvae_mean_latent": reconstruction(model, validation, center, scale),
                   "validation_global_mean_baseline": baseline(validation),
                   "validation_type_mean_baseline": type_baseline(validation),
                   "test_cvae_mean_latent": reconstruction(model, test, center, scale),
                   "test_global_mean_baseline": baseline(test),
                   "test_type_mean_baseline": type_baseline(test)}}
    (OUT_DIR / "absorption_cvae_pilot_metrics.json").write_text(json.dumps(metrics, indent=2))
    with (OUT_DIR / "absorption_generated_spectra.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["type", "draw", *[f"a{wave}" for wave in WAVES]])
        model.eval()
        with torch.no_grad():
            for label, index in [("II", 0), ("III", 1)]:
                for draw in range(5):
                    z = torch.randn(1, 3)
                    c = torch.nn.functional.one_hot(torch.tensor([index]), 2).float()
                    normalized = model.generate(z, c)[0]
                    spectrum = torch.exp(normalized * scale + center)
                    writer.writerow([label, draw, *spectrum.tolist()])
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
