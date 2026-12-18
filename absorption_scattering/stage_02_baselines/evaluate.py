"""Score scattering references on native campaign bands and disjoint cruises."""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
OPTICS = DATA / "combined_optics"
OUT = HERE / "results"
ANCHORS = [450, 550, 650]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def native_curve(row, prefix):
    bands = sorted(int(key[1:]) for key in row
                   if key.startswith(prefix) and key[1:].isdigit() and row["mask_" + key] == "1")
    return bands, [float(row[f"{prefix}{band}"]) for band in bands]


def score(draws, target):
    residual = draws - target
    # Uniform empirical distribution over whole curves, including the diagonal.
    distances = np.sqrt(np.mean((draws[:, None, :] - draws[None, :, :])**2, axis=-1))
    energy = np.sqrt(np.mean(residual**2, axis=1)).mean() - distances.mean() / 2
    error = np.median(draws, axis=0) - target
    low, high = np.quantile(draws, [.1, .9], axis=0)
    return dict(mae=float(np.abs(error).mean()), mse=float((error**2).mean()),
                bias=float(error.mean()), energy=float(energy),
                draw_mae=float(np.abs(residual).mean()),
                central_80_coverage=float(((target >= low) & (target <= high)).mean()))


def main():
    split = {row["sample_id"]: row["split"] for row in read_csv(DATA / "initial_cvae_split.csv")}
    refs = {row["jerlov_type"]: [float(row[f"s{w}"]) for w in ANCHORS]
            for row in read_csv(OPTICS / "solonenko_scattering_rgb.csv")}
    records = []
    for row in read_csv(OPTICS / "masked/optics_masked.csv"):
        if row["sample_id"] not in split or row["source"] != "Williamson-Hollins":
            continue
        bands, values = native_curve(row, "b")
        if len(bands) >= 2:
            records.append(dict(sample_id=row["sample_id"], cruise=row["cruise_group"],
                                type=row["jerlov_type"], split=split[row["sample_id"]],
                                b_nm=bands, b_per_m=values, a=native_curve(row, "a")))
    dev = [row for row in records if row["split"] == "train_dev"]
    test = [row for row in records if row["split"] == "test"]
    assert not ({r["cruise"] for r in dev} & {r["cruise"] for r in test})
    summaries, details, band_rows = [], [], []
    for protocol, evaluation in (("held_out_test", test), ("leave_one_cruise_out_development", dev)):
        for target in evaluation:
            kind = target["type"]
            donors = [r for r in dev if r["type"] == kind and r["cruise"] != target["cruise"]]
            if not donors:
                raise ValueError(f"No development donors for {target['sample_id']}")
            lower = max(row["b_nm"][0] for row in donors)
            upper = min(row["b_nm"][-1] for row in donors)
            waves, measured = map(np.array, (target["b_nm"], target["b_per_m"]))
            supported = (waves >= lower) & (waves <= upper)
            waves, measured = waves[supported], measured[supported]
            assert len(waves)
            ensemble = np.array([np.interp(waves, r["b_nm"], r["b_per_m"]) for r in donors])
            baselines = {
                "shared_fixed": np.interp(waves, ANCHORS, [.183, .173, .153])[None, :],
                "type_fixed": np.interp(waves, ANCHORS, refs[kind])[None, :],
                "type_mean": ensemble.mean(axis=0, keepdims=True),
                "campaign_resampling": ensemble,
            }
            for method, draws in baselines.items():
                detail = dict(protocol=protocol, type=kind, sample_id=target["sample_id"],
                              cruise=target["cruise"], method=method, bands=len(waves),
                              native_bands=len(supported), donors=len(donors))
                details.append({**detail, **score(draws, measured)})
                low, median, high = np.quantile(draws, [.1, .5, .9], axis=0)
                for w, value, lo, mid, hi in zip(waves, measured, low, median, high):
                    band_rows.append(dict(**detail, wavelength_nm=int(w), measured=float(value),
                                          p10=float(lo), median=float(mid), p90=float(hi)))
        for kind in ("II", "III"):
            for method in baselines:
                group = [r for r in details if r["protocol"] == protocol and r["type"] == kind and r["method"] == method]
                cruises = sorted({r["cruise"] for r in group})
                average = {key: float(np.mean([np.mean([r[key] for r in group if r["cruise"] == cruise])
                                               for cruise in cruises]))
                           for key in ("mae", "mse", "bias", "energy", "draw_mae", "central_80_coverage")}
                average["rmse"] = average.pop("mse")**.5
                summaries.append(dict(protocol=protocol, type=kind, method=method,
                                      cruises=len(cruises), campaigns=len(group),
                                      scored_bands=sum(r["bands"] for r in group), **average))
    OUT.mkdir(exist_ok=True)
    write_csv(OUT / "summary.csv", summaries)
    write_csv(OUT / "per_campaign.csv", details)
    write_csv(OUT / "band_predictions.csv", band_rows)
    (OUT / "paired_campaign_manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    for row in summaries:
        print(row["protocol"], row["type"], row["method"], row["scored_bands"],
              *(f"{row[key]:.5f}" for key in ("mae", "rmse", "bias", "energy", "draw_mae")),
              f"{row['central_80_coverage']:.1%}")


if __name__ == "__main__":
    main()
