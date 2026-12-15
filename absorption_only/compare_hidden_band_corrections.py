"""Evaluate spectral corrections using one hidden interior measurement per case."""
import csv
import json

import torch

import train_absorption_cvae as pilot
from compare_absorption_cvae_errors import predict
from fit_absorption_samplers import load_model


@torch.inference_mode()
def hidden_cases(model, checkpoint, records):
    waves = torch.tensor(checkpoint["waves"], dtype=torch.float32)
    center, scale = checkpoint["center"], checkpoint["scale"]
    x, mask, labels, measured = pilot.tensors(records, center, scale)
    cases = [(i, left, band, right) for i, row in enumerate(mask)
             for seen in [row.nonzero().flatten().tolist()]
             for left, band, right in zip(seen, seen[1:], seen[2:])]
    sample, left, band, right = torch.tensor(cases).T
    rows = torch.arange(len(cases))
    visible, visible_mask = x[sample].clone(), mask[sample].clone()
    visible[rows, band] = visible_mask[rows, band] = 0
    reconstructed = predict(model, visible, visible_mask, labels[sample], center, scale)
    before = reconstructed[rows, band]
    a_left, a_right = measured[sample, left], measured[sample, right]
    left_gap, right_gap = waves[band] - waves[left], waves[right] - waves[band]
    weight = left_gap / (left_gap + right_gap)

    linear = torch.lerp(a_left, a_right, weight)
    log_linear = torch.lerp(a_left.log(), a_right.log(), weight).exp()
    left_residual = a_left - reconstructed[rows, left]
    right_residual = a_right - reconstructed[rows, right]
    residual = (before + torch.lerp(left_residual, right_residual, weight)).clamp_min(0)
    log_residual = before * torch.lerp(
        (a_left / reconstructed[rows, left]).log(),
        (a_right / reconstructed[rows, right]).log(), weight).exp()

    # Shape-preserving cubic interpolation uses adjacent visible slopes.
    cubic = linear.clone()
    for row, (i, l, j, r) in enumerate(cases):
        seen = visible_mask[row].nonzero().flatten().tolist()
        pos = seen.index(l)
        if pos == 0 or pos + 2 >= len(seen):
            continue
        knots = seen[pos-1:pos+3]
        lengths = waves[knots].diff()
        slopes = measured[i, knots].diff() / lengths
        derivatives = []
        for k in (0, 1):
            d0, d1 = slopes[k:k+2]
            h0, h1 = lengths[k:k+2]
            w0, w1 = 2*h1+h0, h1+2*h0
            derivatives.append((w0+w1)/(w0/d0+w1/d1) if d0*d1 > 0 else 0)
        t = weight[row]
        cubic[row] = ((2*t**3-3*t**2+1)*a_left[row] + (-2*t**3+3*t**2)*a_right[row]
                      + (t**3-2*t**2+t)*lengths[1]*derivatives[0]
                      + (t**3-t**2)*lengths[1]*derivatives[1])

    candidates = {"cvae": before, "linear": linear, "log_linear": log_linear, "cubic": cubic,
                  "cvae_residual_linear": residual, "cvae_residual_log": log_residual}
    for name in ("cubic", "cvae_residual_linear", "cvae_residual_log"):
        candidates[f"blend_{name}"] = (linear + candidates[name]) / 2
    features = torch.stack([before-linear, cubic-linear, log_linear-linear,
                            left_residual, right_residual, left_gap, right_gap, weight,
                            a_left, a_right, (a_right-a_left)/(left_gap+right_gap)], dim=1)
    band_code = torch.nn.functional.one_hot(band, len(waves)).float()
    return {"candidates": candidates, "features": features, "band_code": band_code,
            "target": measured[sample, band], "band": band, "sample": sample,
            "type": labels[sample].argmax(1)}


def add_learned_corrections(data):
    train = data["train"]
    mean = train["features"].mean(0)
    scale = train["features"].std(0).clamp_min(1e-6)
    designs = {}
    for name, cases in data.items():
        f = (cases["features"] - mean) / scale
        kind = cases["type"].float()[:, None]
        bands = cases["band_code"]
        designs[name] = torch.cat([torch.ones_like(kind), kind, f, kind*f, bands,
                                  bands * f[:, :1], bands * f[:, 1:2]], dim=1).double()
    x = designs["train"]
    outcome = (train["target"] - train["candidates"]["linear"]).double()
    identity = torch.eye(x.shape[1], dtype=x.dtype)
    identity[0, 0] = 0
    for penalty in (0.1, 1, 10, 100):
        weights = torch.linalg.solve(x.T @ x + penalty * identity, x.T @ outcome)
        for name, cases in data.items():
            prediction = cases["candidates"]["linear"] + (designs[name] @ weights).float()
            cases["candidates"][f"ridge_{penalty:g}"] = prediction.clamp_min(0)


def metrics(pred, target):
    e = pred - target
    return {"count": len(e), "mae": float(e.abs().mean()), "rmse": float(e.square().mean().sqrt()),
            "median_absolute_error": float(e.abs().median()),
            "fraction_below_0.001": float((e.abs() < 0.001).float().mean())}


def main():
    torch.set_num_threads(2)
    model, ckpt = load_model(pilot.MODEL_DIR / "absorption_cvae_low_mae.pt")
    pilot.WAVES = ckpt["waves"]
    validation = set(ckpt["validation_cruises"])
    groups = {"train": [], "validation": [], "test": []}
    for row in pilot.load_records():
        group = "test" if row["split"] == "test" else "validation" if row["cruise"] in validation else "train"
        groups[group].append(row)
    cruises = [{row["cruise"] for row in rows} for rows in groups.values()]
    assert sum(map(len, cruises)) == len(set.union(*cruises))
    data = {name: hidden_cases(model, ckpt, rows) for name, rows in groups.items()}
    add_learned_corrections(data)
    dev = data["validation"]
    validation_scores = {name: metrics(pred, dev["target"]) for name, pred in dev["candidates"].items()}
    selected = min(validation_scores, key=lambda name: validation_scores[name]["mae"])
    test = data["test"]
    assert len(test["target"]) == 765
    result = {"selected_on_validation": selected, "validation": validation_scores,
              "test": {name: metrics(test["candidates"][name], test["target"])
                       for name in dict.fromkeys(("linear", "cvae", selected))},
              "test_by_band": {}}
    corrected = test["candidates"][selected]
    for j, wave in enumerate(ckpt["waves"]):
        at_band = test["band"] == j
        if at_band.any():
            result["test_by_band"][wave] = {
                "cvae": metrics(test["candidates"]["cvae"][at_band], test["target"][at_band]),
                selected: metrics(corrected[at_band], test["target"][at_band]),
            }
    (pilot.OUT_DIR / "absorption_hidden_band_correction.json").write_text(json.dumps(result, indent=2))
    with (pilot.OUT_DIR / "absorption_hidden_band_predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["sample_id", "cruise", "wavelength_nm", "measurement_per_m",
                         "cvae_per_m", "linear_per_m", f"selected_{selected}_per_m"])
        for i, (sample, band) in enumerate(zip(test["sample"], test["band"])):
            record = groups["test"][sample]
            writer.writerow([record["id"], record["cruise"], ckpt["waves"][band],
                             test["target"][i].item(), test["candidates"]["cvae"][i].item(),
                             test["candidates"]["linear"][i].item(), corrected[i].item()])
    print(selected, json.dumps(result["test"], indent=2))
    print("validation", {key: round(value["mae"], 6) for key, value in validation_scores.items()})


if __name__ == "__main__":
    main()
