"""Build the masked table using the project's combined scattering convention."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "combined_optics" / "masked"
SOURCE = DATA / "optics_masked.csv"
OUTPUT = DATA / "nomad_bb_scattering"
OMITTED_FIELDS = {"year", "month", "day", "hour", "minute", "second",
                  "latitude", "longitude", "campaign_time"}


def interpolate(wave, observed):
    for (left, low), (right, high) in zip(observed, observed[1:]):
        if left < wave < right:
            return low + (high - low) * (wave - left) / (right - left)
    return None


def main():
    original = json.loads((DATA / "optics_masked_metadata.json").read_text(encoding="utf-8-sig"))
    families = original["wavelengths_nm"]
    legacy_waves = set(families["s"])
    waves = sorted(legacy_waves | set(families["bbr"]))
    with SOURCE.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        fields = list(reader.fieldnames)
        source = list(reader)
    extra = ["scattering_quantity"]
    for w in waves:
        extra.extend(key for key in (f"s{w}", f"mask_s{w}", f"mask_s_target{w}", f"s_origin{w}") if key not in fields)
    scattering_fields = {"scattering_source", "scattering_basis", "scattering_reference"}
    scattering_fields.update(key for w in waves for key in
                             (f"s{w}", f"mask_s{w}", f"mask_s_target{w}", f"s_origin{w}"))
    outcomes = []
    coverage = {}
    for raw in source:
        row = raw.copy()
        for w in sorted(set(waves) - legacy_waves):
            row.update({f"s{w}": "0", f"mask_s{w}": "0", f"mask_s_target{w}": "0", f"s_origin{w}": "missing"})
        if row["source"] == "NOMAD":
            row.update(scattering_quantity="backscattering_used_as_total",
                       scattering_source="NOMAD",
                       scattering_basis="Original NOMAD bbr used as total scattering by experiment convention",
                       scattering_reference="https://seabass.gsfc.nasa.gov/wiki/NOMAD")
            native = {w: float(raw[f"bbr{w}"]) for w in families["bbr"] if raw[f"mask_bbr{w}"] == "1"}
            observed = sorted(native.items())
            for w in waves:
                value = native.get(w)
                origin = "nomad_bbr_native" if value is not None else "missing"
                if value is None and w in (450, 550, 650):
                    value = interpolate(w, observed)
                    if value is not None:
                        origin = "nomad_bbr_interpolated"
                row.update({f"s{w}": value if value is not None else "0",
                            f"mask_s{w}": int(value is not None),
                            f"mask_s_target{w}": int(w in native),
                            f"s_origin{w}": origin})
                if w in native:
                    assert row[f"s{w}"] == float(raw[f"bbr{w}"])
        elif row["source"] == "Williamson-Hollins":
            row["scattering_quantity"] = "total_scattering"
            assert all(row[key] == raw[key] for key in raw)
        else:
            raise ValueError(f"Unexpected source {row['source']}")
        assert not any(row[f"s_origin{w}"] == "type_modeled" for w in waves)
        assert all(row[key] == raw[key] for key in raw.keys() - scattering_fields)
        key = (row["source"], row["jerlov_type"])
        counts = coverage.setdefault(key, Counter())
        counts["rows"] += 1
        targets = sum(int(row[f"mask_s_target{w}"]) for w in waves)
        counts["rows_with_targets"] += targets > 0
        counts["target_cells"] += targets
        counts["usable_cells"] += sum(int(row[f"mask_s{w}"]) for w in waves)
        outcomes.append({key: value for key, value in row.items() if key not in OMITTED_FIELDS})

    metadata = dict(original, wavelengths_nm=dict(families, s=waves))
    for key in ("scattering_campaign_target_cells", "s_origin", "cvae_use", "patch_use", "note"):
        metadata.pop(key, None)
    metadata.update(
        source_file=SOURCE.name, source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        scattering_rule="NOMAD s is original bbr used as total scattering by experiment convention. Williamson & Hollins s retains campaign total scattering.",
        s_origin="nomad_bbr_native, nomad_bbr_interpolated, campaign_native, campaign_interpolated, missing",
        omitted_fields=sorted(OMITTED_FIELDS),
        cvae_use="mask_s_target marks native original NOMAD bbr and existing W&H campaign targets. mask_s also includes interpolated NOMAD display anchors.",
    )
    metadata["valid_cells_by_family"] = dict(original["valid_cells_by_family"])
    metadata["valid_cells_by_family"]["s"] = dict(
        bands=len(waves), valid_cells=sum(c["usable_cells"] for c in coverage.values()))
    metadata["coverage"] = [dict(source=src, jerlov_type=t, **counts) for (src,t),counts in sorted(coverage.items())]
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / "optics_masked.csv").open("w", newline="", encoding="utf-8") as file:
        export_fields = [key for key in fields + extra if key not in OMITTED_FIELDS]
        writer = csv.DictWriter(file, fieldnames=export_fields)
        writer.writeheader()
        writer.writerows(outcomes)
    (OUTPUT / "optics_masked_metadata.json").write_text(json.dumps(metadata, indent=2),encoding="utf-8")
    assert len(outcomes) == len(source)
    for key in (("NOMAD","II"),("NOMAD","III"),("Williamson-Hollins","II"),("Williamson-Hollins","III")):
        print(*key, dict(coverage[key]))
    print("Rows:", len(outcomes), "Scattering bands:", len(waves))


if __name__ == "__main__":
    main()



