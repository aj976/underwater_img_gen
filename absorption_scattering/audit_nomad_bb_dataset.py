"""Independently audit the supplied NOMAD workbooks and combined optics export."""
import csv
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as etree
from zipfile import ZipFile

import build_nomad_bb_dataset as builder

HERE = Path(__file__).resolve().parent
DATASETS = HERE.parents[1] / "datasets"
DOWNLOADS = Path("C:/Users/Lenovo/Downloads")
NAMES = ("nomad_seawifs_v1.3_2005262", "nomad_seabass_v2.a_2008200")
FINAL = builder.OUTPUT
NS = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def read_nomad(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        for line in file:
            if line.startswith("/fields="):
                fields = [name.strip() for name in line.strip()[8:].split(",")]
            if line.strip() == "/end_header":
                break
        rows = [row for row in csv.reader(file) if row]
    return fields, rows


def workbook_rows(path):
    with ZipFile(path) as archive:
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = etree.fromstring(archive.read("xl/sharedStrings.xml"))
            shared = ["".join(si.itertext()) for si in root]
        doc = etree.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        for row in doc.findall(".//x:sheetData/x:row", NS):
            values = {}
            for cell in row:
                index = 0
                for c in cell.get("r"):
                    if not c.isalpha():
                        break
                    index = 26 * index + ord(c) - ord("A") + 1
                kind = cell.get("t")
                value = cell.findtext("x:v", "", NS)
                if kind == "s":
                    value = shared[int(value)]
                if kind == "inlineStr":
                    value = "".join(t.text or "" for t in cell.findall(".//x:t", NS))
                values[index] = value
            yield [values.get(i, "") for i in range(1, max(values, default=0) + 1)]


def equivalent(expected, actual):
    if expected.strip() == actual.strip():
        return True
    try:
        a, b = Decimal(expected), Decimal(actual)
    except InvalidOperation:
        return False
    return math.isclose(float(a), float(b), rel_tol=1e-13, abs_tol=1e-15)


def positive(value):
    if value in ("", None):
        return 0.0
    value = float(value)
    return value if math.isfinite(value) and value > 0 else 0.0


def bracket_value(wave, source):
    lower = [w for w in source if w < wave]
    upper = [w for w in source if w > wave]
    if lower and upper:
        left, right = max(lower), min(upper)
        return ((right-wave)*source[left]+(wave-left)*source[right])/(right-left)
    return 0.0


def main():
    errors = Counter()
    examples = defaultdict(list)
    report = {}

    def check(condition, key, detail=""):
        if not condition:
            errors[key] += 1
            if len(examples[key]) < 5:
                examples[key].append(detail)

    nomad_sources = []
    for name in NAMES:
        fields, raw = read_nomad(DATASETS/"nomad"/f"{name}.txt")
        worksheet = workbook_rows(DOWNLOADS/f"{name}.xlsx")
        check(next(worksheet) == fields, "workbook header", name)
        excel = list(worksheet)
        check(len(excel) == len(raw), "workbook row count", name)
        checked = 0
        missing_to_blank = 0
        for line, (source_row, excel_row) in enumerate(zip(raw, excel), 2):
            check(len(source_row) == len(excel_row) == len(fields), "workbook row width", (name,line))
            for column, original, saved in zip(fields, source_row, excel_row):
                blank_from_missing = original.strip() == "-999" and saved == ""
                missing_to_blank += blank_from_missing
                check(blank_from_missing or equivalent(original,saved), "workbook/source cell", (name,line,column,original,saved))
                checked += 1
        report[name] = dict(records=len(raw), fields=len(fields), cells_checked=checked, missing_to_blank=missing_to_blank)
        nomad_sources.append({row[fields.index("id")]:dict(zip(fields,row)) for row in raw})
    v1, v2 = nomad_sources
    wh = {}
    for family, alias in (("a","a"),("b","b"),("k","kd")):
        for record in records(DATASETS/"williamson_hollins_2022"/f"op_STEP_5_{family}.csv"):
            key = "WH:"+record["Campaign_Num"], f"{alias}{record['CENTWAVE']}"
            wh[key] = positive(record["Val"])

    meta = json.loads((FINAL/"optics_masked_metadata.json").read_text())
    families = meta["wavelengths_nm"]
    final = records(FINAL/"optics_masked.csv")
    legacy = {row["sample_id"]:row for row in records(builder.SOURCE)}
    ids = [row["sample_id"] for row in final]
    check(len(ids)==len(set(ids))==len(legacy) and set(ids)==set(legacy), "sample IDs")
    omitted = {"year","month","day","hour","minute","second","latitude","longitude","campaign_time"}
    check(not omitted.intersection(final[0]), "omitted metadata")
    valid_counts = Counter()
    coverage = defaultdict(Counter)
    spectral_checks = 0
    source_checks = 0
    scattering_counts = Counter()
    shared = set(final[0]) & set(next(iter(legacy.values())))
    changed = {"scattering_source","scattering_basis","scattering_reference"}
    changed |= {f"{root}{w}" for w in families["s"] for root in ("s","mask_s","mask_s_target","s_origin")}
    for row in final:
        sid, source, kind = (row[k] for k in ("sample_id","source","jerlov_type"))
        old = legacy[sid]
        for key in shared - changed:
            check(row[key] == old[key], "other fields preserved", (sid,key))
        available = v2.get(row["nomad_id"]) if source == "NOMAD" else None
        if source == "NOMAD":
            check(available is not None, "NOMAD ID in v2.a", sid)
            check((row["in_v1_seawifs"].lower()=="true") == (row["nomad_id"] in v1),
                  "v1.3 membership", sid)
            check(row["scattering_quantity"]=="backscattering_used_as_total", "quantity provenance", sid)
            expected_native = {w:positive(available.get(f"bbr{w}")) for w in families["bbr"]}
        else:
            check(row["scattering_quantity"]=="total_scattering", "quantity provenance", sid)
            expected_native = {w:wh.get((sid,f"b{w}"),0) for w in families["b"]}
        expected_native = {w:v for w,v in expected_native.items() if v>0}

        for family, waves in families.items():
            for wave in waves:
                field = f"{family}{wave}"
                value, mask = float(row[field]), row[f"mask_{field}"]
                check(mask in ("0","1") and math.isfinite(value) and
                      ((mask=="0" and value==0) or (mask=="1" and value>0)), "spectral mask", (sid,field))
                valid_counts[family] += mask=="1"
                spectral_checks += 1
                if family=="s":
                    continue
                wanted = positive(available.get(field)) if available is not None else wh.get((sid,field),0)
                check(value==wanted, "native coefficient/source", (sid,field,value,wanted))
                source_checks += 1

        stats = coverage[source,kind]
        stats["rows"] += 1
        target_count = 0
        for w in families["s"]:
            origin = row[f"s_origin{w}"]
            v = float(row[f"s{w}"])
            target = row[f"mask_s_target{w}"]
            if w in expected_native:
                expected = expected_native[w]
                expected_tag = "nomad_bbr_native" if source=="NOMAD" else "campaign_native"
                expected_target = "1"
            else:
                expected = bracket_value(w,expected_native) if w in (450,550,650) else 0.0
                expected_tag = ("nomad_bbr_interpolated" if source=="NOMAD" else "campaign_interpolated") if expected else "missing"
                expected_target = "1" if expected and source=="Williamson-Hollins" else "0"
            check(math.isclose(v,expected,rel_tol=1e-13,abs_tol=1e-15) and origin==expected_tag and
                  target==expected_target, "scattering value/provenance/target", (sid,w,v,expected,origin,expected_tag,target,expected_target))
            if source=="Williamson-Hollins":
                for field in (f"s{w}",f"mask_s{w}",f"mask_s_target{w}",f"s_origin{w}"):
                    if field in old:
                        check(row[field]==old[field],"Williamson scattering preserved",(sid,field))
            scattering_counts[source,origin] += 1
            stats["usable_cells"] += row[f"mask_s{w}"]=="1"
            target_count += target=="1"
        stats["rows_with_targets"] += target_count>0
        stats["target_cells"] += target_count

    check({(r["source"],r["jerlov_type"]): {k:v for k,v in r.items() if k not in ("source","jerlov_type")}
           for r in meta["coverage"]} == dict(coverage), "coverage metadata")
    for family, waves in families.items():
        expected = {"bands":len(waves),"valid_cells":valid_counts[family]}
        check(meta["valid_cells_by_family"][family]==expected,"band metadata",family)
    check(meta["records"]==len(final),"record metadata")
    split = records(HERE.parent/"data/initial_cvae_split.csv")
    by_id = {row["sample_id"]:row for row in final}
    cruises = defaultdict(set)
    for entry in split:
        row = by_id.get(entry["sample_id"],{})
        check(all(row.get(key)==entry[key] for key in ("source","jerlov_type","cruise_group")), "split metadata",entry["sample_id"])
        cruises[entry["split"]].add(entry["cruise_group"])
    check(not cruises["train_dev"] & cruises["test"], "cruise leakage")

    # Rebuild in a temporary directory and verify the shipped files byte for byte.
    with TemporaryDirectory(dir=HERE) as temp:
        builder.OUTPUT = Path(temp)
        builder.main()
        for name in ("optics_masked.csv","optics_masked_metadata.json"):
            check((FINAL/name).read_bytes()==(builder.OUTPUT/name).read_bytes(), "reproducibility",name)
    report.update(rows=len(final), columns=len(final[0]), spectral_value_mask_checks=spectral_checks,
                  native_source_checks=source_checks, split_rows=len(split),
                  scattering_by_origin={f"{s}|{o}":n for (s,o),n in scattering_counts.items()},
                  errors=dict(errors), examples=dict(examples),
                  coverage=meta["coverage"])
    (FINAL/"verification.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({key:value for key,value in report.items() if key!="coverage"},indent=2))
    if errors:
        raise SystemExit(1)


if __name__=="__main__":
    main()

