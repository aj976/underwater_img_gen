"""Train only a shared source-conditioned scattering decoder on frozen absorption latents."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
STAGES = HERE.parent
PROJECT = HERE.parents[1]
sys.path.insert(0,str(STAGES/"stage_07_shared_source_cvae"))
from train_shared import (CHECKPOINT, SEED, SOURCES, STAGE2, TYPES, SharedCVAE, generation_view,
                          load_model, nomad_evaluation, pilot, read_csv, read_targets,
                          references, summarize, tensorize, two_input, write_csv)
from train_joint import scattering

OUT = HERE/"results"


def train_decoder(original, ckpt, records, paired, sources, use_nomad):
    rows = [r for r in paired if r["split"]=="train_dev" and
            (r["source"]=="Williamson-Hollins" or use_nomad)]
    record_by_id = {r["id"]:r for r in records}
    absorption, mask, kind, _, source = tensorize(
        [record_by_id[r["sample_id"]] for r in rows],ckpt,sources)
    with torch.no_grad():
        latent = original.mean(original.encoder(torch.cat((absorption,mask,kind),dim=1)))
    waves = sorted({w for r in rows for w in r["b_nm"]})
    log_wave = torch.tensor(waves,dtype=torch.float32).div(550).log()
    observed = torch.zeros(len(rows),len(waves))
    valid = torch.zeros_like(observed)
    weights = torch.zeros(len(rows))
    for i,row in enumerate(rows):
        indices = [waves.index(w) for w in row["b_nm"]]
        observed[i,indices] = torch.tensor(row["b_per_m"]).log()
        valid[i,indices] = 1
        peers = [r for r in rows if (r["source"],r["type"])==(row["source"],row["type"])]
        cruises = {r["cruise"] for r in peers}
        same_cruise = sum(r["cruise"]==row["cruise"] for r in peers)
        weights[i] = 1/((4 if use_nomad else 2)*len(cruises)*same_cruise)
    torch.manual_seed(SEED)
    model = SharedCVAE(original,len(waves),references(rows,use_nomad))
    model.requires_grad_(False)
    model.scattering_residual.requires_grad_(True)
    opt = torch.optim.Adam(model.scattering_residual.parameters(),lr=.001)
    history = []
    # Fixed schedule for both variants. The test campaigns have no role in selection.
    for step in range(1,201):
        strength,slope = model.scatter_parameters(latent,kind,source).unbind(1)
        pred = strength[:,None]-slope[:,None]*log_wave
        loss = (((pred-observed).square()*valid).sum(1)/valid.sum(1)*weights).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        history.append(dict(step=step,training_log_mse=float(loss.detach())))
    counts = {src:{kind:sum(r["source"]==src and r["type"]==kind for r in rows) for kind in TYPES}
              for src in SOURCES}
    for name,value in original.state_dict().items():
        assert torch.equal(model.absorption.state_dict()[name],value)
    return model,history,counts


@torch.no_grad()
def conditional_rows(model, original, ckpt, records, paired, sources, name):
    record_by_id = {r["id"]:r for r in records}
    scored = {}
    for row in read_csv(STAGE2/"band_predictions.csv"):
        if row["protocol"]=="held_out_test" and row["method"]=="shared_fixed":
            scored.setdefault(row["sample_id"],[]).append((float(row["wavelength_nm"]),float(row["measured"])))
    rows = []
    for target in (r for r in paired if r["split"]=="test" and r["source"]=="Williamson-Hollins"):
        sid = target["sample_id"]
        a,mask,kind,_,source = tensorize([record_by_id[sid]],ckpt,sources)
        z = original.mean(original.encoder(torch.cat((a,mask,kind),dim=1)))
        waves,measured = torch.tensor(scored[sid]).T
        view = generation_view(model,"Williamson-Hollins")
        predicted = scattering(view.scattering_head,z,kind,waves,torch.zeros_like(z[0]),torch.ones_like(z[0]))[0]
        err = predicted-measured
        rows.append(dict(type=target["type"],cruise=target["cruise"],sample_id=sid,method=name,
                         mae=float(err.abs().mean()),rmse=float(err.square().mean().sqrt())))
    return rows


def main():
    torch.set_num_threads(2)
    original,ckpt = load_model(CHECKPOINT)
    digest = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    pilot.WAVES = ckpt["waves"]
    records = pilot.load_records()
    dataset = PROJECT/"data/combined_optics/masked/nomad_bb_scattering/optics_masked.csv"
    sources = {r["sample_id"]:r["source"] for r in read_csv(dataset)}
    targets = read_targets(dataset,records)
    assert not ({r["cruise"] for r in targets if r["split"]=="test"} &
                {r["cruise"] for r in targets if r["split"]=="train_dev"})
    wh = json.loads((STAGE2/"paired_campaign_manifest.json").read_text())
    previous = read_csv(STAGES/"stage_07_shared_source_cvae/results/by_campaign.csv")
    results = list(previous)
    conditional = [r for r in read_csv(STAGES/"stage_04_joint_generation/results/conditional_scattering.csv")
                   if r["method"]=="frozen_joint"]
    settings = dict(latent_center=torch.zeros(ckpt["latent"]),latent_scale=torch.ones(ckpt["latent"]))
    runs = {}
    OUT.mkdir(exist_ok=True)
    for use_nomad in (False,True):
        name = "frozen_source_with_nomad" if use_nomad else "frozen_source_without_nomad"
        model,history,counts = train_decoder(original,ckpt,records,targets,sources,use_nomad)
        write_csv(OUT/f"{name}_training.csv",history)
        # Each standalone artifact depends on the checksum-verified frozen absorption checkpoint.
        torch.save(dict(head=model.scattering_residual.state_dict(),reference=model.reference,
                        absorption_source_sha256=digest,steps=200),OUT/f"{name}.pt")
        runs[name] = dict(scattering_training_records=counts,steps=200)
        for row in two_input.evaluate_draws(generation_view(model,"Williamson-Hollins"),settings,wh,ckpt):
            if row["method"].startswith("two_input"):
                suffix = "_standard_normal" if row["method"].endswith("standard_normal") else ""
                results.append(dict(test_source="Williamson-Hollins",**dict(row,method=name+suffix)))
        candidate = {name:(generation_view(model,"NOMAD"),settings)}
        results.extend(row for row in nomad_evaluation(candidate,original,ckpt,targets,wh) if row["method"]==name)
        conditional.extend(conditional_rows(model,original,ckpt,records,targets,sources,name))
    summary = summarize(results)
    write_csv(OUT/"summary.csv",summary)
    write_csv(OUT/"by_campaign.csv",results)
    write_csv(OUT/"conditional_scattering.csv",conditional)
    cruise_rows = [dict(cruise=cruise,**row) for cruise in sorted({r["cruise"] for r in results})
                   for row in summarize([r for r in results if r["cruise"]==cruise])]
    write_csv(OUT/"by_cruise.csv",cruise_rows)
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()==digest
    runs.update(absorption_source_sha256=digest,dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest())
    (OUT/"runs.json").write_text(json.dumps(runs,indent=2))
    print(runs)
    for row in summary:
        if row["method"].startswith("frozen_source"):
            print(row["test_source"],row["type"],row["method"],round(row["joint_energy"],6),
                  round(row["scattering_energy"],6),round(row["scattering_80_coverage"],3))
    print(*conditional,sep="\n")


if __name__=="__main__":
    main()
