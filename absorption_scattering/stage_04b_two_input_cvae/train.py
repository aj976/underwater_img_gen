"""Train a CVAE encoder with absorption and scattering inputs and test its free draws."""
import copy
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STAGES = HERE.parent
sys.path.insert(0, str(STAGES / "stage_04_joint_generation"))
from train_joint import (ABS, CHECKPOINT, SEED, energy, fit, load_head, load_model,
                         masked_mean, physical, pilot, read_csv, remap, scattering, write_csv)

import numpy as np
import torch

OUT = HERE / "results"
STAGE2 = STAGES / "stage_02_baselines" / "results"
STAGE4 = STAGES / "stage_04_joint_generation" / "results"


class OpticalCVAE(torch.nn.Module):
    def __init__(self, absorption_model, scattering_head, bands):
        super().__init__()
        self.absorption = copy.deepcopy(absorption_model)
        self.scattering_input = torch.nn.Linear(2 * bands, self.absorption.mean.in_features, bias=False)
        torch.nn.init.zeros_(self.scattering_input.weight)
        self.scattering_head = scattering_head
        for layer in (self.absorption.mean, self.absorption.logvar, self.absorption.decoder[-1]):
            layer.requires_grad_(True)

    def encode(self, a, am, b, bm, label):
        hidden = self.absorption.encoder(torch.cat((a, am, label), dim=1))
        hidden = hidden + self.scattering_input(torch.cat((b, bm), dim=1))
        return self.absorption.mean(hidden), self.absorption.logvar(hidden).clamp(-8, 8)


def fit_model(original, ckpt, records, manifest, assigned=None, weak_weight=0.0):
    val_cruises = set(ckpt["validation_cruises"])
    training = [r for r in records if r["split"] == "train_dev" and r["cruise"] not in val_cruises]
    validation = [r for r in records if r["split"] == "train_dev" and r["cruise"] in val_cruises]
    train_ids = {r["id"] for r in training}
    paired = [r for r in manifest if r["sample_id"] in train_ids]
    waves = sorted({w for r in paired for w in r["b_nm"]})
    bw = torch.tensor(waves, dtype=torch.float32)

    def absorption_tensors(rows):
        return pilot.tensors(rows, ckpt["center"], ckpt["scale"])

    a, am, labels, measured = absorption_tensors(training)
    va, vam, vlabels, vmeasured = absorption_tensors(validation)
    weak_waves = torch.tensor([450., 550., 650.])
    weak_targets = torch.ones(len(training), len(weak_waves))
    weak_rows = torch.zeros(len(training), dtype=torch.bool)
    if weak_weight:
        for i, row in enumerate(training):
            if row["id"] in assigned:
                weak_targets[i] = torch.tensor(assigned[row["id"]])
                weak_rows[i] = True
        if not weak_rows.any():
            raise ValueError("No eligible assigned scattering targets in training")
    lookup = {r["id"]: i for i,r in enumerate(training)}
    paired_indices = [lookup[r["sample_id"]] for r in paired]
    b = torch.ones(len(training), len(waves))
    bm = torch.zeros_like(b)
    for row,i in zip(paired,paired_indices):
        columns = [waves.index(w) for w in row["b_nm"]]
        b[i,columns] = torch.tensor(row["b_per_m"])
        bm[i,columns] = 1
    log_b = b.log()
    counts = bm.sum(0)
    bcenter = (log_b*bm).sum(0)/counts
    bscale = ((((log_b-bcenter)**2*bm).sum(0)/counts).sqrt()).clamp_min(.1)
    normalized_b = ((log_b-bcenter)/bscale)*bm
    with torch.no_grad():
        hidden = original.encoder(torch.cat((a,am,labels),dim=1))
        means = original.mean(hidden).numpy()
    head_fit = fit(paired, {r["sample_id"]: means[lookup[r["sample_id"]]] for r in paired}, .3)
    head,zcenter,zscale = load_head(dict(zip(("center","scale","weights"),head_fit)))
    model = OpticalCVAE(original,head,len(waves))
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=.0003)
    pidx = torch.tensor(paired_indices)
    weights = []
    for row in paired:
        same_type = [r for r in paired if r["type"] == row["type"]]
        cruises = {r["cruise"] for r in same_type}
        count = sum(r["cruise"] == row["cruise"] for r in same_type)
        weights.append(1/(2*len(cruises)*count))
    weights = torch.tensor(weights)
    vapor = torch.zeros(len(va),len(waves))

    def validation_mae():
        with torch.no_grad():
            z,_ = model.encode(va,vam,vapor,vapor,vlabels)
            value = physical(model.absorption.generate(z,vlabels),ckpt["center"],ckpt["scale"])
            return float(masked_mean((value-vmeasured).abs(),vam))

    def reconstruction(indices, retain_scattering):
        # On paired rows the encoder sees both spectra, or a deliberately hidden scattering input.
        mu,lv = model.encode(a[indices],am[indices],normalized_b[indices]*retain_scattering,
                             bm[indices]*retain_scattering,labels[indices])
        z = mu + (.5*lv).exp()*torch.randn_like(mu)
        estimate = model.absorption.generate(z,labels[indices])
        loss_a = masked_mean((estimate-a[indices]).square(),am[indices])
        value = physical(estimate,ckpt["center"],ckpt["scale"])
        loss_a += 20*masked_mean((value-measured[indices]).abs(),am[indices])
        kl = -.5*(1+lv-mu.square()-lv.exp()).sum(1).mean()
        return z,loss_a + .005*kl

    start_mae = validation_mae()
    history = []
    best = None
    for epoch in range(1,81):
        for idx in torch.randperm(len(training)).split(32):
            single_z, single_loss = reconstruction(idx,0)
            keep = (torch.rand(len(pidx),1) >= .25).float()
            pair_z,pair_loss = reconstruction(pidx,keep)
            prediction = scattering(model.scattering_head,pair_z,labels[pidx],bw,zcenter,zscale)
            error = (prediction.log()-log_b[pidx]).square()
            loss_b = (((error*bm[pidx]).sum(1)/bm[pidx].sum(1))*weights).sum()
            loss = single_loss + .25*pair_loss + .25*loss_b
            if weak_weight:
                applicable = weak_rows[idx]
                if applicable.any():
                    weak_pred = scattering(model.scattering_head, single_z[applicable],
                                           labels[idx][applicable], weak_waves, zcenter, zscale)
                    weak_loss = (weak_pred.log() - weak_targets[idx][applicable].log()).square().mean()
                    loss = loss + weak_weight * weak_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = validation_mae()
        history.append(dict(epoch=epoch, validation_absorption_mae=val, paired_log_scattering_mse=float(loss_b.detach())))
        if val <= start_mae*1.05:
            best = (epoch,copy.deepcopy(model.state_dict()))
    if best is None:
        raise RuntimeError("No epoch met the declared absorption validation guard")
    model.load_state_dict(best[1])
    settings = dict(weak_weight=weak_weight,
                    weak_training_by_type={t: int((weak_rows & labels[:,i].bool()).sum())
                                           for i,t in enumerate(("II","III"))},
                    scattering_waves=waves, scattering_input_center=bcenter, scattering_input_scale=bscale,
                    latent_center=zcenter, latent_scale=zscale, epoch=best[0],
                    validation_absorption_mae=validation_mae(), validation_guard=start_mae*1.05,
                    paired_training_ids=[r["sample_id"] for r in paired],
                    paired_training_by_type={t:sum(r["type"]==t for r in paired) for t in ("II","III")})
    return model,settings,history


@torch.no_grad()
def evaluate_draws(model, settings, manifest, ckpt):
    previous = read_csv(STAGE4/"by_campaign.csv")
    reference = {r["sample_id"]: r for r in previous if r["method"]=="frozen_joint"}
    exact = {}
    for row in read_csv(STAGE2/"band_predictions.csv"):
        if row["protocol"]=="held_out_test" and row["method"]=="shared_fixed":
            exact.setdefault(row["sample_id"],[]).append(int(row["wavelength_nm"]))
    sampler = json.loads((ABS/"models/absorption_cvae_low_mae_samplers.json").read_text())
    output = []
    for index,kind in enumerate(("II","III")):
        rng = torch.Generator().manual_seed(SEED+index)
        base = torch.randn(4096,ckpt["latent"],generator=rng)
        labels = torch.eye(2)[index].expand(len(base),2)
        # The matched sampler isolates the encoder change. Standard normal tests the training prior.
        samplers = {"two_input_matched_sampler":base}
        if kind=="II":
            params = sampler[kind]
            samplers["two_input_matched_sampler"] = torch.tensor(params["mean"]) + base@torch.tensor(params["cholesky"]).T
            samplers["two_input_standard_normal"] = base
        donors = [r for r in manifest if r["type"]==kind and r["split"]=="train_dev"]
        for name,z in samplers.items():
            a = physical(model.absorption.generate(z,labels),ckpt["center"],ckpt["scale"]).numpy()
            for target in (r for r in manifest if r["type"]==kind and r["split"]=="test"):
                sample_id = target["sample_id"]
                ref = reference[sample_id]
                aw,av = map(np.array,target["a"])
                valid = ((aw >= max(ckpt["waves"][0],*(d["a"][0][0] for d in donors))) &
                         (aw <= min(ckpt["waves"][-1],*(d["a"][0][-1] for d in donors))))
                aw,av = aw[valid],av[valid]
                bw = np.array(exact[sample_id])
                bv = np.interp(bw,target["b_nm"],target["b_per_m"])
                assert len(aw)==int(ref["absorption_bands"]) and len(bw)==int(ref["scattering_bands"])
                a_draws = remap(a,ckpt["waves"],aw)
                b_draws = scattering(model.scattering_head,z,labels,torch.tensor(bw,dtype=torch.float32),
                                     settings["latent_center"],settings["latent_scale"]).numpy()
                assert np.isfinite(a_draws).all() and np.isfinite(b_draws).all()
                da = float(ref["absorption_scale"])*np.sqrt(len(aw))
                db = float(ref["scattering_scale"])*np.sqrt(len(bw))
                lo,hi = np.quantile(b_draws,[.1,.9],axis=0)
                result = dict(ref,method=name,
                    joint_energy=energy(np.column_stack((a_draws/da,b_draws/db)),np.r_[av/da,bv/db]),
                    absorption_energy=energy(a_draws/np.sqrt(len(aw)),av/np.sqrt(len(aw))),
                    scattering_energy=energy(b_draws/np.sqrt(len(bw)),bv/np.sqrt(len(bw))),
                    scattering_80_coverage=float(((bv>=lo)&(bv<=hi)).mean()))
                output.append(result)
    return previous + output


def main():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    digest = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    original,ckpt = load_model(CHECKPOINT)
    pilot.WAVES = ckpt["waves"]
    manifest = json.loads((STAGE2/"paired_campaign_manifest.json").read_text())
    records = pilot.load_records()
    model,settings,history = fit_model(original,ckpt,records,manifest)
    results = evaluate_draws(model,settings,manifest,ckpt)
    summary = []
    for kind in ("II","III"):
        methods = dict.fromkeys(r["method"] for r in results if r["type"]==kind)
        for method in methods:
            group = [r for r in results if r["type"]==kind and r["method"]==method]
            cruises = sorted({r["cruise"] for r in group})
            scores = {k:float(np.mean([np.mean([float(r[k]) for r in group if r["cruise"]==c]) for c in cruises]))
                      for k in ("joint_energy","absorption_energy","scattering_energy","scattering_80_coverage")}
            summary.append(dict(type=kind,method=method,**scores))
    OUT.mkdir(exist_ok=True)
    write_csv(OUT/"by_campaign.csv",results)
    write_csv(OUT/"summary.csv",summary)
    write_csv(OUT/"training.csv",history)
    torch.save(dict(settings,model=model.state_dict(),absorption_waves=ckpt["waves"],
                    absorption_center=ckpt["center"],absorption_scale=ckpt["scale"],
                    source_sha256=digest),OUT/"two_input_cvae.pt")
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()==digest
    print({k:v for k,v in settings.items() if not isinstance(v,torch.Tensor)})
    for row in summary:
        print(row["type"],row["method"],*(round(row[k],5) for k in
              ("joint_energy","absorption_energy","scattering_energy","scattering_80_coverage")))


if __name__=="__main__":
    main()

