"""Train a joint optical generator and compare free draws on held-out cruises."""
import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ABS = PROJECT / "absorption_only"
STAGES = HERE.parent
for folder in (ABS, STAGES / "stage_02_baselines", STAGES / "stage_03_frozen_decoder"):
    sys.path.insert(0, str(folder))

import train_absorption_cvae as pilot
from compare_absorption_cvae_errors import evaluate, masked_mean, physical
from evaluate import read_csv, write_csv
from fit_absorption_samplers import load_model
from train import fit

OUT = HERE / "results"
CHECKPOINT = ABS / "models/absorption_cvae_low_mae.pt"
SEED = pilot.SEED


def scattering(head, z, types, waves, center, scale):
    features = torch.cat((types, (z-center)/scale), dim=-1)
    strength, slope = head(features).unbind(-1)
    return (strength[:, None] - slope[:, None] * (waves / 550).log()).exp()


def load_head(parameters):
    center, scale, weights = (torch.tensor(parameters[key], dtype=torch.float32)
                              for key in ("center", "scale", "weights"))
    head = torch.nn.Linear(len(center)+2, 2, bias=False)
    with torch.no_grad():
        head.weight.copy_(weights.reshape(2, -1))
    return head, center, scale


def encode(model, values, mask, types):
    hidden = model.encoder(torch.cat([values, mask, types], dim=1))
    return model.mean(hidden), model.logvar(hidden).clamp(-8, 8)


def train_joint(original, ckpt, records, paired):
    source = {row["id"]: row for row in records}
    validation_cruises = set(ckpt["validation_cruises"])
    train_rows = [r for r in records if r["split"] == "train_dev" and r["cruise"] not in validation_cruises]
    val_rows = [r for r in records if r["split"] == "train_dev" and r["cruise"] in validation_cruises]
    paired = [r for r in paired if r["split"] == "train_dev" and r["cruise"] not in validation_cruises]
    center, scale = ckpt["center"], ckpt["scale"]
    training = pilot.tensors(train_rows, center, scale)
    validation = pilot.tensors(val_rows, center, scale)
    px, pm, pt, _ = pilot.tensors([source[r["sample_id"]] for r in paired], center, scale)
    with torch.no_grad():
        means, _ = encode(original, px, pm, pt)
    initial = fit(paired, {r["sample_id"]: z.numpy() for r,z in zip(paired, means)}, .3)
    head, zcenter, zscale = load_head(dict(zip(("center","scale","weights"), initial)))
    model = copy.deepcopy(original)
    # Jointly adapt the shared mean projection and final absorption decoder layer.
    model.mean.requires_grad_(True)
    model.decoder[-1].requires_grad_(True)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad] + list(head.parameters()), lr=.0002)
    optical_waves = sorted({w for r in paired for w in r["b_nm"]})
    b_waves = torch.tensor(optical_waves, dtype=torch.float32)
    sb = torch.ones(len(paired), len(b_waves))
    sm = torch.zeros_like(sb)
    for i,r in enumerate(paired):
        columns = [optical_waves.index(w) for w in r["b_nm"]]
        sb[i,columns] = torch.tensor(r["b_per_m"])
        sm[i,columns] = 1
    weights = []
    for row in paired:
        same_type = [r for r in paired if r["type"] == row["type"]]
        cruises = {r["cruise"] for r in same_type}
        count = sum(r["cruise"] == row["cruise"] for r in same_type)
        weights.append(1/(2*len(cruises)*count))
    weights = torch.tensor(weights)
    x, m, labels, measured = training
    guard = 1.05 * evaluate(original, validation, center, scale)["mae"]
    best = None
    history = []
    for epoch in range(1,81):
        for indices in torch.randperm(len(x)).split(32):
            mu, logvar = encode(model, x[indices], m[indices], labels[indices])
            latent = mu + torch.exp(.5*logvar) * torch.randn_like(mu)
            pred = model.generate(latent, labels[indices])
            loss_a = masked_mean((pred-x[indices]).square(), m[indices])
            loss_a += 20 * masked_mean((physical(pred,center,scale)-measured[indices]).abs(), m[indices])
            kl = -.5*(1+logvar-mu.square()-logvar.exp()).sum(1).mean()
            z, _ = encode(model, px, pm, pt)
            log_error = (scattering(head,z,pt,b_waves,zcenter,zscale).log()-sb.log()).square()
            loss_b = (((log_error*sm).sum(1)/sm.sum(1))*weights).sum()
            loss = loss_a + .005*kl + .25*loss_b
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            mae = evaluate(model, validation, center, scale)["mae"]
        history.append(dict(epoch=epoch, validation_absorption_mae=mae, training_log_scattering_mse=float(loss_b.detach())))
        if mae <= guard and (best is None or history[-1]["training_log_scattering_mse"] < best[0]):
            best = (history[-1]["training_log_scattering_mse"], epoch,
                    copy.deepcopy(model.state_dict()), copy.deepcopy(head.state_dict()))
    if best is None:
        raise RuntimeError("No joint epoch satisfied the absorption validation guard")
    _, epoch, state, head_state = best
    model.load_state_dict(state)
    head.load_state_dict(head_state)
    details = dict(epoch=epoch, absorption_guard=guard, paired_training=len(paired),
                   paired_training_by_type={t:sum(r["type"] == t for r in paired) for t in ("II","III")},
                   paired_training_ids=[r["sample_id"] for r in paired])
    return model, (head,zcenter,zscale), history, details


def remap(values, source, wavelengths):
    return np.array([np.interp(wavelengths, source, row) for row in values])


def energy(draws, observed, empirical=False):
    first = np.linalg.norm(draws-observed, axis=1).mean()
    if empirical:
        spread = np.linalg.norm(draws[:,None]-draws[None,:],axis=2).mean()
    else:
        a,b = np.split(draws,2)
        spread = np.linalg.norm(a-b,axis=1).mean()
    return float(first-spread/2)


def main():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    original, ckpt = load_model(CHECKPOINT)
    digest = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    old_head = load_head(json.loads((STAGES/"stage_03_frozen_decoder/results/scattering_decoder.json").read_text()))
    stage2 = STAGES/"stage_02_baselines/results"
    manifest = json.loads((stage2/"paired_campaign_manifest.json").read_text())
    pilot.WAVES = ckpt["waves"]
    records = pilot.load_records()
    joint, joint_head, history, run = train_joint(original, ckpt, records, manifest)
    test = [r for r in records if r["split"] == "test"]
    test_data = pilot.tensors(test, ckpt["center"], ckpt["scale"])
    original_test = evaluate(original,test_data,ckpt["center"],ckpt["scale"])
    with torch.no_grad():
        joint_test = evaluate(joint,test_data,ckpt["center"],ckpt["scale"])
    combined = []
    a_waves = ckpt["waves"]
    exact = {}
    for row in read_csv(stage2/"band_predictions.csv"):
        if row["protocol"] == "held_out_test" and row["method"] == "shared_fixed":
            exact.setdefault(row["sample_id"],[]).append(int(row["wavelength_nm"]))
    samplers = json.loads((ABS/"models/absorption_cvae_low_mae_samplers.json").read_text())
    deployed, deployed_ckpt = load_model(ABS/"models/absorption_cvae_pilot.pt")
    conditional = []
    test_indices = {row["id"]: i for i, row in enumerate(test)}
    with torch.no_grad():
        for index,kind in enumerate(("II","III")):
            rng = torch.Generator().manual_seed(SEED+index)
            noise = torch.randn(4096,6,generator=rng)
            labels = torch.eye(2)[index].expand(len(noise),2)
            if kind == "II":
                params = samplers[kind]
                noise = torch.tensor(params["mean"]) + noise @ torch.tensor(params["cholesky"]).T
            prior_a = physical(original.generate(noise,labels),ckpt["center"],ckpt["scale"]).numpy()
            deployed_a = prior_a
            if kind == "III":
                pilot_noise = torch.randn(4096,deployed_ckpt["latent"],generator=rng)
                deployed_a = physical(deployed.generate(pilot_noise,labels),deployed_ckpt["center"],deployed_ckpt["scale"]).numpy()
            for target in (r for r in manifest if r["type"] == kind and r["split"] == "test"):
                donors = [r for r in manifest if r["type"] == kind and r["split"] == "train_dev"]
                aw,av = target["a"]
                lower = max(a_waves[0], *(d["a"][0][0] for d in donors))
                upper = min(a_waves[-1], *(d["a"][0][-1] for d in donors))
                aw,av = map(np.array,(aw,av))
                valid = (aw>=lower)&(aw<=upper)
                aw,av = aw[valid],av[valid]
                bw = np.array(exact[target["sample_id"]])
                bv = np.interp(bw,target["b_nm"],target["b_per_m"])
                donor_a = np.array([np.interp(aw,*d["a"]) for d in donors])
                donor_b = np.array([np.interp(bw,d["b_nm"],d["b_per_m"]) for d in donors])
                fixed = np.interp(bw,[450,550,650],[.183,.173,.153])
                type_mean = donor_b.mean(0)
                candidates = {"empirical_pairs": (donor_a, donor_b),
                              "deployed_fixed": (remap(deployed_a,a_waves,aw), np.tile(fixed,(4096,1))),
                              "deployed_type_mean": (remap(deployed_a,a_waves,aw), np.tile(type_mean,(4096,1)))}
                for key,model,head in (("frozen_joint",original,old_head),("fine_tuned_joint",joint,joint_head)):
                    a = physical(model.generate(noise,labels),ckpt["center"],ckpt["scale"]).numpy()
                    b = scattering(head[0],noise,labels,torch.tensor(bw,dtype=torch.float32),*head[1:]).numpy()
                    candidates[key] = (remap(a,a_waves,aw),b)
                # Use development-only typical coefficients to balance the two optical properties.
                a_scale,b_scale = np.median(donor_a),np.median(donor_b)
                denom_a,denom_b = a_scale*np.sqrt(len(aw)),b_scale*np.sqrt(len(bw))
                for name,(a,b) in candidates.items():
                    assert np.isfinite(a).all() and np.isfinite(b).all()
                    empirical = name == "empirical_pairs"
                    pairs = np.column_stack((a/denom_a,b/denom_b))
                    lower_b,upper_b = np.quantile(b,[.1,.9],axis=0)
                    combined.append(dict(type=kind,cruise=target["cruise"],sample_id=target["sample_id"],
                        method=name,absorption_bands=len(aw),scattering_bands=len(bw),
                        absorption_scale=a_scale,scattering_scale=b_scale,
                        joint_energy=energy(pairs,np.r_[av/denom_a,bv/denom_b],empirical),
                        absorption_energy=energy(a/np.sqrt(len(aw)),av/np.sqrt(len(aw)),empirical),
                        scattering_energy=energy(b/np.sqrt(len(bw)),bv/np.sqrt(len(bw)),empirical),
                        scattering_80_coverage=float(((bv>=lower_b)&(bv<=upper_b)).mean())))
        for target in (r for r in manifest if r["split"] == "test"):
            i = test_indices[target["sample_id"]]
            x, mask, labels, _ = (values[i:i+1] for values in test_data)
            waves = torch.tensor(exact[target["sample_id"]], dtype=torch.float32)
            observed = np.interp(waves.numpy(),target["b_nm"],target["b_per_m"])
            for name, model, head in (("frozen_joint",original,old_head),("fine_tuned_joint",joint,joint_head)):
                latent, _ = encode(model,x,mask,labels)
                predicted = scattering(head[0],latent,labels,waves,*head[1:]).numpy()[0]
                error = predicted-observed
                conditional.append(dict(type=target["type"],cruise=target["cruise"],
                    sample_id=target["sample_id"],method=name,mae=float(np.abs(error).mean()),
                    rmse=float(np.sqrt(np.mean(error**2)))))
    summary = []
    for kind in ("II","III"):
        for method in dict.fromkeys(r["method"] for r in combined):
            group = [r for r in combined if r["method"] == method and r["type"] == kind]
            cruises = sorted({r["cruise"] for r in group})
            metrics = {k:float(np.mean([np.mean([r[k] for r in group if r["cruise"] == c]) for c in cruises]))
                       for k in ("joint_energy","absorption_energy","scattering_energy","scattering_80_coverage")}
            summary.append(dict(type=kind,method=method,**metrics))
    OUT.mkdir(exist_ok=True)
    write_csv(OUT/"by_campaign.csv",combined)
    write_csv(OUT/"conditional_scattering.csv",conditional)
    write_csv(OUT/"summary.csv",summary)
    write_csv(OUT/"training.csv",history)
    run.update(original_absorption_test=original_test,joint_absorption_test=joint_test,source_sha256=digest)
    (OUT/"run.json").write_text(json.dumps(run,indent=2))
    torch.save({**ckpt,"state":joint.state_dict(),"scattering":joint_head[0].state_dict(),
                "scattering_center":joint_head[1],"scattering_scale":joint_head[2]},OUT/"joint_candidate.pt")
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() == digest
    print(run)
    for row in summary:
        print(row["type"],row["method"],*(round(row[k],5) for k in
              ("joint_energy","absorption_energy","scattering_energy","scattering_80_coverage")))


if __name__ == "__main__":
    main()

