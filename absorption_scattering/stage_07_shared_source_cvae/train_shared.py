"""Compare shared, source-conditioned CVAEs with and without NOMAD bbr supervision."""
import copy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
STAGES = HERE.parent
PROJECT = HERE.parents[1]
sys.path.insert(0,str(STAGES/"stage_06_verified_bbr"))
from train_verified import (CHECKPOINT, SEED, STAGE2, nomad_evaluation, pilot, physical,
                            read_csv, read_targets, summarize, two_input, write_csv)
from fit_absorption_samplers import load_model
from compare_absorption_cvae_errors import masked_mean

OUT = HERE/"results"
SOURCES = ("Williamson-Hollins","NOMAD")
TYPES = ("II","III")


class SharedCVAE(torch.nn.Module):
    def __init__(self, original, bands, reference):
        super().__init__()
        self.absorption = copy.deepcopy(original)
        hidden = original.mean.in_features
        self.optics_context = torch.nn.Linear(2*bands+2,hidden,bias=False)
        torch.nn.init.zeros_(self.optics_context.weight)
        latent = original.mean.out_features
        self.scattering_residual = torch.nn.Sequential(
            torch.nn.Linear(latent+4,16),torch.nn.Tanh(),torch.nn.Linear(16,2))
        torch.nn.init.zeros_(self.scattering_residual[-1].weight)
        torch.nn.init.zeros_(self.scattering_residual[-1].bias)
        self.register_buffer("reference",reference)
        for layer in (self.absorption.mean,self.absorption.logvar,self.absorption.decoder[-1]):
            layer.requires_grad_(True)

    def encode(self, a, mask_a, b, mask_b, kind, source):
        h = self.absorption.encoder(torch.cat((a,mask_a,kind),dim=1))
        h = h + self.optics_context(torch.cat((b,mask_b,source),dim=1))
        return self.absorption.mean(h),self.absorption.logvar(h).clamp(-8,8)

    def scatter_parameters(self,z,kind,source):
        ref = self.reference[source.argmax(1),kind.argmax(1)]
        delta = self.scattering_residual(torch.cat((z,kind,source),dim=1)).tanh()
        # Bounded deviations in log amplitude and slope prevent exponential tails on free draws.
        return ref + delta*z.new_tensor([1.5,2.0])


def references(paired, use_nomad):
    fits = {}
    for source in SOURCES:
        for kind in TYPES:
            rows = [r for r in paired if r["type"]==kind and r["source"]==source
                    and (source=="Williamson-Hollins" or use_nomad)]
            if rows:
                coef = [np.polyfit(-np.log(np.array(r["b_nm"])/550),np.log(r["b_per_m"]),1)[::-1]
                        for r in rows]
                fits[source,kind] = np.median(coef,axis=0)
            else:
                fits[source,kind] = fits["Williamson-Hollins",kind]
    return torch.tensor(np.array([[fits[t,k] for k in TYPES] for t in SOURCES]),dtype=torch.float32)


def tensorize(records, ckpt, sources):
    a,mask,kind,measured = pilot.tensors(records,ckpt["center"],ckpt["scale"])
    source = torch.eye(2)[torch.tensor([SOURCES.index(sources[r["id"]]) for r in records])]
    return a,mask,kind,measured,source


def fit_model(original, ckpt, records, targets, sources, use_nomad):
    validation_cruises = set(ckpt["validation_cruises"])
    train = [r for r in records if r["split"]=="train_dev" and r["cruise"] not in validation_cruises]
    val = [r for r in records if r["split"]=="train_dev" and r["cruise"] in validation_cruises]
    train_idx = {r["id"]:i for i,r in enumerate(train)}
    paired = [r for r in targets if r["sample_id"] in train_idx]
    waves = sorted({w for r in paired for w in r["b_nm"]})
    log_wave = torch.tensor(waves,dtype=torch.float32).div(550).log()
    a,am,kind,measured,source = tensorize(train,ckpt,sources)
    vah,vam,vkind,vmeasured,vsource = tensorize(val,ckpt,sources)
    log_b = torch.zeros(len(paired),len(waves))
    bm = torch.zeros_like(log_b)
    pidx = torch.tensor([train_idx[r["sample_id"]] for r in paired])
    weights = torch.zeros(len(paired))
    ref = references(paired,use_nomad)
    for i,row in enumerate(paired):
        if row["source"]=="NOMAD" and not use_nomad:
            continue
        columns = [waves.index(w) for w in row["b_nm"]]
        log_b[i,columns] = torch.tensor(row["b_per_m"]).log()
        bm[i,columns] = 1
        peers = [r for r in paired if r["source"]==row["source"] and r["type"]==row["type"]]
        cruises = {r["cruise"] for r in peers}
        within_cruise = sum(r["cruise"]==row["cruise"] for r in peers)
        weights[i] = 1/((4 if use_nomad else 2)*len(cruises)*within_cruise)
    pair_ref = ref[source[pidx].argmax(1),kind[pidx].argmax(1)]
    centered_b = (log_b-(pair_ref[:,0,None]-pair_ref[:,1,None]*log_wave))*bm
    model = SharedCVAE(original,len(waves),ref)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=.0003)
    empty_a = torch.zeros(len(a),len(waves))
    empty_val = torch.zeros(len(vah),len(waves))

    def val_mae():
        with torch.no_grad():
            z,_ = model.encode(vah,vam,empty_val,empty_val,vkind,vsource)
            generated = physical(model.absorption.generate(z,vkind),ckpt["center"],ckpt["scale"])
            return float(masked_mean((generated-vmeasured).abs(),vam))

    def latent_and_loss(index,b,bmask):
        mean,lv = model.encode(a[index],am[index],b,bmask,kind[index],source[index])
        latent = mean + (.5*lv).exp()*torch.randn_like(mean)
        pred = model.absorption.generate(latent,kind[index])
        absorption = physical(pred,ckpt["center"],ckpt["scale"])
        kl = -.5*(1+lv-mean.square()-lv.exp()).sum(1).mean()
        loss = masked_mean((pred-a[index]).square(),am[index])
        loss += 20*masked_mean((absorption-measured[index]).abs(),am[index]) + .005*kl
        return latent,loss

    initial = val_mae()
    checkpoint,history = None,[]
    for epoch in range(1,81):
        for idx in torch.randperm(len(train)).split(32):
            _,loss_a = latent_and_loss(idx,empty_a[idx],empty_a[idx])
            retain = (torch.rand(len(paired),1)>=.25).float()
            z,loss_pair = latent_and_loss(pidx,centered_b*retain,bm*retain)
            strength,slope = model.scatter_parameters(z,kind[pidx],source[pidx]).unbind(1)
            prediction = strength[:,None]-slope[:,None]*log_wave
            error = (prediction-log_b).square()*bm
            loss_b = (error.sum(1)/bm.sum(1).clamp_min(1)*weights).sum()
            loss = loss_a+.25*loss_pair+.25*loss_b
            opt.zero_grad()
            loss.backward()
            opt.step()
        current = val_mae()
        history.append(dict(epoch=epoch,validation_absorption_mae=current,scattering_loss=float(loss_b.detach())))
        if current<=1.05*initial:
            checkpoint = epoch,copy.deepcopy(model.state_dict())
    if checkpoint is None:
        raise RuntimeError("No checkpoint met absorption validation guard")
    model.load_state_dict(checkpoint[1])
    counts = {src:{label:sum(r["source"]==src and r["type"]==label and
                             (src=="Williamson-Hollins" or use_nomad) for r in paired)
                   for label in TYPES} for src in SOURCES}
    return model,dict(epoch=checkpoint[0],initial_validation_mae=initial,
                      selected_validation_mae=val_mae(),scattering_training_counts=counts,
                      scattering_waves=waves),history


def generation_view(model, source):
    def head(features):
        label = torch.eye(2)[SOURCES.index(source)].expand(len(features),2)
        return model.scatter_parameters(features[:,2:],features[:,:2],label)
    return SimpleNamespace(absorption=model.absorption,scattering_head=head)


def main():
    torch.set_num_threads(2)
    original,ckpt = load_model(CHECKPOINT)
    digest = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    pilot.WAVES = ckpt["waves"]
    records = pilot.load_records()
    dataset = PROJECT/"data/combined_optics/masked/nomad_bb_scattering/optics_masked.csv"
    sources = {r["sample_id"]:r["source"] for r in read_csv(dataset)}
    targets = read_targets(dataset,records)
    old_wh = json.loads((STAGE2/"paired_campaign_manifest.json").read_text())
    assert not ({r["cruise"] for r in records if r["split"]=="test"} &
                {r["cruise"] for r in records if r["split"]=="train_dev"})
    settings = {"latent_center":torch.zeros(ckpt["latent"]),"latent_scale":torch.ones(ckpt["latent"])}
    previous = read_csv(STAGES/"stage_06_verified_bbr/results/by_campaign.csv")
    results = list(previous)
    all_settings = {}
    OUT.mkdir(exist_ok=True)
    for use_nomad in (False,True):
        name = "shared_with_nomad" if use_nomad else "shared_without_nomad"
        torch.manual_seed(SEED)
        model,train_settings,history = fit_model(original,ckpt,records,targets,sources,use_nomad)
        write_csv(OUT/f"{name}_training.csv",history)
        test = [r for r in records if r["split"]=="test"]
        a,mask,kind,measured,source = tensorize(test,ckpt,sources)
        zeros = torch.zeros(len(a),len(train_settings["scattering_waves"]))
        with torch.no_grad():
            z,_ = model.encode(a,mask,zeros,zeros,kind,source)
            pred = physical(model.absorption.generate(z,kind),ckpt["center"],ckpt["scale"])
            train_settings["test_absorption_mae"] = float(masked_mean((pred-measured).abs(),mask))
        all_settings[name] = train_settings
        torch.save(dict(model=model.state_dict(),**train_settings),OUT/f"{name}.pt")

        for row in two_input.evaluate_draws(generation_view(model,"Williamson-Hollins"),settings,old_wh,ckpt):
            if row["method"].startswith("two_input"):
                suffix = "_standard_normal" if row["method"].endswith("standard_normal") else ""
                results.append(dict(test_source="Williamson-Hollins",**dict(row,method=name+suffix)))
        candidate = {name:(generation_view(model,"NOMAD"),settings)}
        results.extend(row for row in nomad_evaluation(candidate,original,ckpt,targets,old_wh)
                       if row["method"]==name)
    all_settings.update(dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
                        absorption_source_sha256=digest)
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()==digest
    write_csv(OUT/"by_campaign.csv",results)
    summary = summarize(results)
    write_csv(OUT/"summary.csv",summary)
    cruise_rows = []
    for cruise in sorted({r["cruise"] for r in results}):
        cruise_rows.extend(dict(cruise=cruise,**r) for r in summarize([v for v in results if v["cruise"]==cruise]))
    write_csv(OUT/"by_cruise.csv",cruise_rows)
    (OUT/"runs.json").write_text(json.dumps(all_settings,indent=2))
    print(all_settings)
    for row in summary:
        if row["method"].startswith("shared_"):
            print(row["test_source"],row["type"],row["method"],round(row["joint_energy"],6),
                  round(row["scattering_energy"],6),round(row["scattering_80_coverage"],3))


if __name__=="__main__":
    main()
