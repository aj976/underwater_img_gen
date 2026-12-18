"""Retrain scattering models using original NOMAD bbr as the project scattering target."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
STAGES = HERE.parent
PROJECT = HERE.parents[1]
OUT = HERE / "results"
STAGE2 = STAGES / "stage_02_baselines" / "results"
TWO_INPUT = STAGES / "stage_04b_two_input_cvae/train.py"
spec = importlib.util.spec_from_file_location("two_input_bbr", TWO_INPUT)
two_input = importlib.util.module_from_spec(spec)
spec.loader.exec_module(two_input)
from train_joint import (ABS, CHECKPOINT, SEED, energy, fit, load_head,
                         load_model, physical, pilot, read_csv, remap, scattering,
                         train_joint, write_csv)
from compare_absorption_cvae_errors import evaluate


def read_targets(path, records):
    index = {r["id"]: r for r in records}
    paired = []
    for row in read_csv(path):
        sid = row["sample_id"]
        if sid not in index:
            continue
        # Fit only native source bands. Existing interpolation remains available for rendering.
        bands = sorted(int(k[1:]) for k in row if k.startswith("s") and k[1:].isdigit()
                       and row[f"mask_s_target{k[1:]}"]=="1"
                       and row[f"s_origin{k[1:]}"] in ("nomad_bbr_native","campaign_native"))
        if not bands:
            continue
        absorption = sorted(int(k[1:]) for k in row if k.startswith("a") and k[1:].isdigit()
                            and row[f"mask_a{k[1:]}"]=="1")
        paired.append(dict(sample_id=sid,type=row["jerlov_type"],cruise=row["cruise_group"],
                           source=row["source"],split=index[sid]["split"],b_nm=bands,
                           b_per_m=[float(row[f"s{w}"]) for w in bands],
                           a=(absorption,[float(row[f"a{w}"]) for w in absorption])))
    return paired


@torch.no_grad()
def fitted_frozen(original, ckpt, records, dev):
    index = {r["id"]:r for r in records}
    x,mask,labels,_ = pilot.tensors([index[r["sample_id"]] for r in dev],ckpt["center"],ckpt["scale"])
    z = original.mean(original.encoder(torch.cat((x,mask,labels),dim=1))).numpy()
    center,scale,weights = fit(dev,{r["sample_id"]:v for r,v in zip(dev,z)},.3)
    params = dict(center=center.tolist(),scale=scale.tolist(),weights=weights.tolist())
    head,c,s = load_head(params)
    return SimpleNamespace(absorption=original,scattering_head=head),dict(latent_center=c,latent_scale=s),params


def bounded(model, settings, donors):
    """Bound amplitude and slope using development-only ranges per water type."""
    bounds = []
    for kind in ("II","III"):
        coefficients = [np.polyfit(-np.log(np.array(r["b_nm"])/550),np.log(r["b_per_m"]),1)[::-1]
                        for r in donors if r["type"]==kind and len(r["b_nm"])>=2]
        bounds.append(np.quantile(coefficients,[.05,.95],axis=0))
    limits = torch.tensor(np.array(bounds),dtype=torch.float32)

    def head(features):
        values = model.scattering_head(features)
        by_type = limits[features[:,:2].argmax(1)]
        return torch.maximum(by_type[:,0],torch.minimum(by_type[:,1],values))

    return (SimpleNamespace(absorption=model.absorption,scattering_head=head),settings),limits.tolist()


def summarize(results):
    summary = []
    for keys in dict.fromkeys((r["test_source"],r["type"],r["method"]) for r in results):
        group = [r for r in results if (r["test_source"],r["type"],r["method"])==keys]
        cruises = sorted({r["cruise"] for r in group})
        scores = {k:float(np.mean([np.mean([float(r[k]) for r in group if r["cruise"]==c]) for c in cruises]))
                  for k in ("joint_energy","absorption_energy","scattering_energy","scattering_80_coverage")}
        summary.append(dict(zip(("test_source","type","method"),keys),campaigns=len(group),cruises=len(cruises),**scores))
    return summary


@torch.no_grad()
def nomad_evaluation(models, original, ckpt, targets, wh_reference):
    fitted = json.loads((ABS/"models/absorption_cvae_low_mae_samplers.json").read_text())["II"]
    old_pilot,old_ckpt = load_model(ABS/"models/absorption_cvae_pilot.pt")
    output = []
    for index,kind in enumerate(("II","III")):
        rng = torch.Generator().manual_seed(SEED+index)
        z = torch.randn(4096,ckpt["latent"],generator=rng)
        labels = torch.eye(2)[index].expand(len(z),2)
        if kind=="II":
            z = torch.tensor(fitted["mean"]) + z @ torch.tensor(fitted["cholesky"]).T
        prior_abs = physical(original.generate(z,labels),ckpt["center"],ckpt["scale"]).numpy()
        if kind=="III":
            noise = torch.randn(4096,old_ckpt["latent"],generator=rng)
            prior_abs = physical(old_pilot.generate(noise,labels),old_ckpt["center"],old_ckpt["scale"]).numpy()
        cohorts = [r for r in targets if r["type"]==kind and r["source"]=="NOMAD"]
        dev = [r for r in cohorts if r["split"]=="train_dev"]
        dev_wh = [r for r in wh_reference if r["type"]==kind and r["split"]=="train_dev"]
        scale_a = float(np.median([v for r in dev for v in r["a"][1]]))
        scale_b = float(np.median([v for r in dev for v in r["b_per_m"]]))
        a_generated = {name:physical(model.absorption.generate(z,labels),ckpt["center"],ckpt["scale"]).numpy()
                       for name,(model,_) in models.items()}
        for target in (r for r in cohorts if r["split"]=="test"):
            aw,av = map(np.array,target["a"])
            supported = (aw>=ckpt["waves"][0]) & (aw<=ckpt["waves"][-1])
            aw,av = aw[supported],av[supported]
            bw,bv = map(np.array,(target["b_nm"],target["b_per_m"]))
            # Every method scores the same native NOMAD bands inside common donor support.
            supported = (bw>=max(r["b_nm"][0] for r in dev+dev_wh)) & (bw<=min(r["b_nm"][-1] for r in dev+dev_wh))
            bw,bv = bw[supported],bv[supported]
            assert len(aw) and len(bw)
            fixed = np.interp(bw,[450,550,650],[.183,.173,.153])
            wh_mean = np.mean([np.interp(bw,r["b_nm"],r["b_per_m"]) for r in dev_wh],axis=0)
            nomad_mean = np.mean([np.interp(bw,r["b_nm"],r["b_per_m"]) for r in dev],axis=0)
            curves = {name:(prior_abs,np.broadcast_to(b,(len(z),len(bw)))) for name,b in
                      (("deployed_fixed",fixed),("deployed_type_mean",wh_mean),("nomad_bbr_type_mean",nomad_mean))}
            for name,(model,settings) in models.items():
                b = scattering(model.scattering_head,z,labels,torch.tensor(bw,dtype=torch.float32),
                               settings["latent_center"],settings["latent_scale"]).numpy()
                curves[name] = (a_generated[name],b)
            da,db = scale_a*np.sqrt(len(aw)),scale_b*np.sqrt(len(bw))
            for name,(a,b) in curves.items():
                a = remap(a,ckpt["waves"],aw)
                assert np.isfinite(a).all() and np.isfinite(b).all()
                lo,hi = np.quantile(b,[.1,.9],axis=0)
                output.append(dict(test_source="NOMAD",type=kind,cruise=target["cruise"],
                    sample_id=target["sample_id"],method=name,absorption_bands=len(aw),scattering_bands=len(bw),
                    absorption_scale=scale_a,scattering_scale=scale_b,
                    joint_energy=energy(np.column_stack((a/da,b/db)),np.r_[av/da,bv/db]),
                    absorption_energy=energy(a/np.sqrt(len(aw)),av/np.sqrt(len(aw))),
                    scattering_energy=energy(b/np.sqrt(len(bw)),bv/np.sqrt(len(bw))),
                    scattering_80_coverage=float(((bv>=lo)&(bv<=hi)).mean())))
    return output


def main():
    torch.set_num_threads(2)
    original,ckpt = load_model(CHECKPOINT)
    previous_hash = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    pilot.WAVES = ckpt["waves"]
    records = pilot.load_records()
    path = PROJECT/"data/combined_optics/masked/nomad_bb_scattering/optics_masked.csv"
    targets = read_targets(path,records)
    dev = [r for r in targets if r["split"]=="train_dev"]
    test = [r for r in targets if r["split"]=="test"]
    assert not ({r["cruise"] for r in dev} & {r["cruise"] for r in test})
    old_wh = json.loads((STAGE2/"paired_campaign_manifest.json").read_text())
    pair_test = [r for r in old_wh if r["split"]=="test"]
    assert {r["sample_id"] for r in pair_test}=={r["sample_id"] for r in test if r["source"]=="Williamson-Hollins"}

    frozen,frozen_settings,params = fitted_frozen(original,ckpt,records,dev)
    torch.manual_seed(SEED)
    joint,(head,center,scale),joint_history,joint_run = train_joint(original,ckpt,records,targets)
    torch.manual_seed(SEED)
    dual,dual_settings,dual_history = two_input.fit_model(original,ckpt,records,targets)
    jointly_trained = SimpleNamespace(absorption=joint,scattering_head=head)
    joint_settings = dict(latent_center=center,latent_scale=scale)
    models = {"bbr_frozen_decoder":(frozen,frozen_settings),
              "bbr_joint_absorption_input":(jointly_trained,joint_settings),
              "bbr_joint_two_inputs":(dual,dual_settings)}

    bound_settings = {}
    for name, (model, settings) in tuple(models.items()):
        models[name+"_bounded"], bound_settings[name] = bounded(model,settings,dev)
    separate = {}
    for source in ("NOMAD","Williamson-Hollins"):
        source_dev = [r for r in dev if r["source"]==source]
        source_model,source_settings,source_params = fitted_frozen(original,ckpt,records,source_dev)
        separate[source],bounds = bounded(source_model,source_settings,source_dev)
        bound_settings[source] = dict(bounds=bounds,decoder=source_params)

    previous = read_csv(STAGES/"stage_04c_nomad_weak_scattering/results/by_campaign.csv")
    results = [dict(test_source="Williamson-Hollins",**r) for r in previous]
    for method,(model,settings) in {**models,"bbr_source_specific_decoder":separate["Williamson-Hollins"]}.items():
        # Use the identical Stage 4 campaign masks, scales and latent priors for comparability.
        for row in two_input.evaluate_draws(model,settings,old_wh,ckpt):
            if row["method"].startswith("two_input"):
                suffix = "_standard_normal" if row["method"].endswith("standard_normal") else ""
                results.append(dict(test_source="Williamson-Hollins",**dict(row,method=method+suffix)))
    old_head,c,s = load_head(json.loads((STAGES/"stage_03_frozen_decoder/results/scattering_decoder.json").read_text()))
    old_frozen = SimpleNamespace(absorption=original,scattering_head=old_head)
    results.extend(nomad_evaluation({**models,"bbr_source_specific_decoder":separate["NOMAD"],"frozen_joint":(old_frozen,dict(latent_center=c,latent_scale=s))},
                                    original,ckpt,targets,old_wh))
    summary = summarize(results)
    write_csv(OUT/"by_campaign.csv",results)
    write_csv(OUT/"summary.csv",summary)
    write_csv(OUT/"training_absorption_input.csv",joint_history)
    write_csv(OUT/"training_two_inputs.csv",dual_history)
    (OUT/"frozen_scattering_decoder.json").write_text(json.dumps(params,indent=2))
    torch.save(dict(absorption=joint.state_dict(),scattering=head.state_dict(),**joint_settings),OUT/"joint_absorption_input.pt")
    torch.save(dict(model=dual.state_dict(),**dual_settings),OUT/"joint_two_inputs.pt")
    val = set(ckpt["validation_cruises"])
    counts = []
    for source in ("NOMAD","Williamson-Hollins"):
        for kind in ("II","III"):
            rows = [r for r in targets if r["source"]==source and r["type"]==kind]
            counts.append(dict(source=source,type=kind,development=sum(r["split"]=="train_dev" for r in rows),
                               joint_training=sum(r["split"]=="train_dev" and r["cruise"] not in val for r in rows),
                               test=sum(r["split"]=="test" for r in rows)))
    test_records = [r for r in records if r["split"]=="test"]
    test_tensors = pilot.tensors(test_records,ckpt["center"],ckpt["scale"])
    with torch.no_grad():
        original_error = evaluate(original,test_tensors,ckpt["center"],ckpt["scale"])
        joint_error = evaluate(joint,test_tensors,ckpt["center"],ckpt["scale"])
        x,mask,labels,measured = test_tensors
        empty = torch.zeros(len(x),len(dual_settings["scattering_waves"]))
        z,_ = dual.encode(x,mask,empty,empty,labels)
        error = physical(dual.absorption.generate(z,labels),ckpt["center"],ckpt["scale"])-measured
        dual_mae = float(((error.abs()*mask).sum(1)/mask.sum(1)).mean())
    report = dict(counts=counts,development_bounds_5th_95th_percentile=bound_settings,dataset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  original_absorption_sha256=previous_hash,joint_absorption_input=joint_run,
                  joint_two_inputs={k:v for k,v in dual_settings.items() if not isinstance(v,torch.Tensor)},
                  absorption_only_test_mae=dict(original=original_error["mae"],joint_absorption_input=joint_error["mae"],
                                               joint_two_inputs=dual_mae))
    (OUT/"runs.json").write_text(json.dumps(report,indent=2))
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()==previous_hash
    print(counts)
    print(report["absorption_only_test_mae"])
    for r in summary:
        print(r["test_source"],r["type"],r["method"],round(r["joint_energy"],5),round(r["scattering_energy"],5))


if __name__=="__main__":
    main()


