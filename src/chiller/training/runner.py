import copy
import hashlib
import json
import pickle
import random
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.windows import WindowData
from ..environment import describe_environment
from ..evaluation.metrics import score_predictions, selection_score
from ..io import read_json, write_json, sha256, code_identity
from ..physics.thermodynamics import project_numpy


def features(x,history=False):
    if not history:
        return x[:,-1]
    steps=np.arange(x.shape[1],dtype=float)
    steps-=steps.mean()
    slopes=np.einsum('bld,l->bd',x,steps)/max(np.sum(steps**2),1)
    return np.concatenate([x[:,-1],x.mean(1),x.std(1),slopes],axis=1)


def parameter_hash(module):
    h=hashlib.sha256()
    for name,value in module.state_dict().items():
        h.update(name.encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def train_neural(model,x,y,xv,yv,metav,config,device,reference_only=False,progress_path=None):
    import torch
    from ..physics.torch_ops import energy_loss,boundary_loss
    model.to(device)
    parameters=list(model.base.parameters()) if reference_only else [p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(parameters,lr=config["learning_rate"],weight_decay=config["weight_decay"])
    train_x=torch.as_tensor(x,dtype=torch.float32,device=device)
    train_y=torch.as_tensor(y,dtype=torch.float32,device=device)
    valid_x=torch.as_tensor(xv,dtype=torch.float32,device=device)
    best=float("inf");best_state=None;bad=0;logs=[]
    for epoch in range(1,config["max_epochs"]+1):
        model.train()
        if model.base is not None and not reference_only and not any(p.requires_grad for p in model.base.parameters()):
            model.base.eval()
        order=torch.randperm(len(x),device=device)
        total=0.
        for indices in order.split(config["batch_size"]):
            xb,yb=train_x[indices],train_y[indices]
            optimizer.zero_grad(set_to_none=True)
            out=model(xb,reference_only=reference_only)
            loss=((out["final"]-yb)/model.y_scale).square().mean()
            mid=model.model_id
            physics=(reference_only and mid!="A08") or (not reference_only and mid in {"M05","M08","M09","A01","A03","A05","A06","A07","A09"})
            if physics:
                raw_weight=config["lambda_energy"] if reference_only or mid in {"M05","M08"} else config["lambda_raw"]
                if not reference_only and mid=="A09":
                    raw_weight=0.
                loss=loss+raw_weight*energy_loss(xb[:,-1],out["raw"],model.pre)+config["lambda_bounds"]*boundary_loss(xb[:,-1],out["final"],model.pre,model.y_scale)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in parameters):
                raise FloatingPointError("Nonfinite training gradient")
            optimizer.step()
            total+=loss.item()*len(indices)
        model.eval()
        with torch.no_grad():
            pred=torch.cat([model(batch,reference_only=reference_only)["final"] for batch in valid_x.split(config["batch_size"])]).cpu().numpy()
        score=selection_score(yv,pred,metav,model.pre["y_scale"])
        if not np.isfinite(score):raise FloatingPointError("Nonfinite validation predictions/score")
        logs.append({"stage":"reference" if reference_only else "main","epoch":epoch,"train_loss":total/len(x),"validation_score":score})
        if progress_path:
            with Path(progress_path).open("a",encoding="utf-8") as handle:handle.write(json.dumps(logs[-1],allow_nan=False)+"\n")
        if epoch==1 or epoch%10==0:
            print(f"{logs[-1]['stage']} epoch={epoch} loss={total/len(x):.6g} V={score:.6g}",flush=True)
        if score<best:
            best=score;best_state=copy.deepcopy(model.state_dict());bad=0
        else:
            bad+=1
        if bad>=config["patience"]:
            break
    if best_state is None:
        raise RuntimeError("No finite validation checkpoint")
    model.load_state_dict(best_state)
    return logs


def _budget_register(run_root,model_id,split_id,config,fraction):
    registry=Path(run_root)/"development_budget.json"
    state=read_json(registry) if registry.exists() else {}
    key=f"{model_id}:{split_id}:fraction={fraction}"
    digest=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    records=state.setdefault(key,[])
    if digest not in records:
        if len(records)>=12:
            raise ValueError("12 complete-system development configurations exhausted")
        records.append(digest)
        write_json(registry,state)
    return digest


def validate_training_config(config):
    for key in ("width","a03_d_state","lstm_width","d_state","d_conv","expand","window_length","batch_size","max_epochs","patience","cpu_threads"):
        if isinstance(config[key],bool) or not isinstance(config[key],int) or config[key]<1:
            raise ValueError(f"Positive integer required: {key}")
    for key in ("learning_rate","ridge_alpha"):
        if config[key]<=0:
            raise ValueError(f"Positive value required: {key}")
    for key in ("weight_decay","lambda_energy","lambda_raw","lambda_bounds"):
        if config[key]<0:
            raise ValueError(f"Nonnegative value required: {key}")
    for key in ("learning_rate","ridge_alpha","weight_decay","lambda_energy","lambda_raw","lambda_bounds","xgb_learning_rate","xgb_subsample","xgb_colsample_bytree"):
        if not np.isfinite(config[key]):raise ValueError(f"Finite value required: {key}")
    for key in ("xgb_n_estimators","xgb_max_depth"):
        if not isinstance(config[key],int) or config[key]<1:raise ValueError(f"Positive integer required: {key}")
    if config["xgb_learning_rate"]<=0:raise ValueError("Positive XGBoost learning rate required")
    if not all(0<config[key]<=1 for key in ("xgb_subsample","xgb_colsample_bytree")):raise ValueError("XGBoost sampling fractions must be in (0,1]")


def train_run(dataset,split,config_path,model_id,seed,run_root,run_id,device="cuda",fraction=1.,subset_seed=101,phase="development",reference_run=None):
    from ..models.networks import PerformanceModel,HYBRIDS,MODEL_IDS
    import torch
    if model_id not in MODEL_IDS or model_id in {"A02","A04"}:
        raise ValueError("A02/A04 reuse checkpoints through predict --variant; not trained anew")
    if Path(run_id).name!=run_id or run_id in (".",".."):
        raise ValueError("run_id must be one directory name")
    config=read_json(config_path);validate_training_config(config)
    if phase=="formal" and config.get("status")!="FROZEN":
        raise ValueError("Formal runs require a frozen selected configuration")
    if seed not in ([17] if phase=="development" else [17,42,2026]):
        raise ValueError("Registered development seed: 17; formal seeds: 17,42,2026")
    paired={"A01","A05","A06","A07","A09"}
    if phase=="formal" and model_id in paired and reference_run is None:
        raise ValueError("Formal paired ablations require --reference-run from matching M09")
    if reference_run is not None and model_id not in paired:
        raise ValueError("Reference reuse is only defined for paired physical ablations")
    data=WindowData(dataset,split,fraction,subset_seed)
    length=1 if model_id=="A05" else config["window_length"]
    if model_id in {"M00","M01","M02","M04","M05"}:
        length=1
    # Same reference preprocessing in all paired physical variants, including L=1.
    pre=data.fit_preprocessor(config["window_length"])
    if phase=="formal":
        selection=config.get("selection",{})
        if selection.get("model_id")!=model_id or selection.get("split_id")!=data.split_config["split_id"] or any(selection.get(k)!=v for k,v in data.identity.items()):
            raise ValueError("Frozen configuration belongs to a different model/data/split")
        effective={k:v for k,v in config.items() if k not in {"status","selection"}}
        if effective!=selection.get("selected_hyperparameters") or selection.get("source")!=code_identity():
            raise ValueError("Frozen hyperparameters or implementation changed; validate and freeze again")
    x,y,meta=data.arrays("T",length,model_id=="A06",seed)
    xv,yv,metav=data.arrays("V",length,model_id=="A06",seed)
    output=Path(run_root)/run_id
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/"run_status.json",{"status":"RUNNING","phase":phase})
    started=time.perf_counter()
    try:
        if phase=="development":
            _budget_register(run_root,model_id,data.split_config["split_id"],config,fraction)
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        torch.set_num_threads(config["cpu_threads"])
        if device.startswith("cuda") and model_id not in {"M00","M01","M02","M03"}:
            if not torch.cuda.is_available():
                raise RuntimeError("Requested CUDA unavailable")
            torch.cuda.manual_seed_all(seed)
            torch.cuda.reset_peak_memory_stats()
        spec={"model_id":model_id,"seed":seed,"config":config,"preprocessing":pre,"window_length":length,
              "fraction":fraction,"subset_seed":subset_seed,"phase":phase,"split_id":data.split_config["split_id"],
              "data_sha256":data.split_config["rows_sha256"],"windows_sha256":data.split_config["windows_sha256"],
              "source":code_identity(),"training_targets":len(x),"validation_targets":len(xv),"device":device,
              "note":"Test partition is not evaluated by train. Both stages included in total time and configuration budget."}
        spec.update(data.identity)
        spec["selected_train_conditions"]=sorted(data.windows.loc[data.windows.role=="T","condition_id"].unique().tolist())
        write_json(output/"config.json",spec)
        write_json(output/"environment.json",describe_environment())
        logs=[];reference_seconds=0.;frozen_reference=None
        reference_origin=None
        if model_id in {"M00","M01","M02","M03"}:
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import PolynomialFeatures,StandardScaler
            from sklearn.linear_model import Ridge
            from sklearn.multioutput import MultiOutputRegressor
            from sklearn.compose import TransformedTargetRegressor
            if model_id=="M00":
                model=None
            elif model_id=="M01":
                model=make_pipeline(StandardScaler(),PolynomialFeatures(2,include_bias=False),Ridge(alpha=config["ridge_alpha"]))
            else:
                from xgboost import XGBRegressor
                model=MultiOutputRegressor(XGBRegressor(n_estimators=config["xgb_n_estimators"],max_depth=config["xgb_max_depth"],learning_rate=config["xgb_learning_rate"],subsample=config["xgb_subsample"],colsample_bytree=config["xgb_colsample_bytree"],random_state=seed,n_jobs=config["cpu_threads"],objective="reg:squarederror"))
            if model is not None:
                model=TransformedTargetRegressor(regressor=model,transformer=StandardScaler()).fit(features(x,model_id=="M03"),y)
            with (output/"checkpoint.pkl").open("wb") as handle:
                pickle.dump(model,handle)
            parameter_count=None
        else:
            model=PerformanceModel(model_id,pre,config)
            if model_id in HYBRIDS:
                reference_start=time.perf_counter()
                if reference_run is None:
                    torch.manual_seed(seed)
                    logs.extend(train_neural(model,x,y,xv,yv,metav,config,device,True,output/"train_progress.jsonl"))
                    if device.startswith("cuda"):torch.cuda.synchronize()
                    reference_seconds=time.perf_counter()-reference_start
                else:
                    origin=Path(reference_run);other=read_json(origin/"config.json")
                    if other["source"]!=code_identity():raise ValueError("Reference implementation changed")
                    if read_json(origin/"run_status.json")["status"]!="COMPLETE" or other["model_id"] not in HYBRIDS-{"A08"}:
                        raise ValueError("Reference source must be a completed physical hybrid")
                    if phase=="formal" and (other["model_id"]!="M09" or other["phase"]!="formal"):
                        raise ValueError("Formal ablations reuse formal M09 reference")
                    for key in (*data.identity,"seed","fraction","subset_seed","preprocessing","selected_train_conditions"):
                        if other.get(key)!=spec.get(key):raise ValueError(f"Reference mismatch: {key}")
                    ref_keys=("width","window_length","learning_rate","weight_decay","batch_size","max_epochs","patience","lambda_energy","lambda_bounds")
                    if any(other["config"][key]!=config[key] for key in ref_keys):raise ValueError("Reference training configuration mismatch")
                    model.base.load_state_dict(torch.load(origin/"reference.pt",map_location="cpu",weights_only=True)["state_dict"])
                    reference_seconds=read_json(origin/"runtime.json")["reference_seconds"]
                    reference_origin={"run_id":origin.name,"checkpoint_sha256":sha256(origin/"reference.pt")}
                torch.save({"state_dict":model.base.state_dict(),"preprocessing":pre},output/"reference.pt")
                frozen_reference=parameter_hash(model.base)
                model.freeze_reference()
            torch.manual_seed(seed)
            logs.extend(train_neural(model,x,y,xv,yv,metav,config,device,progress_path=output/"train_progress.jsonl"))
            if frozen_reference and frozen_reference!=parameter_hash(model.base):
                raise RuntimeError("Reference parameters changed during correction stage")
            torch.save({"state_dict":model.cpu().state_dict()},output/"checkpoint.pt")
            parameter_count=sum(p.numel() for p in model.parameters())
        pd.DataFrame(logs,columns=["stage","epoch","train_loss","validation_score"]).to_csv(output/"train_log.csv",index=False)
        elapsed=time.perf_counter()-started
        write_json(output/"runtime.json",{"training_total_seconds":elapsed+(reference_seconds if reference_origin else 0.),"wall_seconds_this_run":elapsed,"reference_seconds":reference_seconds,"reference_reused_from":reference_origin,"parameter_count":parameter_count,
                   "peak_cuda_memory_bytes":torch.cuda.max_memory_allocated() if device.startswith("cuda") and torch.cuda.is_available() and model_id not in {"M00","M01","M02","M03"} else None,
                   "reference_hash_before_and_after":frozen_reference})
        # Fresh load verifies serialization and generates V outputs; no test peeking.
        validation=predict_run(output,dataset,split,"V",device=device)
        write_json(output/"run_status.json",{"status":"COMPLETE","phase":phase,"validation":validation["output"],"test_evaluated":False})
        return {"run_id":run_id,"status":"COMPLETE","output":str(output)}
    except BaseException as exc:
        write_json(output/"run_status.json",{"status":"FAILED","error":f"{type(exc).__name__}: {exc}","traceback":traceback.format_exc()})
        raise


def predict_run(run,dataset,split,role,device="cuda",variant=None,output=None):
    import torch
    from ..models.networks import PerformanceModel,PROJECTED
    run=Path(run);spec=read_json(run/"config.json")
    if spec["source"]!=code_identity():raise ValueError("Checkpoint implementation differs from current source; use the recorded project version")
    mid=spec["model_id"];pre=spec["preprocessing"];config=spec["config"]
    if role=="E":
        status=read_json(run/"run_status.json")
        if spec["phase"]!="formal" or config.get("status")!="FROZEN" or status.get("status")!="COMPLETE":
            raise ValueError("E requires a completed formal run with a frozen V-selected config")
    data=WindowData(dataset,split,spec["fraction"],spec["subset_seed"])
    if any(spec.get(k)!=v for k,v in data.identity.items()):
        raise ValueError("Checkpoint and evaluation data/split mismatch")
    if sorted(data.windows.loc[data.windows.role=="T","condition_id"].unique().tolist())!=spec["selected_train_conditions"]:
        raise ValueError("Checkpoint training groups do not match current subset")
    if variant and not ((variant=="A02" and mid=="A01") or (variant=="A04" and mid in {"M09","A01","A05","A06","A07","A09"})):
        raise ValueError("A02 requires A01 checkpoint; A04 requires a physical hybrid reference (use M09 for the main comparison)")
    x,y,meta=data.arrays(role,spec["window_length"],mid=="A06",spec["seed"])
    start=time.perf_counter()
    checkpoint_file=run/("checkpoint.pkl" if mid in {"M00","M01","M02","M03"} else "reference.pt" if variant=="A04" else "checkpoint.pt")
    if mid in {"M00","M01","M02","M03"}:
        with (run/"checkpoint.pkl").open("rb") as handle:model=pickle.load(handle)
        if mid=="M00":
            # Temperature-only reference: keep it out of the three-output leaderboard.
            folder=Path(output) if output else run/("evaluation_"+role)
            folder.mkdir(parents=True,exist_ok=False)
            pred=x[:,-1,2]
            meta["TEO_obs"]=y[:,1];meta["TEO_pred"]=pred
            meta.to_csv(folder/"predictions.csv.gz",index=False,compression="gzip")
            write_json(folder/"metrics.json",{"task":"TEO_only","MAE":float(np.abs(pred-y[:,1]).mean()),"RMSE":float(np.sqrt(np.mean((pred-y[:,1])**2)))})
            return {"output":str(folder),"model":"M00"}
        raw=model.predict(features(x,mid=="M03"));final=raw.copy()
    else:
        model=PerformanceModel("M05" if variant=="A04" else mid,pre,config)
        state=torch.load(checkpoint_file,map_location="cpu",weights_only=True)["state_dict"]
        if variant=="A04":model.base.load_state_dict(state)
        else:model.load_state_dict(state)
        model.to(device).eval()
        outputs=[]
        with torch.no_grad():
            for i in range(0,len(x),config["batch_size"]):
                out=model(torch.as_tensor(x[i:i+config["batch_size"]],dtype=torch.float32,device=device))
                outputs.append((out["raw"].cpu().numpy(),out["final"].cpu().numpy()))
        raw=np.concatenate([a for a,b in outputs]);final=np.concatenate([b for a,b in outputs])
    if variant:
        final=project_numpy(x[:,-1],raw,pre["y_scale"],pre["epsilon"],pre["cp"])
    elapsed=time.perf_counter()-start
    meta["time_s"]=data.rows.iloc[meta.target_index].time_s.to_numpy()
    meta["input_start_row_id"]=[data.rows.iloc[t-spec["window_length"]+1].source_row_id for t in meta.target_index]
    meta["run_id"]=run.name;meta["model_id"]=variant or mid;meta["seed"]=spec["seed"];meta["split_id"]=spec["split_id"]
    frame,groups,metrics=score_predictions(x[:,-1],y,raw,final,meta,pre["cp"],pre["epsilon"],bool(variant) or mid in PROJECTED)
    metrics["physical"]["power_below_training_domain_rate"]=float((final[:,0]<pre["min_power"]).mean())
    for label in ("mean","p95","max"):
        for suffix in ("raw","pred","obs"):
            value=metrics["physical"][f"{label}_abs_rE_{suffix}_kW"]
            metrics["physical"][f"{label}_abs_rE_{suffix}_over_train_sQ"]=value/pre["s_Q"] if value is not None else None
    score=selection_score(y,final,meta,pre["y_scale"]) if role=="V" else None
    metrics["validation_selection_score"]=score if score is not None and np.isfinite(score) else None
    metrics["status"]="NONFINITE_PREDICTIONS" if not np.isfinite(final).all() or not np.isfinite(raw).all() else "EVALUATED"
    folder=Path(output) if output else run/("evaluation_"+role+("_"+variant if variant else ""))
    folder.mkdir(parents=True,exist_ok=False)
    frame.to_csv(folder/"predictions.csv.gz",index=False,compression="gzip")
    groups.to_csv(folder/"metrics_by_group.csv",index=False)
    write_json(folder/"metrics.json",metrics)
    write_json(folder/"evaluation.json",{"role":role,"model_id":variant or mid,"run_id":run.name,"seed":spec["seed"],"split_id":spec["split_id"],
               "data_sha256":spec["data_sha256"],"windows_sha256":spec["windows_sha256"],"phase":spec["phase"],
               "fraction":spec["fraction"],"subset_seed":spec["subset_seed"],"seconds_including_load":elapsed,
               "evaluation_source":code_identity(),
               "checkpoint_file":checkpoint_file.name,"checkpoint_sha256":sha256(checkpoint_file)})
    return {"output":str(folder),"primary":metrics["macro"]["P_pred_RMSE"]}


def freeze_config(run,output):
    run=Path(run);spec=read_json(run/"config.json")
    if spec["source"]!=code_identity():raise ValueError("Cannot freeze a run produced by different project code")
    status=read_json(run/"run_status.json")
    if status["status"]!="COMPLETE" or spec["phase"]!="development":
        raise ValueError("Select a completed development run using V only")
    if list(run.glob("evaluation_E*")):
        raise ValueError("Development run already has E outputs; cannot freeze it as an untouched validation selection")
    config=spec["config"].copy();config["status"]="FROZEN"
    score=read_json(run/"evaluation_V"/"metrics.json").get("validation_selection_score")
    if spec["model_id"]!="M00" and (score is None or not np.isfinite(score)):
        raise ValueError("Cannot freeze a run without finite validation selection score")
    config["selection"]={"development_run":run.name,"model_id":spec["model_id"],"split_id":spec["split_id"],"data_sha256":spec["data_sha256"],"windows_sha256":spec["windows_sha256"],
                         "validation_score":read_json(run/"evaluation_V"/"metrics.json").get("validation_selection_score"),"criterion":"V macro standardized MSE"}
    for key in ("data_config_sha256","train_subsets_sha256","split_config_sha256"):
        config["selection"][key]=spec[key]
    config["selection"]["selected_hyperparameters"]={k:v for k,v in config.items() if k not in {"status","selection"}}
    config["selection"]["source"]=spec["source"]
    if Path(output).exists():raise ValueError("Frozen output exists")
    write_json(output,config)
    return {"frozen_config":str(output)}
