import numpy as np
import pandas as pd
from ..physics.thermodynamics import derived


def finite_number(value):
    return float(value) if np.isfinite(value) else None


def r_squared(obs,pred):
    if not np.isfinite(obs).all() or not np.isfinite(pred).all():return np.nan
    denominator=np.sum((obs-np.mean(obs))**2)
    return 1.-np.sum((pred-obs)**2)/denominator if denominator>0 else np.nan


def score_predictions(c,y,raw,final,metadata,cp,epsilon,projected=False):
    frame=metadata.copy().reset_index(drop=True)
    for j,name in enumerate(("P","TEO","TCO")):
        frame[name+"_obs"]=y[:,j]
        frame[name+"_raw"]=raw[:,j]
        frame[name+"_pred"]=final[:,j]
    for label,z in (("obs",y),("raw",raw),("pred",final)):
        for key,value in derived(c,z,cp).items():
            frame[key+"_"+label]=value
    frame["energy_band_exceeded_raw"]=np.abs(frame.rE_raw)>epsilon
    frame["layer_triggered"]=frame.energy_band_exceeded_raw & projected
    frame["correction_l2_physical"]=np.linalg.norm(final-raw,axis=1)
    records=[]
    variables=("P","TEO","TCO","Qe","Qc","COP")
    for (trial,condition),g in frame.groupby(["trial_id","condition_id"],sort=True):
        record={"trial_id":trial,"condition_id":condition,"n":len(g)}
        for variable in variables:
            obs=g[variable+"_obs"].to_numpy(float)
            for suffix in ("raw","pred"):
                pred=g[variable+"_"+suffix].to_numpy(float)
                good=np.isfinite(obs)&np.isfinite(pred)
                # Full-domain metric undefined if any prediction invalid. Conditional metric explicitly labelled.
                for metric,func in (("RMSE",lambda e:np.sqrt(np.mean(e**2))),("MAE",lambda e:np.mean(np.abs(e)))):
                    value=float(func(pred[good]-obs[good])) if good.any() else np.nan
                    record[f"{variable}_{suffix}_{metric}"]=value if good.all() else np.nan
                    record[f"{variable}_{suffix}_conditional_{metric}"]=value
                record[f"{variable}_{suffix}_valid_n"]=int(good.sum())
                record[f"{variable}_{suffix}_R2"]=r_squared(obs,pred)
        records.append(record)
    groups=pd.DataFrame(records)
    metrics={"target_count":len(frame),"group_count":len(groups),"macro":{},"pooled":{},"conditional":{}}
    for variable in variables:
        for suffix in ("raw","pred"):
            good=np.isfinite(frame[variable+"_obs"])&np.isfinite(frame[variable+"_"+suffix])
            error=frame.loc[good,variable+"_"+suffix]-frame.loc[good,variable+"_obs"]
            for metric,func in (("RMSE",lambda e:np.sqrt(np.mean(e**2))),("MAE",lambda e:np.mean(np.abs(e)))):
                key=f"{variable}_{suffix}_{metric}"
                vals=groups[key]
                metrics["macro"][key]=finite_number(vals.mean()) if vals.notna().all() else None
                metrics["pooled"][key]=finite_number(func(error)) if good.all() else None
                metrics["conditional"][key]={"value":finite_number(func(error)) if good.any() else None,"n":int(good.sum())}
            key=f"{variable}_{suffix}_R2";vals=groups[key]
            metrics["macro"][key]=finite_number(vals.mean()) if np.isfinite(vals).all() else None
            metrics["pooled"][key]=finite_number(r_squared(frame[variable+"_obs"].to_numpy(),frame[variable+"_"+suffix].to_numpy()))
    metrics["physical"]={
        "invalid_prediction_rate":float((~frame.valid_pred).mean()),
        "invalid_raw_rate":float((~frame.valid_raw).mean()),
        "layer_trigger_rate":float(frame.layer_triggered.mean()),
        "energy_band_exceeded_raw_rate":float(frame.energy_band_exceeded_raw.mean()),
        "power_nonpositive_rate":float((final[:,0]<=0).mean()),
        "evaporator_order_violation_rate":float((final[:,1]>c[:,0]).mean()),
        "condenser_order_violation_rate":float((final[:,2]<c[:,1]).mean()),
    }
    for suffix,z in (("raw",raw),("pred",final),("obs",y)):
        residual=np.abs(frame["rE_"+suffix].to_numpy())
        good=np.isfinite(residual)
        for label,func in (("mean",np.mean),("p95",lambda a:np.quantile(a,.95)),("max",np.max)):
            value=finite_number(func(residual[good])) if good.any() else None
            key=f"{label}_abs_rE_{suffix}_kW"
            metrics["physical"][key]=value if good.all() else None
            metrics["conditional"][key]={"value":value,"n":int(good.sum())}
        metrics["physical"][f"nonfinite_{suffix}_rate"]=float((~np.isfinite(z).all(1)).mean())
    for j,name in enumerate(("P_kW","TEO_C","TCO_C")):
        delta=np.abs(final[:,j]-raw[:,j])
        metrics["physical"][f"mean_abs_correction_{name}"]=finite_number(delta.mean()) if np.isfinite(delta).all() else None
    metrics["primary_metric"]="macro.P_pred_RMSE"
    return frame,groups,metrics


def selection_score(y,pred,metadata,scale):
    if not np.isfinite(pred).all():
        return float("inf")
    frame=metadata[["trial_id","condition_id"]].copy()
    frame["mse"]=np.mean(((pred-y)/np.asarray(scale))**2,axis=1)
    return float(frame.groupby(["trial_id","condition_id"]).mse.mean().mean())
