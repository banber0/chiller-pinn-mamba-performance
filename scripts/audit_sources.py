"""Finalize source inclusion and measure cross-trial near-duplicate windows, without training."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import xlrd
from scipy.spatial.distance import cdist
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from chiller.io import read_json,write_json,sha256
from chiller.data.build import XCOLS,YCOLS


def main():
    p=argparse.ArgumentParser();p.add_argument("--data-root",type=Path,required=True);p.add_argument("--project",type=Path,required=True)
    a=p.parse_args();dest=a.project/"artifacts/protocol";dest.mkdir(parents=True,exist_ok=True)
    inspection=read_json(a.project/"artifacts/data/inspection_full_20261204/inspection.json")
    book=xlrd.open_workbook(str(a.data_root/"read me first.xls"));sheet=book.sheet_by_index(0)
    notes={str(sheet.cell_value(i,0)).strip():(sheet.cell_value(i,1),sheet.cell_value(i,2)) for i in range(1,sheet.nrows)}
    records=[]
    for source in inspection["files"]:
        rel=source["relative_path"];name=Path(rel).stem
        if name=="read me first":continue
        date,note=notes.get(name,("",""));included=name in {"normal","normal1","normal2"}
        if included:reason="Original designated repeated normal comparison cohort; row-level status/alarm/steady filters apply"
        elif name.startswith("near normal"):reason="Desired operating conditions not all met; outside fixed v1 cohort"
        elif name=="normal b":reason="Reversed control order and manual summary processing; separate future protocol required"
        else:reason="Later intervention/control phase; outside fixed v1 repeated-normal cohort, not labelled intrinsically faulty"
        records.append({"file":rel,"sha256":sha256(a.data_root/rel),"trial_id":name,"test_date":xlrd.xldate_as_datetime(date,book.datemode).date().isoformat() if isinstance(date,(float,int)) else None,
                        "original_note":note,"include_v1":included,"decision_reason":reason,"read_errors":str(source.get("errors",[]))})
    pd.DataFrame(records).to_csv(dest/"source_decisions.csv",index=False,encoding="utf-8-sig")
    dataset=a.project/"artifacts/data/dataset_v1";rows=pd.read_csv(dataset/"rows.csv.gz",keep_default_na=False)
    # Predeclared numerical copy-screen tolerance; not a sensor uncertainty model.
    tol=np.array([.01,.01,.01,.001,.001,.01,.01,.01])
    arrays={}
    for trial,frame in rows.groupby("trial_id",sort=True):
        values=frame[XCOLS+YCOLS].to_numpy(float)
        targets=np.flatnonzero(frame.eligible_target.to_numpy())
        arrays[trial]=np.stack([(values[i-63:i+1]/tol).ravel() for i in targets])
    distances=[];trials=list(arrays)
    for i,left in enumerate(trials):
        for right in trials[i+1:]:
            distance=cdist(arrays[left],arrays[right],metric="chebyshev")
            distances.append({"left":left,"right":right,"window_pairs":int(distance.size),"near_duplicate_pairs":int((distance<=1).sum()),"minimum_max_normalized_difference":float(distance.min())})
    counts=rows[rows.eligible_target].groupby(["trial_id","condition_id"]).size().rename("eligible_targets").reset_index()
    counts.to_csv(dest/"condition_coverage.csv",index=False)
    write_json(dest/"source_audit.json",{"source_count":len(records),"included_trial_count":3,"readme_sha256":sha256(a.data_root/"read me first.xls"),"near_duplicate_screen":{"columns":XCOLS+YCOLS,"absolute_tolerances":tol.tolist(),"window_length":64,"scope":"All cross-trial pairs of eligible-target windows; screening tolerance, not measurement uncertainty","pairs":distances},"interpretation":"Independent dates do not imply independent machines or shuffled operating schedules. Cohort has one chiller and three repeated protocols."})
    print(f"Audited {len(records)} candidates; near-duplicate pairs: {sum(r['near_duplicate_pairs'] for r in distances)}")


if __name__=="__main__":main()
