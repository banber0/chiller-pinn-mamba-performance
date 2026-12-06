import unittest
import numpy as np
import pandas as pd
import torch
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from chiller.physics.thermodynamics import derived,project_numpy
from chiller.physics.torch_ops import project
from chiller.evaluation.metrics import score_predictions,selection_score
from chiller.data.build import GPM_TO_M3_S


class PhysicsTests(unittest.TestCase):
    def test_units_hand_example(self):
        self.assertAlmostEqual(60*GPM_TO_M3_S,.003785411784)
        c=np.array([[12.,25.,7.,10.,10.]])
        z=np.array([[50.,7.,31.1944577162]])
        q=derived(c,z,4.186)
        self.assertAlmostEqual(q["Qe"][0],209.3)
        self.assertAlmostEqual(q["COP"][0],4.186)
        self.assertAlmostEqual(q["rE"][0],0.,places=6)

    def test_projection_inside_and_outside(self):
        c=np.array([[12.,25.,7.,10.,10.]]*3)
        z=np.array([[50.,7.,31.2],[50.,7.,35.],[50.,7.,26.]])
        out=project_numpy(c,z,[20,.3,.4],3.,4.186)
        self.assertTrue(np.array_equal(out[0],z[0]))
        self.assertTrue(np.allclose(derived(c,out,4.186)["rE"][1:],[3.,-3.]))

    def test_projection_gradcheck_and_numpy_agreement(self):
        c=torch.tensor([[12.,25.,7.,10.,10.]],dtype=torch.double)
        scale=torch.tensor([20.,.3,.4],dtype=torch.double)
        for tco in (31.2,35.,26.):
            z=torch.tensor([[50.,7.,tco]],dtype=torch.double,requires_grad=True)
            self.assertTrue(torch.autograd.gradcheck(lambda v:project(c,v,scale,3.,4.186),(z,)))
            self.assertTrue(np.allclose(project(c,z,scale,3.,4.186).detach(),project_numpy(c.numpy(),z.detach().numpy(),scale.numpy(),3.,4.186)))

    def test_macro_is_not_pooled_and_invalid_cop_is_visible(self):
        c=np.array([[12.,25.,7.,10.,10.]]*3)
        y=np.array([[50.,7.,31.2]]*3)
        p=y.copy();p[:,0]+=[1.,1.,9.]
        meta=pd.DataFrame({"trial_id":["a","a","b"],"condition_id":["C1"]*3})
        _,_,m=score_predictions(c,y,p,p,meta,4.186,3.)
        self.assertAlmostEqual(m["macro"]["P_pred_RMSE"],5.)
        self.assertAlmostEqual(m["pooled"]["P_pred_RMSE"],np.sqrt(83/3))
        p[0,0]=-1
        frame,_,m=score_predictions(c,y,p,p,meta,4.186,3.)
        self.assertIsNone(m["macro"]["COP_pred_RMSE"])
        self.assertEqual(m["conditional"]["COP_pred_RMSE"]["n"],2)
        self.assertAlmostEqual(m["physical"]["invalid_prediction_rate"],1/3)

    def test_nonfinite_prediction_is_reported_and_serializable(self):
        import json
        c=np.array([[12.,25.,7.,10.,10.]]*2)
        y=np.array([[50.,7.,31.2]]*2);p=y.copy();p[0,0]=np.nan
        meta=pd.DataFrame({"trial_id":["a","a"],"condition_id":["C1","C1"]})
        _,_,m=score_predictions(c,y,p,p,meta,4.186,3.)
        json.dumps(m,allow_nan=False)
        self.assertIsNone(m["physical"]["mean_abs_rE_pred_kW"])
        self.assertEqual(m["physical"]["nonfinite_pred_rate"],.5)
        self.assertEqual(m["conditional"]["mean_abs_rE_pred_kW"]["n"],1)


if __name__=="__main__":unittest.main()
