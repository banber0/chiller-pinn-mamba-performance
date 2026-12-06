import torch
import torch.nn.functional as F


def residual(c, z, cp):
    return c[:,4]*cp*(z[:,2]-c[:,1]) - c[:,3]*cp*(c[:,0]-z[:,1]) - z[:,0]


def project(c, z, scale, epsilon, cp):
    if not torch.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError("Invalid physical projection scale")
    a = torch.stack([-torch.ones_like(c[:,0]),c[:,3]*cp,c[:,4]*cp],dim=1)
    r = residual(c,z,cp)
    excess = r - r.clamp(-epsilon,epsilon)
    denom = (a*scale).square().sum(1)
    return z - a*scale.square()*(excess/denom)[:,None]


def energy_loss(c,z,pre):
    excess = F.relu(residual(c,z,pre["cp"]).abs()-pre["epsilon"]) / pre["s_Q"]
    return F.smooth_l1_loss(excess,torch.zeros_like(excess))


def boundary_loss(c,z,pre,scale):
    violation = torch.stack([F.relu(pre["min_power"]-z[:,0])/scale[0],
                             F.relu(z[:,1]-c[:,0])/scale[1],
                             F.relu(c[:,1]-z[:,2])/scale[2]],1)
    return violation.square().mean()
