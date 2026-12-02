"""Regenerate interp_master_reference.npz: the C interpolation on a fixed synthetic particle set.
Run on master (ff5844d) as: python make_interp_reference.py interp_master_reference.npz"""
import sys
import numpy as np
from fake_spectra._spectra_priv import _Particle_Interpolate

def inputs():
    rng = np.random.default_rng(1234)
    box = 2000.
    n = 3000
    pos = rng.uniform(0, box, size=(n, 3))
    vel = rng.normal(0, 150., size=(n, 3))
    hh = rng.uniform(20., 120., size=n)
    dens = np.exp(rng.normal(25, 2, size=n))
    temp = 10**rng.uniform(3.7, 4.6, size=n)
    nlos = 12
    cofm = pos[rng.choice(n, nlos, replace=False)].copy()
    axis = np.array([1, 2, 3] * 4, dtype=np.int32)
    return dict(box=box, pos=pos, vel=vel, hh=hh, dens=dens, temp=temp, cofm=cofm, axis=axis)

def run(d, kernel, get_tau, nbins=200):
    # H I Lya, z = 3 like constants
    velfac = 0.25*np.sqrt(0.3*64+0.7)*100*0.7/1e3/0.7*1.0  # arbitrary but fixed
    return _Particle_Interpolate(int(get_tau), nbins, kernel, d["box"], velfac, 0.25, 1215.67e-8, 6.265e8, 0.4164, 1.00794, 1e-7,
                                 d["pos"], d["vel"], d["dens"], d["temp"], d["hh"], d["axis"], d["cofm"])

if __name__ == "__main__":
    d = inputs()
    out = dict(d)
    for kernel in (0, 1, 3):
        for get_tau in (0, 1):
            out[f"k{kernel}_tau{get_tau}"] = run(d, kernel, get_tau)
    np.savez(sys.argv[1], **out)
    print("saved", sys.argv[1], {k: v.shape for k, v in out.items() if k.startswith("k")})
