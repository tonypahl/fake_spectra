"""Tests for sightlines with a start point (start_int.cpp) and the LyC optical depth (lyc.py).

Most tests build a few synthetic particles in memory and call the C interpolation directly.
"""
import os
import numpy as np
import pytest

from fake_spectra._spectra_priv import _Particle_Interpolate, _Particle_Interpolate_Start

# A 10 Mpc/h box with z=3-like velocity scale: 1100 km/s across, 110 pixels of 10 km/s.
BOX = 10000.
VELFAC = 0.11
NBINS = 110
DVBIN = BOX * VELFAC / NBINS
NPAD = 60
ATIME = 0.25
LYA = (1215.6701e-8, 6.265e8, 0.4164, 1.00794)
TAUTAIL = 1e-7
KERNELS = {"tophat": 0, "cubic": 1, "quintic": 3}

def _arrays(pos, vel, dens, hh, temp=None):
    pos = np.atleast_2d(np.asarray(pos, dtype=np.float64))
    n = pos.shape[0]
    vel = np.broadcast_to(np.asarray(vel, dtype=np.float64), (n, 3)).copy() if np.size(vel) in (1, 3) else np.asarray(vel, dtype=np.float64)
    dens = np.broadcast_to(np.asarray(dens, dtype=np.float64), (n,)).copy()
    hh = np.broadcast_to(np.asarray(hh, dtype=np.float64), (n,)).copy()
    temp = np.full(n, 1e4) if temp is None else np.broadcast_to(np.asarray(temp, dtype=np.float64), (n,)).copy()
    return pos, vel, dens, hh, temp

def _lines(cofm, axis):
    cofm = np.atleast_2d(np.asarray(cofm, dtype=np.float64))
    axis = np.broadcast_to(np.asarray(axis, dtype=np.int32), (cofm.shape[0],)).copy()
    return cofm, axis

def interp(pos, vel, dens, hh, cofm, axis, tau=False, kernel=1, temp=None):
    """Upstream periodic interpolation: (NumLos, NBINS)."""
    pos, vel, dens, hh, temp = _arrays(pos, vel, dens, hh, temp)
    cofm, axis = _lines(cofm, axis)
    return _Particle_Interpolate(int(tau), NBINS, kernel, BOX, VELFAC, ATIME, *LYA, TAUTAIL,
                                 pos, vel, dens, temp, hh, axis, cofm)

def interp_start(pos, vel, dens, hh, cofm, axis, start, direction, tau=False, kernel=1, temp=None,
                 front_length=BOX, npad=NPAD):
    """Interpolation from a start: (NumLos, NBINS + 2 npad)."""
    pos, vel, dens, hh, temp = _arrays(pos, vel, dens, hh, temp)
    cofm, axis = _lines(cofm, axis)
    nlos = cofm.shape[0]
    start = np.broadcast_to(np.asarray(start, dtype=np.float64), (nlos,)).copy()
    direction = np.broadcast_to(np.asarray(direction, dtype=np.int32), (nlos,)).copy()
    return _Particle_Interpolate_Start(int(tau), NBINS, npad, kernel, BOX, VELFAC, ATIME, *LYA, TAUTAIL,
                                       float(front_length), pos, vel, dens, temp, hh, axis, cofm, start, direction)

def _cubic_kernel(q):
    """Cubic SPH kernel as in singleabs.h, support q < 1, normalised to unit volume integral."""
    q = np.asarray(q, dtype=np.float64)
    k = np.where(q < 0.5, 1 - 6 * q**2 + 6 * q**3, 2 * (1 - q)**3)
    return np.where(q < 1, 32. / 4 / np.pi * k, 0.)

def _kernel_column(zlo, zhi, b, h, kernel="cubic", n=200001):
    """Independent line integral of a kernel from zlo to zhi at impact parameter b."""
    zr = np.sqrt(h**2 - b**2)
    zlo, zhi = max(zlo, -zr), min(zhi, zr)
    if zhi <= zlo:
        return 0.
    if kernel == "tophat":
        return 3. / 4 / np.pi * (zhi - zlo)
    z = np.linspace(zlo, zhi, n)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return trapz(_cubic_kernel(np.sqrt(b**2 + z**2) / h), z)

def _random_particles(n=3000, seed=11, vsig=100.):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0, BOX, (n, 3))
    vel = np.clip(rng.normal(0, vsig, (n, 3)), -4 * vsig, 4 * vsig)
    hh = rng.uniform(30, 400, n)
    dens = np.exp(rng.normal(25, 1, n))
    temp = 10**rng.uniform(3.8, 4.5, n)
    nlos = 24
    cofm = pos[:nlos].copy()
    axis = np.array([1, 2, 3] * (nlos // 3), dtype=np.int32)
    start = rng.uniform(0, BOX, nlos)
    direction = np.where(rng.uniform(size=nlos) < 0.5, 1, -1).astype(np.int32)
    return pos, vel, dens, hh, temp, cofm, axis, start, direction

# ---- 1. Column conservation ----

@pytest.mark.parametrize("kernel", list(KERNELS))
def test_column_conservation(kernel):
    """With a full box in front, every sightline keeps all its column: sum_u N_v = sum colden."""
    pos, vel, dens, hh, temp, cofm, axis, start, direction = _random_particles()
    col = interp(pos, vel, dens, hh, cofm, axis, kernel=KERNELS[kernel])
    colv = interp_start(pos, vel, dens, hh, cofm, axis, start, direction, kernel=KERNELS[kernel])
    assert colv.shape == (len(axis), NBINS + 2 * NPAD)
    assert np.all(col.sum(1) > 0)
    #The tophat column is a sum of lengths, exact; the SPH kernels are integrated with an
    #8-point trapezoid rule over each pixel piece, and the pieces differ between the two.
    rtol = 1e-6 if kernel == "tophat" else 2e-3
    np.testing.assert_allclose(colv.sum(1), col.sum(1), rtol=rtol)

# ---- 2. Zero peculiar velocity: N_v is colden, read from the start ----

@pytest.mark.parametrize("kernel", list(KERNELS))
def test_zero_velocity_matches_colden(kernel):
    pos, _, dens, hh, _, cofm, axis, _, _ = _random_particles(seed=5)
    nlos = len(axis)
    m = np.arange(nlos) * 7 % NBINS
    start = m * (BOX / NBINS)
    col = interp(pos, 0., dens, hh, cofm, axis, kernel=KERNELS[kernel])
    for d in (1, -1):
        colv = interp_start(pos, 0., dens, hh, cofm, axis, start, d, kernel=KERNELS[kernel])
        assert np.all(colv[:, :NPAD] == 0) and np.all(colv[:, NPAD + NBINS:] == 0)
        k = np.arange(NBINS)
        for i in range(nlos):
            #Pixel npad+k holds [k, k+1) pixels from the start towards the observer.
            ref = col[i, (m[i] + k) % NBINS] if d == 1 else col[i, (m[i] - 1 - k) % NBINS]
            np.testing.assert_allclose(colv[i, NPAD:NPAD + NBINS], ref, rtol=1e-10, atol=1e-10 * ref.max())

def test_velocity_shift():
    """A peculiar velocity moves the column by v along +axis, which is -v along direction -1."""
    x = 4000.
    pos = [[x, 500., 500.]]
    cofm, axis = [[0., 500., 500.]], 1
    col0 = interp_start(pos, 0., 1e20, 200., cofm, axis, 0., 1)[0]
    for d in (1, -1):
        col0 = interp_start(pos, 0., 1e20, 200., cofm, axis, 0., d)[0]
        colv = interp_start(pos, [30., 0., 0.], 1e20, 200., cofm, axis, 0., d)[0]
        shift = int(round(d * 30. / DVBIN))
        np.testing.assert_allclose(colv, np.roll(col0, shift), rtol=1e-10, atol=1e-12 * col0.max())

# ---- 3. The start cut ----

@pytest.mark.parametrize("kernel", list(KERNELS))
def test_front_plus_behind(kernel):
    """Gas in front of the start (one way, length l) plus gas behind it (the other way, the rest of
    the box) is all the gas, for any start and either direction."""
    pos, vel, dens, hh, _, cofm, axis, start, direction = _random_particles(seed=7)
    total = interp_start(pos, vel, dens, hh, cofm, axis, start, direction, kernel=KERNELS[kernel]).sum(1)
    for ell in (0.5 * BOX, 0.2 * BOX):
        front = interp_start(pos, vel, dens, hh, cofm, axis, start, direction, kernel=KERNELS[kernel], front_length=ell)
        behind = interp_start(pos, vel, dens, hh, cofm, axis, start, -direction, kernel=KERNELS[kernel], front_length=BOX - ell)
        assert np.any(front.sum(1) < 0.9 * total) and np.any(behind.sum(1) < 0.9 * total)
        rtol = 1e-12 if kernel == "tophat" else 2e-3
        np.testing.assert_allclose(front.sum(1) + behind.sum(1), total, rtol=rtol)

@pytest.mark.parametrize("kernel", ["tophat", "cubic"])
@pytest.mark.parametrize("d", [1, -1])
def test_straddling_particle_kernel_fraction(kernel, d):
    """A particle across the start contributes, near the start, the part of its kernel column in front
    of it. With a full box in front, the rest appears at the far end."""
    h, b, s = 300., 120., 5000.
    dz = 0.3 * h                        #particle centre is dz in front of the start
    x = s + d * dz
    pos = [[x, 500. + b, 500.]]
    cofm, axis = [[0., 500., 500.]], 1
    tot = _kernel_column(-h, h, b, h, kernel)
    expect = _kernel_column(-dz, h, b, h, kernel) / tot
    colv = interp_start(pos, 0., 1., h, cofm, axis, s, d, kernel=KERNELS[kernel])[0]
    near = colv[:NPAD + NBINS // 2].sum()
    far = colv[NPAD + NBINS // 2:].sum()
    rtol = 1e-12 if kernel == "tophat" else 2e-3
    np.testing.assert_allclose(near / (near + far), expect, rtol=rtol)
    np.testing.assert_allclose((near + far), tot, rtol=rtol)
    #The far-end part sits at the end of the box.
    assert np.all(colv[NPAD + NBINS // 2:NPAD + NBINS - 3] == 0)
    #A particle exactly at the start splits in half.
    pos0 = [[s, 500. + b, 500.]]
    colv = interp_start(pos0, 0., 1., h, cofm, axis, s, d, kernel=KERNELS[kernel])[0]
    np.testing.assert_allclose(colv[:NPAD + NBINS // 2].sum() / colv.sum(), 0.5, rtol=rtol)

@pytest.mark.parametrize("d", [1, -1])
def test_infalling_gas_behind_start(d):
    """Gas behind the start moving towards the observer at 500 km/s lies in front of the start in
    redshift space, but it is behind the source and must not absorb near it."""
    h, s = 100., 5000.
    x = s - d * 2.5 * h                 #behind the start, clear of it
    v = d * 500.                        #towards the observer
    pos = [[x, 500., 500.]]
    cofm, axis = [[0., 500., 500.]], 1
    #A cut made after binning in redshift space would keep it: its offset is positive.
    offset = VELFAC * (-2.5 * h) + 500.
    assert offset > 0
    for tau in (False, True):
        out = interp_start(pos, [v, 0, 0], 1e12, h, cofm, axis, s, d, tau=tau, front_length=0.5 * BOX)[0]
        assert np.all(out == 0)
        #With a full box in front, it is at the far end, one box away, not near the start.
        out = interp_start(pos, [v, 0, 0], 1e12, h, cofm, axis, s, d, tau=tau)[0]
        k_far = NPAD + int(np.floor((VELFAC * (BOX - 2.5 * h) + 500.) / DVBIN))
        assert out.sum() > 0
        if tau:
            #Only the far end gas's damping wing reaches back here.
            assert np.all(out[:NPAD + NBINS // 2] < 1e-5)
        else:
            assert np.all(out[:k_far - 10] == 0)

@pytest.mark.parametrize("kernel", list(KERNELS))
def test_mirror_symmetry(kernel):
    """Mirroring the box along the sightline axis, flipping the velocities and the direction, and
    mirroring the start gives the same output."""
    pos, vel, dens, hh, temp, cofm, axis, start, direction = _random_particles(seed=3)
    axis = np.ones_like(axis)
    out = {}
    for tau in (False, True):
        a = interp_start(pos, vel, dens, hh, cofm, axis, start, direction, tau=tau, temp=temp, kernel=KERNELS[kernel], front_length=0.7 * BOX)
        mpos, mvel = pos.copy(), vel.copy()
        mpos[:, 0] = BOX - pos[:, 0]
        mvel[:, 0] = -vel[:, 0]
        b = interp_start(mpos, mvel, dens, hh, cofm, axis, BOX - start, -direction, tau=tau, temp=temp, kernel=KERNELS[kernel], front_length=0.7 * BOX)
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12 * a.max())
        out[tau] = a
    assert np.all(out[False].sum(1) > 0)

# ---- Lines from the start ----

@pytest.mark.parametrize("kernel", list(KERNELS))
@pytest.mark.parametrize("d", [1, -1])
def test_tau_start_matches_upstream_inside(kernel, d):
    """For gas well inside the front interval, tau from the start is the upstream tau read from the start.
    Upstream wraps periodically and stops each profile half a box from its particle, so the particles
    are kept far enough from both ends of the front interval that neither matters."""
    rng = np.random.default_rng(2)
    n = 20
    pos = np.column_stack([rng.uniform(3500, 6500, n), 500 + rng.uniform(-50, 50, n), 500 + rng.uniform(-50, 50, n)])
    vel = np.column_stack([rng.normal(0, 30, n), np.zeros(n), np.zeros(n)])
    temp = 10**rng.uniform(3.8, 4.5, n)
    cofm, axis = [[0., 500., 500.]], 1
    dens = np.full(n, 3e10)
    tau = interp(pos, vel, dens, 150., cofm, axis, tau=True, temp=temp, kernel=KERNELS[kernel])[0]
    taus = interp_start(pos, vel, dens, 150., cofm, axis, 0., d, tau=True, temp=temp, kernel=KERNELS[kernel])[0]
    ref = tau if d == 1 else tau[::-1]
    assert ref.max() > 0.1
    #Profiles are cut where they fall below tautail, and upstream can wrap a wing below that level.
    np.testing.assert_allclose(taus[NPAD:NPAD + NBINS], ref, rtol=1e-9, atol=n * 5 * TAUTAIL)
    assert np.all(taus[:NPAD] < n * 5 * TAUTAIL) and np.all(taus[NPAD + NBINS:] < n * 5 * TAUTAIL)

@pytest.mark.parametrize("d", [1, -1])
def test_tau_start_straddling_scaled(d):
    """A particle across the start has its tau scaled by its kernel fraction in front."""
    h, s, b = 300., 5000., 50.
    cofm, axis = [[0., 500., 500.]], 1
    pos_in = [[s + d * 2000., 500. + b, 500.]]
    pos_st = [[s + d * 0.25 * h, 500. + b, 500.]]
    whole = interp_start(pos_in, 0., 1e13, h, cofm, axis, s, d, tau=True, front_length=0.5 * BOX)[0]
    part = interp_start(pos_st, 0., 1e13, h, cofm, axis, s, d, tau=True, front_length=0.5 * BOX)[0]
    frac = _kernel_column(-0.25 * h, h, b, h) / _kernel_column(-h, h, b, h)
    #Same profile shape, centred on the particle: compare the integrals.
    np.testing.assert_allclose(part.sum() / whole.sum(), frac, rtol=3e-3)
    #The profile is centred on the particle, so the pixel just behind the start has some absorption.
    assert part[NPAD - 1] > 0

# ---- Argument checking ----

def test_bad_arguments():
    pos, vel, dens, hh, temp, cofm, axis, start, direction = _random_particles(n=10)
    with pytest.raises(ValueError):
        interp_start(pos, vel, dens, hh, cofm, axis, start, 2 * direction)
    with pytest.raises(ValueError):
        interp_start(pos, vel, dens, hh, cofm, axis, start, direction, front_length=2 * BOX)

# ---- Regression: the upstream C path is unchanged ----

def test_upstream_bitwise_unchanged():
    """The upstream interpolation gives bitwise the arrays master did (make_interp_reference.py)."""
    ref = np.load(os.path.join(os.path.dirname(__file__), "interp_master_reference.npz"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("make_ref", os.path.join(os.path.dirname(__file__), "make_interp_reference.py"))
    make_ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(make_ref)
    d = make_ref.inputs()
    for key in ("box", "pos", "vel", "hh", "dens", "temp", "cofm", "axis"):
        assert np.array_equal(d[key], ref[key])
    for kernel in (0, 1, 3):
        for get_tau in (0, 1):
            assert np.array_equal(make_ref.run(d, kernel, get_tau), ref[f"k{kernel}_tau{get_tau}"])
