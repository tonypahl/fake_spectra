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
    front_length = np.broadcast_to(np.asarray(front_length, dtype=np.float64), (nlos,)).copy()
    return _Particle_Interpolate_Start(int(tau), NBINS, npad, kernel, BOX, VELFAC, ATIME, *LYA, TAUTAIL,
                                       front_length, pos, vel, dens, temp, hh, axis, cofm, start, direction)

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

def test_voronoi_kernel():
    """The Voronoi mesh kernel: zero velocity gives colden read from the start; velocities keep the column."""
    rng = np.random.default_rng(4)
    n = 600
    pos = np.column_stack([rng.uniform(0, BOX, n), 500 + rng.normal(0, 60, n), 500 + rng.normal(0, 60, n)])
    hh = rng.uniform(100, 300, n)
    dens = np.exp(rng.normal(25, 1, n))
    cofm, axis = [[0., 500., 500.], [0., 480., 530.]], 1
    col = interp(pos, 0., dens, hh, cofm, axis, kernel=2)
    m = np.array([0, 30])
    k = np.arange(NBINS)
    for d in (1, -1):
        colv = interp_start(pos, 0., dens, hh, cofm, axis, m * BOX / NBINS, d, kernel=2)
        for i in range(2):
            ref = col[i, (m[i] + k) % NBINS] if d == 1 else col[i, (m[i] - 1 - k) % NBINS]
            np.testing.assert_allclose(colv[i, NPAD:NPAD + NBINS], ref, rtol=1e-10, atol=1e-10 * ref.max())
        vel = np.column_stack([rng.normal(0, 100, n), np.zeros(n), np.zeros(n)])
        colv = interp_start(pos, vel, dens, hh, cofm, axis, m * BOX / NBINS + 37., d, kernel=2)
        np.testing.assert_allclose(colv.sum(1), col.sum(1), rtol=1e-10)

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

# ---- 4. The LyC optical depth ----

from fake_spectra import lyc

def _tau_lyc_numpy(cols, onepz, wave_obs, sigma0=6.3e-18, edge=912.):
    """Independent LyC tau: sort absorbers by the observed wavelength of their edge and accumulate
    N/(1+z)^3 bluewards, as lyc_tigm.absorb does."""
    edge_obs = edge * onepz
    order = np.argsort(edge_obs)
    weights = (cols / onepz**3)[order]
    tail = np.cumsum(weights[::-1])[::-1]          #sum over absorbers whose edge is at or above index
    first = np.searchsorted(edge_obs[order], wave_obs, side="left")
    acc = np.where(first < len(tail), tail[np.minimum(first, len(tail) - 1)], 0.)
    return sigma0 * (wave_obs / edge)**3 * acc

def test_lyc_tau_single_pixel():
    """One pixel of column N at offset u: tau = N sigma0 (lambda/(1+z_u)/912)^3 bluewards of the
    absorber's edge, and zero redwards."""
    z0, u, ncol = 3.0, 1234.5, 1e17
    offsets = np.array([-10., u, 2000.])
    cols = np.array([0., ncol, 0.])
    wave = np.linspace(3000, 4000, 2001)
    tau = lyc.lyc_tau(cols, offsets, z0, wave, "hubble")
    onepz = (1 + z0) * np.exp(-u / lyc.C_KMS)
    rest = wave / onepz
    np.testing.assert_allclose(tau[rest <= 912], ncol * 6.3e-18 * (rest[rest <= 912] / 912)**3, rtol=1e-12)
    assert np.all(tau[rest > 912] == 0)
    assert np.any(rest > 912) and np.any(rest <= 912)

def test_lyc_tau_particle_vs_numpy():
    """LyC tau from the N_v of one synthetic particle, against an independent implementation."""
    pos = [[4000., 500., 500.]]
    cofm, axis = [[0., 500., 500.]], 1
    for d in (1, -1):
        colv = interp_start(pos, [80., 0, 0], 1e15, 300., cofm, axis, 1000., d)
        offsets = (np.arange(colv.shape[1]) - NPAD + 0.5) * DVBIN
        wave = np.linspace(3300, 3700, 4001)
        tau = lyc.lyc_tau(colv, offsets, 3.0, wave, "hubble")
        assert tau.shape == (1, wave.size)
        onepz = 4.0 * np.exp(-offsets / 299792.458)
        ref = _tau_lyc_numpy(colv[0], onepz, wave)
        assert ref.max() > 0
        np.testing.assert_allclose(tau[0], ref, rtol=1e-12, atol=1e-14 * ref.max())

def test_offset_redshifts_cosmology():
    """With a cosmology, the offset is a comoving distance in front of the start."""
    from scipy.integrate import quad
    om, z0 = 0.3, 3.0
    velfac = 100 * np.sqrt(om * (1 + z0)**3 + 1 - om) / (1 + z0) / 1e3
    offsets = np.array([-2000., 0., 5000., 13000.])
    zz = lyc.offset_redshifts(offsets, z0, {"velfac": velfac, "omega_m": om})
    for u, z in zip(offsets, zz):
        chi = quad(lambda x: 299792.458 / (100 * np.sqrt(om * (1 + x)**3 + 1 - om)), z, z0)[0] * 1e3
        np.testing.assert_allclose(chi, u / velfac, rtol=1e-6, atol=1e-3)
    #Without one, d ln(1+z) = -du/c.
    np.testing.assert_allclose(lyc.offset_redshifts(offsets, z0, "hubble"), 4 * np.exp(-offsets / 299792.458) - 1, rtol=1e-14)
    assert lyc.offset_redshifts([], z0, {"velfac": velfac, "omega_m": om}).size == 0

def test_cross_sections():
    wave = np.array([500., 800., 900., 911.7, 911.76, 912., 913.])
    pl = lyc.sigma_powerlaw(wave)
    ve = lyc.sigma_verner(wave)
    assert np.all(pl[wave > 912] == 0) and np.all(ve[wave > 911.753] == 0)
    #Verner et al. (1996): 6.3e-18 cm^2 at the edge, falling more slowly than lambda^3 away from it.
    np.testing.assert_allclose(ve[3], 6.3e-18, rtol=0.02)
    np.testing.assert_allclose(ve[2] / pl[2], 1, rtol=0.03)
    assert ve[0] / pl[0] > 1
    tau_pl = lyc.lyc_tau([1e17], [0.], 3.0, [3000.], "hubble", cross_section="powerlaw")
    tau_ve = lyc.lyc_tau([1e17], [0.], 3.0, [3000.], "hubble", cross_section="verner")
    np.testing.assert_allclose(tau_ve / tau_pl, lyc.sigma_verner(750.) / lyc.sigma_powerlaw(750.), rtol=1e-12)

# ---- The Spectra interface, on a small synthetic bigfile snapshot ----

def _write_snapshot(base, npart=400, seed=0):
    """A small MP-Gadget-like bigfile snapshot: base/PART_017."""
    bigfile = pytest.importorskip("bigfile")
    rng = np.random.default_rng(seed)
    box = 10000.
    f = bigfile.BigFile(os.path.join(base, "PART_017"), create=True)
    hdr = f.create("Header", None, 0)
    for key, val in (("BoxSize", [box]), ("Time", [0.25]), ("HubbleParam", [0.7]), ("Omega0", [0.3]),
                     ("OmegaLambda", [0.7]), ("OmegaBaryon", [0.046])):
        hdr.attrs[key] = np.array(val, dtype=np.float64)
    hdr.attrs["TotNumPart"] = np.array([npart, 0, 0, 0, 0, 0], dtype=np.uint64)
    hdr.attrs["UsePeculiarVelocity"] = np.array([1], dtype=np.int32)
    hdr.close()
    pos = rng.uniform(0, box, (npart, 3))
    #Concentrate the gas around a few lines, so that every sightline sees some.
    pos[:, 1:] = 500. + rng.normal(0, 150., (npart, 2))
    blocks = {"Position": pos, "Velocity": rng.normal(0, 80, (npart, 3)).astype(np.float32),
              "SmoothingLength": rng.uniform(200, 800, npart).astype(np.float32),
              "Density": (10**rng.uniform(-6, -3, npart)).astype(np.float32),
              "InternalEnergy": np.full(npart, 200., dtype=np.float32),
              "ElectronAbundance": np.full(npart, 1.16, dtype=np.float32),
              "NeutralHydrogenFraction": (10**rng.uniform(-5, -2, npart)).astype(np.float32)}
    for name, data in blocks.items():
        dtype = (data.dtype, data.shape[1]) if data.ndim == 2 else data.dtype
        blk = f.create("0/" + name, dtype, npart, Nfile=1)
        blk.write(0, data)
        blk.close()
    f.close()
    return box

def _spectra(base, **kwargs):
    from fake_spectra import spectra
    cofm = np.array([[0., 500., 500.], [0., 450., 520.], [3000., 500., 480.]] * 2)
    axis = np.array([1, 1, 1, 1, 1, 1], dtype=np.int32)
    return spectra.Spectra(17, base, cofm, axis, res=10., reload_file=True, savedir=base, savefile="spec.hdf5", quiet=True, **kwargs)

def test_spectra_start_roundtrip(tmp_path):
    base = str(tmp_path)
    _write_snapshot(base)
    from fake_spectra import spectra
    start = np.array([100., 2000., 5000., 7000., 9900., 0.])
    direction = np.array([1, -1, 1, -1, 1, -1], dtype=np.int32)
    spec = _spectra(base, start=start, direction=direction, lyc_pad=500.)
    colden = spec.get_col_density("H", 1)
    colv = spec.get_colden_vel("H", 1)
    tau = spec.get_tau_start("H", 1, 1215)
    assert colv.shape == tau.shape == (6, spec.nbins + 2 * spec.npad)
    assert spec.npad == int(np.ceil(500. / spec.dvbin))
    np.testing.assert_array_equal(spec.front_length, spec.box)
    assert np.all(colden.sum(1) > 0)
    np.testing.assert_allclose(colv.sum(1), colden.sum(1), rtol=2e-3)
    edges = spec.start_velocity_offsets(edges=True)
    assert edges.size == colv.shape[1] + 1 and edges[spec.npad] == 0
    np.testing.assert_allclose(np.diff(edges), spec.dvbin)
    spec.save_file()
    spec2 = spectra.Spectra(17, base, None, None, savedir=base, savefile="spec.hdf5", quiet=True, res=None)
    np.testing.assert_array_equal(spec2.start, start)
    np.testing.assert_array_equal(spec2.direction, direction)
    assert spec2.npad == spec.npad
    np.testing.assert_array_equal(spec2.front_length, spec.front_length)
    np.testing.assert_array_equal(spec2.get_colden_vel("H", 1), colv)
    np.testing.assert_array_equal(spec2.get_tau_start("H", 1, 1215), tau)
    np.testing.assert_array_equal(spec2.get_col_density("H", 1), colden)
    spec3 = spectra.Spectra(17, base, None, None, savedir=base, savefile="spec.hdf5", quiet=True, res=None, sightlines=[1, 4])
    np.testing.assert_array_equal(spec3.start, start[[1, 4]])
    np.testing.assert_array_equal(spec3.get_colden_vel("H", 1), colv[[1, 4]])
    np.testing.assert_array_equal(spec3.front_length, [spec.box, spec.box])
    #Arguments which disagree with the savefile are refused.
    with pytest.raises(ValueError):
        spectra.Spectra(17, base, None, None, savedir=base, savefile="spec.hdf5", quiet=True, res=None, start=start + 1, direction=direction)
    spectra.Spectra(17, base, None, None, savedir=base, savefile="spec.hdf5", quiet=True, res=None, start=start, direction=direction)
    #lyc_cosmology's velfac is per kpc/h whatever the code length unit.
    cosmo = spec.lyc_cosmology()
    np.testing.assert_allclose(cosmo["velfac"], spec.Hz / (1 + spec.red) / 1e3 / spec.hubble, rtol=1e-6)
    wave = np.linspace(3200, 3700, 50)
    np.testing.assert_allclose(spec2.get_lyc_tau(wave), lyc.lyc_tau(colv, spec.start_velocity_offsets(), spec.red, wave, cosmo), rtol=1e-12)

def test_spectra_without_start(tmp_path):
    """No start: nothing new in the savefile, and the start getters refuse."""
    import h5py
    base = str(tmp_path)
    _write_snapshot(base)
    spec = _spectra(base)
    spec.get_col_density("H", 1)
    with pytest.raises(ValueError):
        spec.get_colden_vel("H", 1)
    spec.save_file()
    with h5py.File(os.path.join(base, "spec.hdf5"), "r") as f:
        assert "colden_vel" not in f and "tau_start" not in f and "start" not in f["spectra"]
    with pytest.raises(ValueError):
        _spectra(base, start=np.zeros(6))

# ---- 6/7. The mini snapshot, end to end, and the lyc_tigm cross-check ----

MINI = os.path.join(os.path.dirname(__file__), "..", "..", "scratch_lyc", "mini")

@pytest.fixture(scope="module")
def mini_spectra():
    bigfile = pytest.importorskip("bigfile")
    if not os.path.exists(os.path.join(MINI, "PART_017")):
        pytest.skip("mini snapshot missing: run scratch_lyc/make_mini_snapshot.py")
    from fake_spectra import spectra
    f = bigfile.BigFile(os.path.join(MINI, "PART_017"), "r")
    dens = f["0/Density"][:] * f["0/NeutralHydrogenFraction"][:]
    pos = f["0/Position"][:]
    rng = np.random.default_rng(1)
    #Through the densest neutral gas, and through random particles of the groups.
    idx = np.concatenate([np.argsort(dens)[-4:], rng.choice(len(dens), 4, replace=False)])
    cofm = pos[idx]
    axis = np.array([1, 2, 3, 1, 2, 3, 1, 2], dtype=np.int32)
    start = cofm[np.arange(8), axis - 1]
    direction = np.array([1, -1] * 4, dtype=np.int32)
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        spec = spectra.Spectra(17, MINI, cofm, axis, res=10., reload_file=True, savedir=tmp, quiet=True,
                               start=start, direction=direction, lyc_pad=3000.)
        yield spec

def test_mini_snapshot_conservation(mini_spectra):
    spec = mini_spectra
    colden = spec.get_col_density("H", 1)
    colv = spec.get_colden_vel("H", 1)
    assert np.all(colden.sum(1) > 1e12)
    np.testing.assert_allclose(colv.sum(1), colden.sum(1), rtol=2e-3)

def test_lyc_tigm_crosscheck(mini_spectra):
    """LyC tau from N_v, against lyc_tigm.absorb.absorber_taus fed the same pixels as absorbers."""
    absorb = pytest.importorskip("lyc_tigm.absorb")
    data = pytest.importorskip("lyc_tigm.data")
    spec = mini_spectra
    colv = spec.get_colden_vel("H", 1)
    i = 4
    offsets = spec.start_velocity_offsets()
    cosmo = spec.lyc_cosmology()
    keep = colv[i] > 0
    zs = lyc.offset_redshifts(offsets[keep], spec.red, cosmo)
    zref = spec.red
    waves = np.arange(700., 930., 0.1)
    tau_lyc_g, _ = absorb.absorber_taus(waves, zref, zs, colv[i][keep], data.load_lyman_coeff())
    ref = tau_lyc_g.sum(axis=0)
    tau = lyc.lyc_tau(colv[i], offsets, zref, waves * (1 + zref), cosmology=cosmo)
    assert ref.max() > 1e-3
    np.testing.assert_allclose(tau, ref, rtol=1e-10, atol=1e-12 * ref.max())


def test_pixel_placement_independent():
    """Per-pixel N_v against an independent sampling of each tophat kernel: cut at
    xi = d (x - s) mod box < front_length, then binned at u = velfac xi + d v. Particles straddle
    the start and the far end; both directions, a full and a short front."""
    rng = np.random.default_rng(21)
    n = 40
    s = 3000.
    x = np.concatenate([s + rng.uniform(-300, 300, n // 2), rng.uniform(0, BOX, n // 2)])
    b = rng.uniform(0, 100, n)
    pos = np.column_stack([x, 500. + b, np.full(n, 500.)])
    hh = rng.uniform(150, 400, n)
    vel = np.column_stack([rng.normal(0, 300, n), np.zeros(n), np.zeros(n)])
    dens = rng.uniform(1, 2, n)
    cofm, axis = [[0., 500., 500.]], 1
    nsamp = 200000
    for d in (1, -1):
        for ell in (BOX, 0.3 * BOX):
            colv = interp_start(pos, vel, dens, hh, cofm, axis, s, d, kernel=0, front_length=ell)[0]
            ref = np.zeros_like(colv)
            for i in range(n):
                zr = np.sqrt(hh[i]**2 - b[i]**2)
                z = -zr + (np.arange(nsamp) + 0.5) * (2 * zr / nsamp)
                xi = np.mod(d * (x[i] + z - s), BOX)
                keep = xi < ell
                u = VELFAC * xi[keep] + d * vel[i, 0]
                k = np.floor(u / DVBIN).astype(int) + NPAD
                ok = (k >= 0) & (k < ref.size)
                ref += np.bincount(k[ok], minlength=ref.size) * dens[i] * 3 / 4 / np.pi * (2 * zr / nsamp)
            assert ref[:NPAD].sum() > 0 and ref[NPAD + NBINS // 2:].sum() > 0
            np.testing.assert_allclose(colv, ref, rtol=1e-3, atol=1e-4 * ref.max())

def test_per_sightline_front_length():
    """front_length is per sightline: two copies of a line with different lengths."""
    pos, vel, dens, hh, _, cofm, axis, start, direction = _random_particles(seed=9)
    ell = np.where(np.arange(len(axis)) % 2 == 0, 0.25 * BOX, 0.8 * BOX)
    both = interp_start(pos, vel, dens, hh, cofm, axis, start, direction, front_length=ell)
    for value in (0.25 * BOX, 0.8 * BOX):
        one = interp_start(pos, vel, dens, hh, cofm, axis, start, direction, front_length=value)
        rows = ell == value
        np.testing.assert_array_equal(both[rows], one[rows])

@pytest.mark.parametrize("d", [1, -1])
def test_tau_far_end(d):
    """With a full box in front, a particle straddling the start puts the rest of its line at the far end,
    centred one box from it."""
    h, s = 300., 5000.
    cofm, axis = [[0., 500., 500.]], 1
    pos = [[s + d * 0.25 * h, 500., 500.]]
    tau = interp_start(pos, 0., 1e11, h, cofm, axis, s, d, tau=True)[0]
    near = tau[:NPAD + NBINS // 2]
    far = tau[NPAD + NBINS // 2:]
    assert near.sum() > 0 and far.sum() > 0
    #The particle centre is at xi = 0.25 h near the start and xi = box + 0.25 h at the far end.
    kfar = NPAD + int(np.floor(VELFAC * (BOX + 0.25 * h) / DVBIN))
    knear = NPAD + int(np.floor(VELFAC * 0.25 * h / DVBIN))
    assert np.argmax(tau) == knear
    assert NPAD + NBINS // 2 + np.argmax(far) == kfar
    frac = _kernel_column(-0.25 * h, h, 0., h) / _kernel_column(-h, h, 0., h)
    np.testing.assert_allclose(near.sum() / (near.sum() + far.sum()), frac, rtol=3e-3)

@pytest.mark.parametrize("d", [1, -1])
def test_tau_start_voronoi(d):
    """tau from the start with the Voronoi kernel is the upstream tau read from the start, away from the ends.
    Voronoi cells fill the whole line, so the end cells straddle the start: there upstream wraps them."""
    rng = np.random.default_rng(6)
    n = 300
    pos = np.column_stack([rng.uniform(3500, 6500, n), 500 + rng.normal(0, 40, n), 500 + rng.normal(0, 40, n)])
    vel = np.column_stack([rng.normal(0, 30, n), np.zeros(n), np.zeros(n)])
    hh = rng.uniform(100, 200, n)
    cofm, axis = [[0., 500., 500.]], 1
    dens = np.full(n, 1e10)
    tau = interp(pos, vel, dens, hh, cofm, axis, tau=True, kernel=2)[0]
    taus = interp_start(pos, vel, dens, hh, cofm, axis, 0., d, tau=True, kernel=2)[0]
    ref = tau if d == 1 else tau[::-1]
    mid = slice(45, 65)
    assert ref[mid].min() > 0.01
    np.testing.assert_allclose(taus[NPAD:NPAD + NBINS][mid], ref[mid], rtol=1e-9, atol=n * 5 * TAUTAIL)

def test_verner_hydrogenic():
    """The Verner et al. (1996) fit against the exact hydrogenic cross section, 13.6 eV to 1 keV."""
    nu = np.geomspace(1.0001, 1000. / 13.598, 200)
    eps = np.sqrt(nu - 1)
    exact = 6.304e-18 * nu**-4 * np.exp(4 - 4 * np.arctan(eps) / eps) / (1 - np.exp(-2 * np.pi / eps))
    np.testing.assert_allclose(lyc.sigma_verner(911.753 / nu), exact, rtol=1e-2)

def test_offset_redshifts_match_lyc_tigm_grid():
    """offset_redshifts with the spectra's cosmology reproduces lyc_tigm's stitched redshift grid."""
    utils = pytest.importorskip("lyc_tigm.priya.utils")
    from astropy.cosmology import FlatLambdaCDM
    h, om, z0, box_mpch, npx = 0.7, 0.3, 3.0, 120., 60
    zs, _ = utils.init_z_lambda_array(z0, box_mpch, FlatLambdaCDM(H0=100 * h, Om0=om), npx, wmin=None)
    velfac = 100 * np.sqrt(om * (1 + z0)**3 + 1 - om) / (1 + z0) / 1e3
    dx = box_mpch * 1e3 / npx
    np.testing.assert_allclose(lyc.offset_redshifts(np.arange(npx) * dx * velfac, z0, {"velfac": velfac, "omega_m": om}), zs, atol=1e-6)
