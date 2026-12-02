"""H I Lyman continuum optical depth from a column density binned in velocity space.

The continuum cross section changes on velocity scales of ~c, far wider than any line, so the
continuum optical depth of a sightline needs only its H I column in each velocity pixel,
N_v(u) (Spectra.get_colden_vel): gas at redshift z_u absorbs every observed wavelength with
lambda_obs / (1 + z_u) below the Lyman edge, with tau = N_v sigma(lambda_obs / (1 + z_u)).

Velocity offsets u (km/s) are measured from the start of the sightline towards the observer
(Spectra.start_velocity_offsets). fake_spectra makes them with one velfac, a H(z_start) dchi,
over the whole box, so the redshift of gas at offset u comes from turning u back into comoving
distance in front of the start (cosmology = Spectra.lyc_cosmology()), the mapping lyc_tigm uses
to stitch boxes. cosmology="hubble" instead uses 1 + z_u = (1 + z_start) exp(-u/c), which
treats H as constant: across a 120 Mpc/h box at z = 3 it is off by dz = 0.0016.

The source: offsets are from the Hubble velocity of the start point. A source with peculiar
velocity v_s along the sightline's +axis sits at u_s = direction * v_s; to use source rest-frame
wavelengths, pass wave_obs = wave_rest * (1 + z_start) * exp(-u_s / c).
"""

import numpy as np
from scipy import integrate, interpolate

#Speed of light in km/s
C_KMS = 299792.458
#Lyman edge and cross section at the edge, as lyc_tigm.absorb.absorber_taus uses them (Angstrom, cm^2).
#The H I ionisation edge is at 911.753 Angstrom.
LAMBDA_EDGE = 912.0
SIGMA_EDGE = 6.3e-18
#h c in eV Angstrom
HC_EV_ANG = 12398.41984

def sigma_powerlaw(wave_rest, sigma0=SIGMA_EDGE, lambda_edge=LAMBDA_EDGE):
    """H I photoionisation cross section (cm^2) at rest wavelengths wave_rest (Angstrom):
    sigma0 (lambda / lambda_edge)^3 at and below the edge, zero above it."""
    wave_rest = np.asarray(wave_rest, dtype=np.float64)
    return np.where(wave_rest <= lambda_edge, sigma0 * (wave_rest / lambda_edge)**3, 0.)

def sigma_verner(wave_rest, lambda_edge=911.753):
    """H I photoionisation cross section (cm^2) from the fit of Verner et al. (1996, ApJ 465, 487),
    zero above lambda_edge (the H I ionisation edge, 13.598 eV)."""
    wave_rest = np.asarray(wave_rest, dtype=np.float64)
    energy = HC_EV_ANG / np.maximum(wave_rest, 1e-30)
    #Fit parameters for H I (Z=1, N=1): E0 [eV], sigma0 [Mb], ya, P; yw = y0 = y1 = 0.
    e0, s0, ya, pp = 4.298e-1, 5.475e4, 3.288e1, 2.963
    x = energy / e0
    y = x
    fy = (x - 1)**2 * y**(0.5 * pp - 5.5) * (1 + np.sqrt(y / ya))**(-pp)
    return np.where(wave_rest <= lambda_edge, s0 * fy * 1e-18, 0.)

CROSS_SECTIONS = {"powerlaw": sigma_powerlaw, "verner": sigma_verner}

def offset_redshifts(offsets, z_start, cosmology):
    """Redshift of gas at velocity offsets (km/s) towards the observer from a start at z_start.

    cosmology: "hubble" for 1 + z = (1 + z_start) exp(-u/c). Otherwise a dict with keys
    velfac (km/s per comoving kpc/h), omega_m and optionally omega_l (default 1 - omega_m):
    u / velfac is the comoving distance (kpc/h) in front of the start, and z is found from the
    LCDM comoving distance with H(z) = 100 h sqrt(omega_m (1+z)^3 + omega_l), the H(z)
    fake_spectra uses for velfac."""
    offsets = np.asarray(offsets, dtype=np.float64)
    if isinstance(cosmology, str):
        if cosmology != "hubble":
            raise ValueError("cosmology must be a dict or 'hubble'")
        return (1 + z_start) * np.exp(-offsets / C_KMS) - 1
    if offsets.size == 0:
        return np.empty_like(offsets)
    velfac = cosmology["velfac"]
    omega_m = cosmology["omega_m"]
    omega_l = cosmology.get("omega_l", 1 - omega_m)
    #Comoving distance in kpc/h over which to tabulate, with margin.
    dist = offsets / velfac
    span = np.max(np.abs(dist)) * 1.2 + 1.
    #Comoving distance from z_start: d chi = c dz / H(z) (kpc/h for H in units of 100 h km/s/Mpc).
    def dchi_dz(zz):
        return C_KMS / (100. * np.sqrt(omega_m * (1 + zz)**3 + omega_l)) * 1e3
    hz0 = 100. * np.sqrt(omega_m * (1 + z_start)**3 + omega_l)
    dz_span = span / (C_KMS / hz0 * 1e3) * (1 + z_start) + 1e-3
    zgrid = np.linspace(max(z_start - dz_span, -0.99), z_start + dz_span, 4001)
    chi = integrate.cumulative_trapezoid(dchi_dz(zgrid), zgrid, initial=0.)
    chi -= np.interp(z_start, zgrid, chi)
    zofchi = interpolate.interp1d(chi, zgrid, kind="cubic")
    return zofchi(-dist)

def lyc_tau(colden_vel, offsets, z_start, wave_obs, cosmology, cross_section="powerlaw", chunk=2048, **sigma_args):
    """Lyman continuum optical depth of gas with H I columns colden_vel (cm^-2) in velocity pixels
    centred on offsets (km/s, towards the observer from a start at redshift z_start), at observed
    wavelengths wave_obs (Angstrom).

    colden_vel: (npix,) or (nlos, npix), e.g. Spectra.get_colden_vel("H", 1).
    offsets: (npix,), e.g. Spectra.start_velocity_offsets().
    cross_section: "powerlaw" (sigma_powerlaw, as lyc_tigm.absorb) or "verner" (sigma_verner),
        or a function of rest wavelength in Angstrom returning cm^2.
    cosmology: Spectra.lyc_cosmology(), or "hubble"; see offset_redshifts.
    sigma_args: passed to the cross section function (e.g. lambda_edge, sigma0).
    Returns tau with shape (nwave,) or (nlos, nwave)."""
    colden_vel = np.asarray(colden_vel, dtype=np.float64)
    wave_obs = np.asarray(wave_obs, dtype=np.float64)
    sigma = CROSS_SECTIONS[cross_section] if isinstance(cross_section, str) else cross_section
    onepz = 1 + offset_redshifts(offsets, z_start, cosmology)
    single = colden_vel.ndim == 1
    cols = np.atleast_2d(colden_vel)
    if cols.shape[1] != np.size(onepz):
        raise ValueError("colden_vel has %d pixels but there are %d offsets" % (cols.shape[1], np.size(onepz)))
    #Pixels with no column cannot absorb.
    used = np.flatnonzero(np.any(cols != 0, axis=0))
    cols = cols[:, used]
    onepz = onepz[used]
    tau = np.zeros((cols.shape[0], np.size(wave_obs)))
    for i in range(0, np.size(wave_obs), chunk):
        ww = wave_obs[i:i + chunk]
        sig = sigma(ww[None, :] / onepz[:, None], **sigma_args)
        tau[:, i:i + chunk] = cols @ sig
    return tau[0] if single else tau
