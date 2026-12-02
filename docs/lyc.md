# Lyman continuum absorption and sightline starts in fake_spectra (branch `lyc`)

This describes what the `lyc` branch adds, as built: H I Lyman-continuum (LyC) optical
depth, and a **start point** on each sightline so that gas behind a source does not
absorb its light. Read `how-fake-spectra-works.md` first for the upstream code path.

## 1. Physics

**The continuum needs only a column per velocity pixel.** The photoionisation cross
section varies on scales of $\Delta\lambda/\lambda \sim 1$ ($\sigma \propto \lambda^3$ below the edge), i.e. $\sim 10^5$ km/s, while
thermal and kernel widths are $\sim 10$–$100$ km/s. Gas at redshift-space velocity $u$ (Hubble
position plus peculiar velocity) has redshift $z_u$ and absorbs every observed wavelength
with $\lambda_\mathrm{obs}/(1+z_u)$ below the Lyman edge, with

$$\tau = N\,\sigma\!\left(\frac{\lambda_\mathrm{obs}}{1+z_u}\right).$$

So for any wavelength grid and any source redshift, the LyC optical depth follows from one array per
sightline: **$N_v(u)$, the H I column binned in redshift space**. Upstream `colden` is
binned in real space (peculiar velocities ignored), which is why it cannot be used for
this directly.

**The continuum tail is longer than a box.** Seen from the source the kernel of the
continuum is one-sided and hardly decays across a 120 Mpc/h box ($\sigma$ changes by ~12%), so
periodic wrapping, which upstream uses for lines, makes no sense for it. fake_spectra
provides $N_v$ for the gas in front of the start over one box length; stitching many boxes
(and snapshots) together is lyc_tigm's job.

**"In front of the start" is decided in real space.** Gas behind a galaxy cannot absorb
the galaxy's photons, whatever its velocity. But gas falling onto the galaxy from behind
moves towards the observer, so in redshift space it *appears* in front. Cutting $N_v(u)$
after binning would keep it. The cut is therefore made on particles, before they are moved
to redshift space: only the part of each particle's kernel that lies in front of the start
in real space is deposited, at its redshift-space position.

**Direction is per sightline.** Mirroring a sightline is the same as observing it from the
other side (peculiar velocities flip sign consistently), so either direction along the
box axis is valid, and lyc_tigm uses both: galaxy starts carry `dir` $= \pm 1$, random starts
run towards increasing coordinate.

## 2. Conventions

For sightline $i$ along box axis `axis[i]`, with box size $L$, start $s$ = `start[i]` and
direction $d$ = `direction[i]`:

- `start[i]`: a coordinate along that axis in comoving code length units, like `cofm`
  (kpc/h for the default units; any real number, it is wrapped). It is a **real-space**
  position: not a redshift-space coordinate or voxel.
- `direction[i]`: $+1$ if the observer lies towards increasing coordinate, $-1$ if towards
  decreasing coordinate.
- In-front coordinate of a point at coordinate $x$:

  $$\xi = d\,(x - s) \bmod L .$$

  Gas counts if $0 \le \xi < \ell_i$, with $\ell_i$ = `front_length[i]` (one value per
  sightline; default $L$).
- Velocity offset of a gas element at $\xi$ with peculiar velocity $v$ (along $+$axis):

  $$u = \mathrm{velfac}\,\xi + d\,v \quad [\mathrm{km/s}].$$

  $u > 0$ is towards the observer, i.e. lower redshift than the start.
- Output grid: $n_\mathrm{bins} + 2\,n_\mathrm{pad}$ pixels; pixel $k$ covers

  $$u \in \big[(k - n_\mathrm{pad})\,\Delta v,\; (k - n_\mathrm{pad} + 1)\,\Delta v\big),$$

  with the upstream $\Delta v$ = `dvbin` (so lines and continuum share pixels) and
  $n_\mathrm{pad} = \lceil p/\Delta v \rceil$, $p$ = `lyc_pad`. **Offset 0, the start, is the lower edge of pixel
  $n_\mathrm{pad}$; the index grows towards the observer**, as lyc_tigm's stitched arrays do.
  `Spectra.start_velocity_offsets()` returns the pixel centres (or `edges=True`).

```mermaid
flowchart LR
    A["source-side pad<br/>npad pixels<br/>u = −npad·dv … 0"]
    B["gas in front of the start (one box)<br/>nbins pixels<br/>u = 0 (start) … v_box"]
    C["far pad<br/>npad pixels<br/>u = v_box … v_box + npad·dv"]
    O(("observer"))
    A --> B --> C --> O
```

- The grid is **not periodic**: gas that peculiar velocities move past either end of the
  in-front interval lands in the pads; gas beyond the pads is dropped (a warning is raised
  if any particle's line-of-sight $|v|$ exceeds the pad).
- The **source-side pad matters**: it holds gas in front of the source (in real space)
  that moves towards the source. That gas sees the source's photons blueshifted and absorbs
  them; dropping it would lose real opacity. In the mini PIG snapshot (the most massive FOF
  groups at $z = 3$) 0.7% of the H I-weighted gas has $|v| > 1000$ km/s and 0.01% $> 2000$ km/s,
  hence the default `lyc_pad = 2000` km/s.
- **Periodicity of the front interval.** With the default $\ell = L$ the interval
  holds every point of the box exactly once. Gas just behind the start is not removed: it
  appears at the far end, $\xi \approx L$, i.e. one box in front, as the periodic image it is. This is
  what lyc_tigm's `first_tile` does today for `transverse` starts. A particle straddling the
  start is split between the two ends by its kernel fraction. **For a start on a line that
  passes through the source's ISM this is wrong**: the ISM and CGM behind the start would come
  back as a replica absorber one box away. Set that sightline's `front_length` to stop before
  the line re-enters the sphere (lyc_tigm's `n_first·dx` for `nearest` starts).
- **Offset origin.** $u$ is measured from the Hubble velocity of the start point. A galaxy
  source with its own peculiar velocity $v_g$ (along $+$axis) is at $u_\mathrm{src} = d\,v_g$ on this
  grid; its observed redshift is $(1+z_\mathrm{start})\,e^{-u_\mathrm{src}/c}$. The gas redshifts do not depend
  on it; only the conversion from source rest-frame to observed wavelength does.

### Matching lyc_tigm's grids

- Galaxy starts (`galaxies.start_voxels`): pass `direction = dir`. For the real-space cut,
  `start` should be the real-space coordinate where the sightline should begin: the galaxy's
  own LOS coordinate (transverse starts), or the ISM boundary $\mathrm{los} \pm s_\mathrm{min}$ (lines that
  pierce the sphere). If $s = k\,\Delta x$ (a pixel edge) and $v = 0$, pixel $n_\mathrm{pad} + m$ of $N_v$ is
  `colden` pixel $k + m$ ($d = +1$) or $k - 1 - m$ ($d = -1$), mod $n_\mathrm{bins}$
  (test `test_zero_velocity_matches_colden`).
- Random starts (`_starting_tile_for_run`, `repeatable_random_tiling*`): `np.roll(data, r)`
  begins at pixel $(n - r) \bmod n$ and runs up, i.e. $s = \big((n - r) \bmod n\big)\,\Delta x$,
  $d = +1$.
- Redshift of a pixel: lyc_tigm's `init_z_lambda_array` steps comoving distance from the
  source. fake_spectra's offsets use one $\mathrm{velfac} = a\,H(z_\mathrm{snap})$ across the box, so they must be
  turned back into comoving distance $\chi = u/\mathrm{velfac}$:
  `lyc.offset_redshifts(u, z_start, spec.lyc_cosmology())` solves

  $$\chi(z_u) = \chi(z_\mathrm{start}) - \frac{u}{\mathrm{velfac}}, \qquad \chi(z) = \int_0^z \frac{c\,\mathrm{d}z'}{H(z')},$$

  and reproduces `init_z_lambda_array` to $10^{-7}$ (test
  `test_offset_redshifts_match_lyc_tigm_grid`). The cosmology argument is required;
  `"hubble"` opts into $1+z_u = (1+z_\mathrm{start})\,e^{-u/c}$, which treats $H$ as constant and is off by
  $\Delta z \approx 0.0016$ (~120 km/s) at the far end of a 120 Mpc/h box at $z = 3$ (a linear expansion
  would be off by 0.0055).
- **Half a pixel.** `start_velocity_offsets()` gives pixel *centres*, $(j + \tfrac12)\,\Delta v$ from
  the start, while `init_z_lambda_array` puts stitched pixel $i$ at $i\,\Delta x$. Take pixel redshifts
  from `offset_redshifts(start_velocity_offsets(), …)`, not from `init_z_lambda_array`, or
  every absorber is shifted by half a pixel.

## 3. Approximations

1. **Lines from a start: straddling particles are scaled, not cut.** For `get_tau_start` a
   particle that straddles the start (or the end of the front interval) keeps its whole
   kernel profile, centred on the particle, with its density scaled by the fraction of its
   kernel column in front (computed with a 16× finer quadrature than upstream's 8-point
   trapezoid). So some of its absorption lands just behind offset 0 (in the source-side
   pad). Doing better would need the line profile of a truncated kernel; for particles
   much smaller than a pixel it makes no difference.
2. **No thermal broadening for the continuum.** $N_v$ deposits each particle's in-front
   kernel column over the Hubble-flow extent of its kernel, shifted by its peculiar
   velocity: no thermal or Voigt broadening. The continuum is insensitive to it (a 10 km/s
   shift changes $\sigma$ by $10^{-4}$).
3. **Kernel quadrature.** `kern_frac` integrates SPH kernels with an 8-interval trapezoid
   rule per pixel piece. $N_v$ cuts particles at different places from `colden` (velocity-shifted
   pixel edges, the start), so $\sum N_v$ and $\sum$ colden agree to $\sim 10^{-3}$ for SPH kernels
   (exactly for the tophat and Voronoi kernels, and pixel by pixel when the partitions
   coincide). Both carry this size of error relative to the exact integral.
4. **Redshift of an offset.** The peculiar part of $u$ is converted to redshift as if it were
   Hubble flow; the error is of order $v_\mathrm{pec}\,(\mathrm{d}H/\mathrm{d}z)/H$, negligible. `offset_redshifts` computes
   $H(z) = 100\,h\,\sqrt{\Omega_m (1+z)^3 + \Omega_\Lambda}$ for flat ΛCDM; a `Spectra` built with
   `use_external_Hz` has a velfac that need not match it at $z_\mathrm{start}$.
5. **Cross section.** Default

   $$\sigma(\lambda) = 6.3\times10^{-18}\,\mathrm{cm}^2 \left(\frac{\lambda}{912\,\text{Å}}\right)^3 \quad (\lambda \le 912\,\text{Å}),$$

   exactly as `lyc_tigm.absorb.absorber_taus` uses (cutoff inclusive at 912.0 Å; the true edge is
   911.753 Å, a 0.03% difference, settable as `lambda_edge`). Optional Verner et al. (1996)
   fit (`cross_section="verner"`), zero above 911.753 Å; it is $6.35\times10^{-18}$ $\mathrm{cm^2}$ at the edge and
   falls more slowly than $\lambda^3$ towards short wavelengths (1.17× the power law at 500 Å).
6. **Gas off the grid** ($|v|$ beyond the pad at the ends of the front interval) is dropped.

## 4. What was added

```mermaid
flowchart TD
    S["Spectra(…, start, direction, front_length, lyc_pad)"] --> G1["get_colden_vel(elem, ion)"]
    S --> G2["get_tau_start(elem, ion, line)"]
    S --> G3["get_lyc_tau(wave_obs)"]
    G1 --> CS["compute_spectra(…, from_start=True)"]
    G2 --> CS
    CS --> W["_do_start_interpolation_work"]
    W --> P["_Particle_Interpolate_Start<br/>(py_module.cpp)"]
    P --> SI["StartInterp : LineAbsorption<br/>(start_int.cpp)"]
    G3 --> G1
    G3 --> L["lyc.lyc_tau<br/>lyc.offset_redshifts<br/>sigma_powerlaw / sigma_verner"]
```

### C++

**`fake_spectra/start_int.h`, `start_int.cpp`: `class StartInterp : public LineAbsorption`.**
Holds the per-sightline `start`, `direction`, `front_length`, the output size
($n_\mathrm{bins} + 2\,n_\mathrm{pad}$) and an `IndexTable` for the near-particle search. It reuses
LineAbsorption's constants (`sigma_a`, `bfac`, `voigt_fac`, `kern_frac`, …), which is
why the only change to upstream C++ is `private:` → `protected:` in `absorption.h`. The
upstream hot path (`add_tau_particle`) is untouched.

- `footprint()`: a particle's segment of the line (centre, half-length), for SPH/tophat
  ($\sqrt{h^2 - b^2}$) and for Voronoi cells (`assign_cells` limits).
- `front_coord()`: $\xi$ of the particle centre, wrapped to $[0, L)$.
- `add_colden_vel_particle()`: for each periodic image of the particle ($\xi - L$, $\xi$, $\xi + L$),
  clips its kernel to $[0, \ell)$, and integrates the kernel over each output pixel's
  $\xi$-range (the pixel's $u$-range shifted by the particle's velocity), with `kern_frac`.
- `add_tau_start_particle()`: for each image with a non-zero kernel fraction in front,
  adds the upstream kernel ⊗ Voigt profile (`SingleAbsorber::tau_kern_outer`) at
  $u = \mathrm{velfac}\,\xi + d\,v$, scaled by the fraction, walking outward from the particle until
  the increment is below `tautail` or the grid ends.
- `compute_colden_vel()`, `compute_tau()`: OpenMP loops over sightlines, as `ParticleInterp`.

**`py_module.cpp`: `_Particle_Interpolate_Start(compute_tau, nbins, npad, kernel, box,
velfac, atime, lambda, gamma, fosc, amumass, tautail, front_length, pos, vel, dens, temp,
h, axis, cofm, start, direction)`**, returning a (NumLos, nbins + 2 npad) float64 array.
`front_length` is an array, one per sightline. It validates types, shapes,
$d \in \{\pm 1\}$ and $0 < \ell \le L$.

### Python

**`Spectra(..., start=None, direction=None, front_length=None, lyc_pad=None)`**
(`spectra.py`). With `start=None` (the default) nothing new is computed or saved, and every
existing result is bitwise identical to master. `direction` is required with `start`;
`lyc_pad` defaults to 2000 km/s.

- `get_colden_vel(elem, ion)`: $N_v$, atoms $\mathrm{cm^{-2}}$ per pixel, shape (NumLos, nbins + 2 npad).
- `get_tau_start(elem, ion, line)`: line $\tau$ from gas in front of the start, same grid.
- `start_velocity_offsets(edges=False)`: the grid.
- `lyc_cosmology()`: the `cosmology` argument for `lyc.py` (velfac in km/s per comoving
  kpc/h whatever the code length unit, $\Omega_m$, $\Omega_\Lambda$).
- `get_lyc_tau(wave_obs, z_start=None, cross_section="powerlaw")`: `lyc.lyc_tau` on
  `get_colden_vel("H", 1)` with that cosmology; `z_start` defaults to the snapshot redshift.
- Reloading a savefile with start points refuses `start`, `direction`, `front_length` or
  `lyc_pad` arguments that differ from the stored ones.
- `compute_spectra(..., from_start=False)` and `_interpolate_single_file(..., from_start=False)`
  gained a keyword; `_do_start_interpolation_work` calls the C function. Segments, the
  Voronoi read-everything-first path, and the MPI `Allreduce` are shared with upstream.

**`fake_spectra/lyc.py`.**

- `lyc_tau(colden_vel, offsets, z_start, wave_obs, cosmology, cross_section="powerlaw")`:

  $$\tau_\mathrm{LyC}(\lambda_\mathrm{obs}) = \sum_\mathrm{pixels} N_v\,\sigma\!\left(\frac{\lambda_\mathrm{obs}}{1+z_u}\right),$$

  for one sightline or many (a matrix product, chunked over wavelength).
- `offset_redshifts(offsets, z_start, cosmology)`: $z_u$ from the comoving-distance mapping
  (or `"hubble"`: $e^{-u/c}$).
- `sigma_powerlaw`, `sigma_verner`: the cross sections.

### HDF5 savefile additions (only when `start` is set)

```
spectra/start                (NumLos,) float64, comoving code length units (kpc/h)
spectra/direction            (NumLos,) int32, +1/-1
spectra/front_length         (NumLos,) float64, code length units
colden_vel/<elem>/<ion>      (NumLos, nbins + 2 npad), atoms cm^-2 per pixel
tau_start/<elem>/<ion>/<line>
  attrs on colden_vel and tau_start: npad, dvbin [km/s]
```

`load_savefile` reads them back (lazily, and restricted to `sightlines=`).

### Tests (`fake_spectra/tests/test_lyc.py`, 46 tests, ~8 s)

Synthetic particles straight into the C function, plus a tiny synthetic bigfile snapshot
written by the test, plus the mini PIG snapshot if present.

| test | checks |
|---|---|
| `test_column_conservation` | $\sum_u N_v = \sum$ colden per sightline, random starts and directions (tophat $10^{-6}$, SPH $2\times10^{-3}$) |
| `test_zero_velocity_matches_colden`, `test_voronoi_kernel` | $v = 0$: $N_v$ is `colden` read from the start, pixel by pixel, both directions |
| `test_velocity_shift` | a peculiar velocity moves $N_v$ by $v$ along $+$axis, $-v$ for $d = -1$ |
| `test_front_plus_behind` | $\mathrm{front}(s, d, \ell) + \mathrm{front}(s, -d, L - \ell) = \mathrm{total}$ |
| `test_straddling_particle_kernel_fraction` | a straddler deposits its in-front kernel fraction (independent numpy integral) near the start, the rest at the far end; one at the start splits in half |
| `test_infalling_gas_behind_start` | gas behind the start moving towards the observer at 500 km/s (in front in redshift space) gives nothing near the start, for $N_v$ and $\tau$ |
| `test_mirror_symmetry` | mirroring positions, velocities, start and direction gives identical output |
| `test_tau_start_matches_upstream_inside` | for gas well inside, $\tau_\mathrm{start}$ is upstream $\tau$ read from the start |
| `test_tau_start_straddling_scaled` | a straddler's $\tau$ is scaled by its kernel fraction |
| `test_lyc_tau_single_pixel`, `test_lyc_tau_particle_vs_numpy` | $\tau_\mathrm{LyC} = N\sigma_0\big(\lambda/(1+z_u)/912\big)^3$ blueward of the edge, 0 redward; against an independent cumulative-sum implementation |
| `test_offset_redshifts_cosmology` | the comoving-distance mapping against `scipy.integrate.quad` |
| `test_cross_sections` | power law and Verner values and edges |
| `test_spectra_start_roundtrip`, `test_spectra_without_start` | Spectra API, save/reload, `sightlines=` subset, reload argument checks, `lyc_cosmology` units, `get_lyc_tau`; nothing new saved with `start=None` |
| `test_pixel_placement_independent` | per-pixel $N_v$ against an independent sampling of each tophat kernel (cut, wrap, velocity shift), straddling both ends, both directions, full and short fronts |
| `test_per_sightline_front_length`, `test_tau_far_end`, `test_tau_start_voronoi` | per-sightline lengths; a straddler's far-end line sits one box away; Voronoi $\tau$ |
| `test_verner_hydrogenic`, `test_offset_redshifts_match_lyc_tigm_grid` | Verner fit against the exact hydrogenic cross section (1%); redshifts against lyc_tigm's `init_z_lambda_array` |
| `test_upstream_bitwise_unchanged` | upstream C interpolation bitwise equal to master's saved output |
| `test_mini_snapshot_conservation`, `test_lyc_tigm_crosscheck` | mini PIG snapshot end to end; LyC $\tau$ against `lyc_tigm.absorb.absorber_taus` fed the same pixels as absorbers (agree to $10^{-10}$) |

The exact hydrogenic cross section used by `test_verner_hydrogenic`, with
$\nu_0$ the edge frequency and $\epsilon = \sqrt{\nu/\nu_0 - 1}$:

$$\sigma(\nu) = 6.304\times10^{-18}\,\mathrm{cm}^2 \left(\frac{\nu_0}{\nu}\right)^4 \frac{\exp\!\big(4 - 4\arctan(\epsilon)/\epsilon\big)}{1 - \exp(-2\pi/\epsilon)} .$$

## 5. How lyc_tigm should consume it

```mermaid
flowchart LR
    SV["start_voxels / random start<br/>(start, direction, front_length)"] --> SP["fake_spectra Spectra<br/>per tile"]
    SP --> NV["colden_vel/H/1<br/>tau_start/H/1/line"]
    NV --> Z["lyc.offset_redshifts<br/>(z_tile, lyc_cosmology)"]
    Z --> AB["absorber list per tile<br/>(zs, nhis = N_v)"]
    AB --> T["absorb.absorber_taus<br/>or lyc.lyc_tau, summed over tiles"]
```

1. **Compute per start.** For galaxy sightlines, run `Spectra` (e.g. a `GriddedSpectra` or
   plain `Spectra` with the start-voxel lines' `cofm`/`axis`) with `start` and `direction`
   from `start_voxels` (§2) and a per-sightline `front_length` (§2), and save `colden_vel/H/1`,
   and `tau_start/H/1/<line>` for the Lyman lines needed. For random sightlines, **choose the
   random start before running fake_spectra** ($d = +1$), rather than rolling a periodic array
   afterwards: $N_v$ is on an unwrapped grid and cannot be rolled. A pool of (line, random start)
   $N_v$ arrays can replace the runtime rolls in `repeatable_random_tiling*`. Random and galaxy
   sightlines then go through identical machinery.
2. **Stitching.** Treat each pixel of $N_v$ as an absorber: `zs = lyc.offset_redshifts(offsets,
   z_tile, spec.lyc_cosmology())`, `nhis = N_v`, where $z_\mathrm{tile}$ is the redshift of that tile's
   start on the stitched comoving-distance grid (tile $n$ starts $nL$ from the source). The
   pads of neighbouring tiles overlap in redshift; as absorber lists they simply add. Feed
   them to `absorb.absorber_taus` (LyC and, if wanted, lines), or use `lyc.lyc_tau` per tile
   and sum. The scale factor $s(z)$ multiplies $N_v$ exactly as it multiplies `colden` today.
3. **The source-side pad** ($u < 0$, $z > z_\mathrm{source}$) must be kept: it is in-front gas falling
   towards the source and absorbs its LyC.
4. **The source's own peculiar velocity** shifts the source, not the gas: put the source at
   $u_\mathrm{src} = d\,v_g$, i.e. observed wavelengths
   $\lambda_\mathrm{obs} = \lambda_\mathrm{rest}\,(1+z_\mathrm{start})\,e^{-u_\mathrm{src}/c}$.
5. **Follow-up for lyc_tigm (not implemented there):** the `transverse` start method exists
   only because the existing $\tau$ volumes cannot exclude gas behind a galaxy in real space
   (`galaxies.py` module docstring). With the real-space cut, sightlines can start right at
   the ISM boundary, even on lines that pass through the ISM: set `start` to the boundary
   crossing ($\mathrm{los} + d\,s_\mathrm{min}$) on the nearest line, and the ISM gas behind it is excluded
   before redshift-space binning. That makes `nearest`-style starts valid for $\tau$ volumes too.

## 6. Test data: the mini snapshot

`scratch_lyc/make_mini_snapshot.py` cuts `scratch_lyc/mini/PART_017` out of
`PIG_017.tar` without extracting it (seek + read through `PIG_017_tar_index.json`): the
`Header/` and the gas columns fake_spectra reads (Position, SmoothingLength, Velocity,
Density, InternalEnergy, ElectronAbundance, NeutralHydrogenFraction, Metallicity) for the
first $n$ files (default 1: 4.4 M particles, 264 MB). Each column's `header` is rewritten
for the new NFILE and file list; `TotNumPart` is added to the header attributes. The box
size is unchanged, so the periodic geometry is real.

Caveats:

- **The PIG contains only gas in FOF groups** ($\sim 4.5\times10^9$ of $\sim 2.9\times10^{10}$ gas particles), and
  file 000000 holds the most massive groups. It is dense (columns up to $10^{24}$ $\mathrm{cm^{-2}}$) and good
  for exercising the machinery, but it is **not an IGM**: do not compare it with the
  PRIYA_maps spectra except for totals and consistency.
- The PIG header has no `DensityKernel` (so fake_spectra assumes the cubic kernel) and no
  unit attributes (defaults: kpc/h, $10^{10}\,M_\odot/h$, km/s). Production runs on the full
  `PART_017` will read the real values.

## 7. Not done / open

- **Full PART snapshot runs.** Not on this machine; everything here ran on the PIG cut.
- **MPI.** The start path goes through the same `compute_spectra` segment loop and
  `Allreduce` as upstream, but no MPI run was made.
- **Lines from a start for straddling particles** are an approximation (§3.1).
- **lyc_tigm integration** (§5) is described, not implemented.
- **Pad size.** 2000 km/s by default; the warning fires on any particle whose line-of-sight
  velocity exceeds it, not only on particles near the sightlines.
- **Upstream Voronoi quirk, inherited.** `SingleAbsorber` (singleabs.h:92) gives no $\tau$ to a
  Voronoi cell whose segment starts exactly at coordinate 0 (`vdr2 > 0` test); `tau_start` uses
  the same absorber. Not changed (upstream behaviour).
- `get_colden_vel` reads the temperature it does not need (the reading code loads it whenever
  velocities are read): extra I/O only.
