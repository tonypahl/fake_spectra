# How fake_spectra works: one `get_tau("H", 1, 1215)` call, end to end

This is a guided tour for someone who knows the physics of the Lyα forest but not
this code. It follows one call, `spec.get_tau("H", 1, 1215)`, from Python into C++
and back, and says what the units are at each step.

Line references are `file:line` in the `master` branch at commit `ff5844d`
(`fake_spectra/` prefix omitted). The `lyc` branch adds code (see `lyc.md`) but
leaves these paths unchanged.

## 0. The map

```
Spectra.__init__  (spectra.py:85)
  ├─ AbstractSnapshotFactory  (abstractsnapshot.py:16) ── HDF5Snapshot | BigFileSnapshot
  ├─ kernel_int, units, box, atime, Hz, velfac, nbins, dvbin  (spectra.py:149-246)
  └─ gasprop = GasProperties(...)  (spectra.py:264-274, gas_properties.py:29)

spec.get_tau("H", 1, 1215)  (spectra.py:918)
  ├─ cached? -> self.tau[key], lazily read from the savefile  (spectra.py:384)
  └─ compute_spectra(elem, ion, 1215, get_tau=True)  (spectra.py:838)
       for each segment nn (a file, or a 256^3-particle chunk of a bigfile):
         _interpolate_single_file(nn, ...)  (spectra.py:530)
           ├─ _read_particle_data(nn, ...)  (spectra.py:579)
           │    pos, hh, vel, den, temp, mass fraction, neutral fraction
           │    -> elem_den = n_HI * rscale  [atoms cm^-3 * cm/(kpc/h)]
           ├─ line = LineData[("H",1)][1215]   (line_data.py)
           └─ _do_interpolation_work  (spectra.py:701)
                └─ _Particle_Interpolate(...)          ── Python/C boundary
                     Py_Particle_Interpolation  (py_module.cpp:48)
                       ParticleInterp pint(...)  (part_int.h:27)
                         ├─ LineAbsorption ctor: sigma_a, bfac, voigt_fac, velfac, vbox  (absorption.cpp:155)
                         └─ IndexTable: per-axis LineMesh of sightlines  (index_table.cpp:42)
                       pint.compute_tau(tau, ...)  (part_int.cpp:20)
                         ├─ get_near_particles  (index_table.cpp:64)   [OpenMP over particles]
                         └─ for each line (OpenMP), for each near particle:
                              add_tau_particle  (absorption.cpp:215)
                                SingleAbsorber(btherm, b^2, h, a)  (singleabs.h:86)
                                for bins outward from the particle, wrapping periodically:
                                  tau[j] += amp * dens * tau_kern_outer(...) / velfac
                                  stop when the increment < tautail or half a box is reached
                     <- numpy (NumLos, nbins) float64
         result += this segment's tau
       MPI: Allreduce(SUM) over ranks  (spectra.py:862-868)
  └─ self.tau[("H",1,1215)] = result;  save_file() writes it to tau/H/1/1215
```

## 1. `Spectra.__init__`: geometry and units (`spectra.py:85-279`)

Inputs:

- `cofm` (NumLos, 3): a point on each sightline, comoving kpc/h (code length units).
  Only the two coordinates transverse to the sightline matter; the coordinate along
  it is ignored, because every sightline spans the whole box.
- `axis` (NumLos,): 1, 2 or 3 = x, y, z, the box axis the sightline runs along.
  The spectrum's pixel index increases with the box coordinate along that axis.
- `res` (km/s) or `nbins`: the pixel width or the number of pixels per box.

What it sets up:

| attribute | meaning | units | where |
|---|---|---|---|
| `snapshot_set` | reader for the snapshot | | `:147` |
| `kernel_int` | 0 tophat, 1 cubic SPH, 2 Voronoi, 3 quintic SPH | | `:149-163` |
| `box` | box size | comoving kpc/h | `:193` |
| `atime`, `red` | scale factor, redshift | | `:194-195` |
| `units` | `UnitSystem`, read from the snapshot if present | cgs | `:202-206`, `unitsystem.py` |
| `rscale` | comoving code length -> physical cm: `UnitLength_in_cm * a / h` | cm per (kpc/h) | `:221` |
| `Hz` | H(z), flat ΛCDM unless `use_external_Hz` | km/s/Mpc | `:223-225` |
| `velfac` | `rscale * Hz / Mpc_in_cm`: Hubble velocity per comoving kpc/h | km/s per (kpc/h) | `:227` |
| `vmax` | `box * velfac`: the box in velocity | km/s | `:228` |
| `nbins`, `dvbin` | pixels per box, `vmax/nbins` | , km/s | `:231-246` |
| `tautail` | per-particle τ below which the profile loop stops (1e-7) | | `:145` |
| `gasprop` | `GasProperties` instance: neutral fraction and temperature | | `:264-274` |

With `reload_file=False` the header values come from the savefile instead
(`load_savefile`, `:458`), and nothing is read from the snapshot.

Note `dvbin` is exact (`vmax/nbins`), so `res` is only a request: `nbins = int(vmax/res)`.
For PRIYA (120 Mpc/h at z = 3) `vmax` ≈ 13 200 km/s and 1324 bins give 10 km/s.

## 2. Snapshot readers (`abstractsnapshot.py`)

`AbstractSnapshotFactory` (`:16`) tries `HDF5Snapshot` first, then `BigFileSnapshot`
(which needs the `bigfile` package). Both expose the same interface:

- `get_data(part_type, blockname, segment)`: a block (array) for one segment. The two
  formats name blocks differently; `hdf_to_bigfile_map` (`:33`) translates
  (`Coordinates`↔`Position`, `Velocities`↔`Velocity`, `Masses`↔`Mass`,
  `NeutralHydrogenAbundance`↔`NeutralHydrogenFraction`, `GFM_Metallicity`↔`Metallicity`).
- `get_n_segments()`: how many pieces to process the particles in.
  - HDF5 (`:239`): one segment per file (`snap_NNN.*.hdf5` in `snapdir_NNN/`).
    With MPI each rank gets a share of the files (`:195-207`).
  - bigfile (`:340`): the gas is split evenly over MPI ranks (`parts_rank`), then each
    rank's share into chunks of 256³ ≈ 1.7e7 particles. A segment is a contiguous
    `[start, end)` slice of every block (`_segment_to_partlist`, `:365`). The particle
    count comes from the header attribute `TotNumPart[part_type]`.
- `get_smooth_length` (`:93`, `:256`): **half** of Gadget's `SmoothingLength`.
  Gadget's kernel has support `SmoothingLength`; fake_spectra's kernels have support
  q = r/h < 1 with h = `SmoothingLength/2` (the Price 2011 convention). For old Arepo
  (`Volume` present) h = Volume^(1/3).
- `get_peculiar_velocity` (`:114`, `:402`): peculiar velocity in km/s (physical).
  Gadget HDF5 stores `u = v/√a`, so it multiplies by √a. MP-Gadget stores peculiar
  velocity directly if `UsePeculiarVelocity` is set, else divides by a.
- `get_kernel` (`:58`, `:287`, `:380`): HDF5 Gadget → cubic, Arepo → tophat,
  MP-Gadget → its `DensityKernel` header attribute (cubic, or quintic = 3).
- `get_temp` (`:121`): T from `InternalEnergy` and `ElectronAbundance`, with
  μ = 4/(X(3+4 n_e)+1), X = 0.76.

A bigfile snapshot is a directory `PART_NNN/` with one subdirectory per column
(`0/Position/`, `0/Density/`, …, and `Header/`). Each column holds a `header` text
file (dtype, members per particle, number of files, and per-file counts and
checksums), an `attr-v2` file of attributes, and binary files `000000`, `000001`, ….
The `bigfile` package concatenates the files transparently.

## 3. Gas properties (`gas_properties.py`)

`GasProperties` turns code outputs into physical quantities:

- `get_code_rhoH` (`:105`): `Density` (code units, h² 10¹⁰ M☉/kpc³ comoving) to a
  **physical number density in amu cm⁻³**: × `UnitDensity_in_cgs · h² / m_p · (1+z)³`.
  The name says rhoH, but this is the total gas density; the hydrogen mass fraction is
  applied later.
- `get_reproc_HI` (`:116`): the neutral hydrogen fraction n_HI/n_H. It is the code's
  own `NeutralHydrogenFraction`, except (with `sf_neutral=True`, the default) for gas
  above the star formation threshold (`_get_rho_thresh`, `:148`), where it is replaced
  by the Rahmati et al. (2013) self-shielded equilibrium fraction at T = 10⁴ K
  (`_neutral_fraction`, `:92`, with the photoionization rate suppressed by
  `_photo_rate`, `:64`). The code's value on the effective equation of state is not
  the cold-cloud neutral fraction, which is why it is replaced.
- `get_temp` (`:101`): delegates to the snapshot reader.

So self-shielding enters in two places: in the simulation's own neutral fraction
(MP-Gadget/PRIYA computes it with a Rahmati-like self-shielding correction), and in
fake_spectra's override for star-forming gas.

## 4. `_read_particle_data` (`spectra.py:579-650`)

For one segment `fn`:

1. `pos` (N,3) comoving kpc/h; `hh` (N,) comoving kpc/h (`get_smooth_length`).
2. `vel` (N,3) km/s, only if `get_tau` (otherwise a dummy `np.zeros(1)`).
3. `den` = `get_code_rhoH`: physical amu cm⁻³.
4. `temp` K, if needed (`_need_temp`, `:524`: for τ, or for any ion but H I, which uses
   a cloudy table). Non-positive temperatures are set to 1 K.
5. `elem_den = den * rscale * mass_fraction` (`:615`). `get_mass_frac` (`:719`) reads
   `GFM_Metals[:, species]` if present, else the primordial 0.76 (H) / 0.24 (He).
   The factor `rscale` (cm per comoving kpc/h) is there so that multiplying by a
   length in comoving kpc/h later gives a physical column in cm⁻².
6. For H I: `elem_den *= get_reproc_HI` (`:623`). For other ions: a cloudy table
   (`_get_elem_den`, `:674`), after discarding particles with zero density.
7. `elem_den /= amumass` (`:643`): amu → atoms of the species.

Result: `elem_den` = n_HI (physical atoms cm⁻³) × rscale. Note that no particles are
discarded here for H I: the search for particles near each sightline is done in C.

`_interpolate_single_file` (`:530`) then looks up the line
(`LineData[("H",1)][1215]`: λ = 1215.67 Å, f = 0.4164, Γ = 6.265e8 s⁻¹, from
`atom.dat`), and `_do_interpolation_work` (`:701`) casts everything to float64 and calls
the C extension:

```python
_Particle_Interpolate(get_tau, nbins, kernel_int, box, velfac, atime,
                      lambda_X*1e-8 [cm], gamma_X [1/s], fosc_X, amumass, tautail,
                      pos, vel, elem_den, temp, hh, axis, cofm)
```

`turn_off_selfshield=True` sets Γ = 0 here (no damping wings; the name is historical).

## 5. Into C++: `Py_Particle_Interpolation` (`py_module.cpp:48`)

Parses the arguments, checks dtypes (float64 particle data and `cofm`, int32 `axis`)
and shapes, takes contiguous views (`ContiguousArray`, `:21`), checks every axis is
1-3, and builds a `ParticleInterp` (`:158`). It allocates a (NumLos, nbins) float64
array, zeroes it, and calls either `compute_tau` (`:181`) or `compute_colden`
(`:198`), depending on `compute_tau`.

`ParticleInterp` (`part_int.h:24`) is a `LineAbsorption` (the per-particle physics)
plus an `IndexTable` (which particles are near which sightline).

## 6. Finding the particles near each sightline (`index_table.*`)

`IndexTable` (`index_table.h:174`, `index_table.cpp:42`) buckets the sightlines by
axis. For each axis a `LineMesh` (`index_table.h:47`) puts the sightlines on a
uniform √n × √n grid in the two transverse coordinates.

`get_near_particles` (`index_table.cpp:64`): in parallel over particles, each
particle queries the cells within its smoothing length (`LineMesh::query`,
`index_table.h:93`) and records every line with transverse distance² `dr2 ≤ h²`
(periodic: `calc_dr2`, `:148`, takes the minimum image). The output, `NearParticles`
(`index_table.h:15`), is a compressed list: for line i, the particle indices and
their `dr2` in `[offsets[i], offsets[i+1])`, sorted by particle index. That
ordering makes the per-line sums, and so the results, independent of the number of
threads.

For the Voronoi kernel `assign_cells` (`index_table.cpp:130`) additionally walks the
sightline in 0.1 kpc/h steps (`RESO`) and assigns each step to the nearest particle,
giving each cell a `[lower, upper]` segment of the line.

## 7. The loop over sightlines (`part_int.cpp:20` and `:52`)

`compute_tau`: OpenMP over lines. For line i, for each near particle:
`ppos = Pos[3*ipart + axis-1]` (position along the line, kpc/h),
`pvel = Vel[...]` (km/s), and
`add_tau_particle(tau_line, nbins, dr2, dens, ppos, pvel, temp, h)`.
Each thread owns whole lines, so there are no write races.
`compute_colden` is the same with `add_colden_particle` and no velocity.

## 8. One particle's contribution (`absorption.cpp`)

### Constants (`LineAbsorption` ctor, `absorption.cpp:155`)

- `sigma_a = sqrt(3π σ_T/8) λ f = π r_e λ f` [cm²]. Times c this is the integrated
  line cross section π e² f λ/(m_e c) in cm³ s⁻¹.
- `bfac = sqrt(2 k_B/(m_species))/1e5`: b_th = bfac √T in km/s.
- `voigt_fac = Γ λ/(4π)/1e5` [km/s]: the Voigt parameter is a = voigt_fac/b.
- `velfac`, `vbox = box·velfac`, `kern_frac` (the kernel's line integral, below).

### Kernel line integrals (`absorption.cpp:56-151`, `singleabs.h:18-43`)

The kernels K(q), q = r/h, support q < 1, are normalised so that ∫K(q) d³q = 1, so
∫K(r/h) d³r = h³. `kern_frac(zlow, zhigh, h, dr2, zrange)` returns
∫_{zlow}^{zhigh} K(√(dr2+z²)/h) dz, with z measured from the particle along the line
and clipped to the support ±zrange = ±√(h²−dr2). Units: kpc/h. For SPH kernels it is a
trapezoid rule with `NGRID` = 8 intervals; for the tophat it is analytic, 3/(4π) × length.
So a particle of density n deposits a total of n·h³ atoms (in units of its
`elem_den`), summed over all sightlines through it.

### Column density (`add_colden_particle`, `absorption.cpp:170`)

Real space, no velocities. With pixel width `boxtokpc = box/nbins` (kpc/h), pixel
z covers [z·boxtokpc, (z+1)·boxtokpc). For every pixel the kernel touches,

    colden[z mod nbins] += dens * kern_frac(z·boxtokpc − ppos, (z+1)·boxtokpc − ppos)

Units: (atoms cm⁻³ · cm/(kpc/h)) × kpc/h = atoms cm⁻² per pixel. The modulo wraps
periodically.

### Optical depth (`add_tau_particle`, `absorption.cpp:215`)

1. `btherm = bfac √T` (km/s).
2. Redshift-space position `vel = velfac·ppos + pvel` (km/s): Hubble flow plus
   peculiar velocity. Pixel j covers velocity [j·dvbin, (j+1)·dvbin); no (1+z)
   factors anywhere, everything is local velocity at the snapshot.
3. `SingleAbsorber absorber(btherm, velfac²·dr2, velfac·h, voigt_fac/btherm, kernel)`
   (`singleabs.h:86`): the particle in velocity units. Its constructor samples the
   kernel at `NGRID−1` points v_i along the line within ±√(h²−dr2)·velfac and stores
   weights Δv·K(q_i) (km/s).
4. `amp = sigma_a/√π · c/b` (cm²): Voigt normalisation, since ∫H(a,u) du = √π.
5. For pixel z, `tau_kern_outer(vlow, vlow+dvbin)` (`singleabs.h:133`) averages over
   the pixel (sub-sampled at b/2 if the pixel is wider than that) the convolution
   `tau_kern_inner(v) = Σ_i w_i H(a, (v_i − v)/b)` (`singleabs.h:172`): kernel ⊗ Voigt.
   H is `profile()` (`singleabs.h:57`): a tabulated first-order expansion in a for
   a ≤ 1e-3 (`fastvoigt.h`), else the Faddeeva function.
6. `tau[j] += amp * dens * tau_kern_outer(...) / velfac`. Units: the kernel integral in
   km/s divided by velfac is kpc/h; × dens gives a column (cm⁻²); × amp gives τ.
7. Periodic wrapping and `tautail`: the loop starts at the particle's pixel and walks
   outward, first forward then backward, with `j = z mod nbins`. It stops when the
   increment drops below `tautail` = 1e-7, or after nbins/2 pixels in each
   direction, so a damping wing wider than half the box is cut off rather than
   wrapped onto itself.

For the Voronoi kernel the `dr2` and `h` arguments carry the cell's `[lower, upper]`
segment of the line instead, and the cell is a uniform-density top hat along it.

## 9. Back up to Python, and MPI

`Py_Particle_Interpolation` returns the (NumLos, nbins) float64 array.
`compute_spectra` (`spectra.py:838`) sums segments (`result += tresult`). For the
Voronoi kernel all segments are read first and interpolated at once (the mesh
reconstruction needs every cell near the line). With MPI, each rank holds the sum
over its particles; `Allreduce(SUM)` (`:867`) gives every rank the total, as
float32. `get_tau` caches it in `self.tau[(elem, ion, line)]`.

`get_col_density` (`:899`) is the same with `get_tau=False`, giving `colden`
(atoms cm⁻² per pixel, real space). `get_density` divides by the pixel's physical
length to give cm⁻³.

## 10. The savefile (`spectra.py:281-523`)

`save_file()` (rank 0) first loads every lazily-loaded array, moves an existing file to
`.backup`, and writes:

```
Header/            attrs: redshift, nbins, hubble, box [kpc/h], omegam, omegab, omegal,
                          discarded, npart, Hz [km/s/Mpc]
spectra/cofm       (NumLos, 3) float64, kpc/h
spectra/axis       (NumLos,)   int32
tau/<elem>/<ion>/<line>        e.g. tau/H/1/1215  (NumLos, nbins)
tau_obs/<elem>/<ion>
colden/<elem>/<ion>            e.g. colden/H/1, atoms cm^-2 per pixel
velocity/<elem>/<ion>          (NumLos, nbins, 3), column-weighted, km/s
temperature/<elem>/<ion>
num_important/<elem>/<ion>
density_weight_density/<elem>/<ion>
```

`_save_multihash` (`:354`) writes a dict keyed by tuples as nested groups.
`load_savefile` (`:458`) reads the header and registers placeholders
(`np.array([0])`) for each stored array; `_really_load_array` (`:384`) reads the real
array on first use. `sightlines=` restricts every per-sightline dataset to a subset
(`_load_sightlines`, `:374`).

On reload, `dvbin = box·velfac/nbins` is recomputed from the header, so `Hz` must be
stored for files made with `use_external_Hz`.

## 11. Things that are easy to get wrong

- **Real vs redshift space.** `colden` is binned by real-space position: peculiar
  velocities are ignored. `tau` is binned by redshift-space velocity. A `colden`
  pixel and a `tau` pixel with the same index are not the same gas.
- **Pixel 0 starts at box coordinate 0.** Index increases with the coordinate along
  `axis`. Bin j covers [j, j+1)·dvbin in velocity, [j, j+1)·box/nbins in position.
- **Periodicity.** Both arrays wrap modulo the box. Lines lose damping wing beyond
  half a box from each particle.
- **Smoothing length convention.** h is half of Gadget's `SmoothingLength`.
- **float64 vs float32.** The C code returns float64; MPI reduction casts to float32.
  PRIYA's saved files are float32.
- **`res` is approximate.** `dvbin = vmax/int(vmax/res)`.
