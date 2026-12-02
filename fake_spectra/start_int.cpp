#include "start_int.h"
#include "singleabs.h"
#include <algorithm>
#include <cmath>

/* Speed of light in cm/s, as in absorption.cpp */
#define  LIGHT      2.99792458e10

StartInterp::StartInterp(const int nbins_i, const int npad_i, const double lambda, const double gamma, const double fosc, const double amumass, const double boxsize, const double velfac_i, const double atime_i, const double cofm[], const int axis[], const int NumLos, const int kernel_i, const double tautail_i, const double start_i[], const int direction_i[], const double front_length_i[]):
    LineAbsorption(lambda, gamma, fosc, amumass, velfac_i, boxsize, atime_i, kernel_i, tautail_i),
    nbins(nbins_i), npad(npad_i), box(boxsize),
    dvbin(boxsize*velfac_i/nbins_i),
    start(start_i), direction(direction_i), front_length(front_length_i),
    sort_los_table(cofm, axis, NumLos, boxsize)
{
}

bool StartInterp::footprint(const double dr2, const double ppos, const double smooth, double * centre, double * zrange) const
{
    if(kernel == VORONOI_MESH)
    {
        /* dr2 and smooth hold the lower and upper ends of the cell's segment of the line.
         * Cells assigned no segment have them set beyond 2 box. */
        if(dr2 > 2 * box || smooth > 2 * box)
            return false;
        *centre = (dr2 + smooth) / 2.;
        *zrange = (smooth - dr2) / 2.;
        return *zrange > 0;
    }
    if (smooth*smooth - dr2 <= 0)
        return false;
    *centre = ppos;
    *zrange = sqrt(smooth*smooth - dr2);
    return true;
}

double StartInterp::fine_kern_frac(const double zlow, const double zhigh, const double smooth, const double dr2, const double zrange) const
{
    const int nsub = 16;
    const double dz = (zhigh - zlow) / nsub;
    double total = 0;
    for(int i = 0; i < nsub; i++)
        total += kern_frac(zlow + i * dz, zlow + (i + 1) * dz, smooth, dr2, zrange);
    return total;
}

double StartInterp::front_coord(const int iline, const double centre) const
{
    double xi = fmod(direction[iline] * (centre - start[iline]), box);
    if(xi < 0)
        xi += box;
    return xi;
}

void StartInterp::add_colden_vel_particle(double * colden, const int iline, const double dr2, const double dens, const double ppos, const double pvel, const double smooth)
{
    double centre, zrange;
    if(!footprint(dr2, ppos, smooth, &centre, &zrange))
        return;
    const double xi = front_coord(iline, centre);
    const double dv = direction[iline] * pvel;
    const int ntot = nout();
    /* The kernel may reach across either end of the front interval: try each periodic image. */
    for(int m = -1; m <= 1; m++)
    {
        const double c = xi + m * box;
        /* In-front part of the kernel, as distance from the particle centre along xi. */
        const double zlo = std::max(-zrange, -c);
        const double zhi = std::min(zrange, front_length[iline] - c);
        if(zlo >= zhi)
            continue;
        const int klo = std::max((int) floor((velfac * (c + zlo) + dv) / dvbin) + npad, 0);
        const int khi = std::min((int) floor((velfac * (c + zhi) + dv) / dvbin) + npad, ntot - 1);
        for(int k = klo; k <= khi; k++)
        {
            /* Pixel edges as distance from the particle centre along xi. */
            const double blo = ((k - npad) * dvbin - dv) / velfac - c;
            const double bhi = ((k - npad + 1) * dvbin - dv) / velfac - c;
            const double lo = std::max(blo, zlo);
            const double hi = std::min(bhi, zhi);
            if(lo >= hi)
                continue;
            colden[k] += dens * kern_frac(lo, hi, smooth, dr2, zrange);
        }
    }
}

void StartInterp::add_tau_start_particle(double * tau, const int iline, const double dr2, const double dens, const double ppos, const double pvel, const double temp, const double smooth)
{
    double centre, zrange;
    if(!footprint(dr2, ppos, smooth, &centre, &zrange))
        return;
    const double total = fine_kern_frac(-zrange, zrange, smooth, dr2, zrange);
    if(total <= 0)
        return;
    const double xi = front_coord(iline, centre);
    const double dv = direction[iline] * pvel;
    const int ntot = nout();
    const double btherm = bfac*sqrt(temp);
    double val1 = velfac*dr2;
    if(kernel != VORONOI_MESH) val1 *= velfac;
    SingleAbsorber absorber ( btherm, val1, velfac*smooth, voigt_fac/btherm, kernel);
    const double amp = sigma_a / sqrt(M_PI) * (LIGHT/1e5/btherm);
    for(int m = -1; m <= 1; m++)
    {
        const double c = xi + m * box;
        const double zlo = std::max(-zrange, -c);
        const double zhi = std::min(zrange, front_length[iline] - c);
        if(zlo >= zhi)
            continue;
        /* Fraction of the kernel column in front. */
        double frac = 1;
        if(zlo > -zrange || zhi < zrange)
            frac = fine_kern_frac(zlo, zhi, smooth, dr2, zrange) / total;
        if(frac <= 0)
            continue;
        const double vel = velfac * c + dv;
        const double famp = frac * amp * dens / velfac;
        const int kpart = (int) floor(vel / dvbin) + npad;
        /* Outward from the particle in each direction, until the increment is below tautail. */
        for(int k = std::max(kpart, 0); k < ntot; ++k)
        {
            const double vlow = (k - npad) * dvbin - vel;
            const double taulast = famp * absorber.tau_kern_outer(vlow, vlow + dvbin);
            tau[k] += taulast;
            if(taulast < tautail)
                break;
        }
        for(int k = std::min(kpart - 1, ntot - 1); k >= 0; --k)
        {
            const double vlow = (k - npad) * dvbin - vel;
            const double taulast = famp * absorber.tau_kern_outer(vlow, vlow + dvbin);
            tau[k] += taulast;
            if(taulast < tautail)
                break;
        }
    }
}

void StartInterp::compute_colden_vel(double colden[], const double Pos[], const double Vel[], const double Dens[], const double h[], const long long npart)
{
    const NearParticles nearby_array = sort_los_table.get_near_particles(Pos, h, npart);
    const long long nlines = nearby_array.nlines();
    #pragma omp parallel for
    for(long long i = 0; i < nlines; ++i)
    {
        double * arr2 = NULL;
        if(kernel == VORONOI_MESH) arr2 = sort_los_table.assign_cells(i, nearby_array, Pos);
        const int axis = sort_los_table.get_axis(i);
        double * colden_loc = &colden[i*nout()];
        const long long first = nearby_array.offsets[i];
        const long long nnear = nearby_array.size(i);
        for(long long ind = 0; ind < nnear; ++ind)
        {
            const long long ipart = nearby_array.part[first+ind];
            const double ppos = Pos[3*ipart+axis-1];
            const double pvel = Vel[3*ipart+axis-1];
            if(kernel == VORONOI_MESH)
                add_colden_vel_particle(colden_loc, i, arr2[2*ind], Dens[ipart], ppos, pvel, arr2[2*ind+1]);
            else
                add_colden_vel_particle(colden_loc, i, nearby_array.dr2[first+ind], Dens[ipart], ppos, pvel, h[ipart]);
        }
        if(kernel == VORONOI_MESH) delete [] arr2;
    }
}

void StartInterp::compute_tau(double tau[], const double Pos[], const double Vel[], const double Dens[], const double temp[], const double h[], const long long npart)
{
    const NearParticles nearby_array = sort_los_table.get_near_particles(Pos, h, npart);
    const long long nlines = nearby_array.nlines();
    #pragma omp parallel for
    for(long long i = 0; i < nlines; ++i)
    {
        double * arr2 = NULL;
        if(kernel == VORONOI_MESH) arr2 = sort_los_table.assign_cells(i, nearby_array, Pos);
        const int axis = sort_los_table.get_axis(i);
        double * tau_loc = &tau[i*nout()];
        const long long first = nearby_array.offsets[i];
        const long long nnear = nearby_array.size(i);
        for(long long ind = 0; ind < nnear; ++ind)
        {
            const long long ipart = nearby_array.part[first+ind];
            const double ppos = Pos[3*ipart+axis-1];
            const double pvel = Vel[3*ipart+axis-1];
            if(kernel == VORONOI_MESH)
                add_tau_start_particle(tau_loc, i, arr2[2*ind], Dens[ipart], ppos, pvel, temp[ipart], arr2[2*ind+1]);
            else
                add_tau_start_particle(tau_loc, i, nearby_array.dr2[first+ind], Dens[ipart], ppos, pvel, temp[ipart], h[ipart]);
        }
        if(kernel == VORONOI_MESH) delete [] arr2;
    }
}
