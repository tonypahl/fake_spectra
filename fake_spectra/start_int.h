#ifndef START_INT_H
#define START_INT_H

#include "index_table.h"
#include "absorption.h"

/* Interpolation onto sightlines that begin at a start point and run one way.
 *
 * Sightline i starts at coordinate start[i] (comoving kpc/h, along its axis)
 * and runs towards the observer in the direction direction[i] = +1 or -1 of
 * that coordinate. Gas is in front of the start if
 *      xi = direction * (x - start)  (mod box)
 * lies in [0, front_length[i]). A particle contributes only the part of its kernel
 * that is in front; the cut is made in real space, before the gas is moved to
 * its redshift-space position.
 *
 * Output pixels are on an unwrapped velocity grid measured along direction:
 * an element at xi with peculiar velocity v (along +axis) sits at offset
 *      u = velfac * xi + direction * v  (km/s),
 * and pixel k covers u in [(k - npad), (k - npad + 1)) * dvbin, for
 * k = 0 .. nbins + 2 npad - 1. Offset 0 is the start; the index grows towards
 * the observer. Gas outside the grid is dropped.
 */
class StartInterp: public LineAbsorption
{
    public:
        StartInterp(const int nbins_i, const int npad_i, const double lambda, const double gamma, const double fosc, const double amumass, const double boxsize, const double velfac, const double atime, const double cofm[], const int axis[], const int NumLos, const int kernel, const double tautail, const double start[], const int direction[], const double front_length[]);

        /* Number of output pixels per sightline. */
        int nout() const { return nbins + 2*npad; }

        /* Column density binned in velocity space, from gas in front of the start:
         * [dens units] * kpc/h per pixel (atoms/cm^2 from the python module). */
        void compute_colden_vel(double * colden, const double Pos[], const double Vel[], const double Dens[], const double h[], const long long npart);
        /* Optical depth from gas in front of the start. A particle straddling the
         * start or the end of the front interval has its density scaled by the
         * fraction of its kernel column in front. */
        void compute_tau(double * tau, const double Pos[], const double Vel[], const double Dens[], const double temp[], const double h[], const long long npart);

    private:
        /* The part of a particle's kernel along the line: centre and half-length (kpc/h).
         * Returns false if the particle does not touch the line. dr2 and smooth are as
         * passed to LineAbsorption::add_colden_particle. */
        bool footprint(const double dr2, const double ppos, const double smooth, double * centre, double * zrange) const;
        /* kern_frac, integrated more accurately by splitting the range: for kernel fractions. */
        double fine_kern_frac(const double zlow, const double zhigh, const double smooth, const double dr2, const double zrange) const;
        /* Position of the particle centre in front coordinates, wrapped to [0, box). */
        double front_coord(const int iline, const double centre) const;
        void add_colden_vel_particle(double * colden, const int iline, const double dr2, const double dens, const double ppos, const double pvel, const double smooth);
        void add_tau_start_particle(double * tau, const int iline, const double dr2, const double dens, const double ppos, const double pvel, const double temp, const double smooth);

        const int nbins;
        const int npad;
        const double box;
        const double dvbin;
        const double * const start;
        const int * const direction;
        const double * const front_length;
        IndexTable sort_los_table;
};

#endif
