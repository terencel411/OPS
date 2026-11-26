#ifndef _EDDY_KERNELS_H_
#define _EDDY_KERNELS_H_

// mapping coordinates: the solver's own (x0, x1, x2), stretched y included
void KerInitGrid(ACC<double> &grid, const ACC<double> &x0, const ACC<double> &x1,
                 const ACC<double> &x2) {
  grid(0, 0, 0, 0) = x0(0, 0, 0);
  grid(1, 0, 0, 0) = x1(0, 0, 0);
  grid(2, 0, 0, 0) = x2(0, 0, 0);
}

void KerInitInlet(ACC<double> &grid, const ACC<double> &x0, const ACC<double> &x1,
                  const ACC<double> &x2) {
  grid(0, 0, 0, 0) = x0(0, 0, 0);
  grid(1, 0, 0, 0) = x1(0, 0, 0);
  grid(2, 0, 0, 0) = x2(0, 0, 0);
}

void KerZeroFluct(ACC<double> &fl) {
  fl(0, 0, 0, 0) = 0.0;
  fl(1, 0, 0, 0) = 0.0;
  fl(2, 0, 0, 0) = 0.0;
}

void KerConvectEddies(ACCP<double> &pos, ACCP<int> &eddy_exit) {
  pos(0) = pos(0) + increment;
  eddy_exit(0) = (pos(0) > eddy_x_max) ? 1 : 0;
}

// mark eddies and calc max id
void KerCountExits(const ACCP<int> &eddy_exit, const ACCP<int> &eddy_id,
                   int *np, int *max_id) {
  if (eddy_id(0) >= 0) *np += eddy_exit(0);
  if (eddy_id(0) > *max_id) *max_id = eddy_id(0);
}

// inflow kernel
void KerEddyFluct(ACC<double> &fl, const ACC<double> &g, const ACCP<double> &pos,
                  const ACCP<double> &e_r, const ACCP<double> &e_eps, const int *idx) {

  const double y = g(1,0,0,0), z = g(2,0,0,0);
  const double x1d = 0.08548942989301017*y;
  if (!(x1d < 1.0 && x1d > 0.0)) return;

  const double rr = e_r(0) * e_r(0);
  const double xtildesq = pos(0) * pos(0) / rr;
  const double ytildesq = (pos(1) - y) * (pos(1) - y) / rr;
  const double ztildesq = (pos(2) - z) * (pos(2) - z) / rr;
  if (xtildesq + ytildesq + ztildesq >= 1.0) return;

  double shape = 1.0/1.85;
  shape *= exp(-0.5*xtildesq);
  shape *= exp(-0.5*ytildesq);
  shape *= exp(-0.5*ztildesq);

  fl(0,0,0,0) += a11[idx[1]] * e_eps(0) * shape;
  fl(1,0,0,0) += (a21[idx[1]] * e_eps(0) + a22[idx[1]] * e_eps(1)) * shape;
  fl(2,0,0,0) += (a33[idx[1]] * e_eps(2)) * shape;
}

// DEBUG - will be removed
void KerEddyFluctAll(ACC<double> &fl, const ACC<double> &x1_B0, const ACC<double> &x2_B0,
                     const double *all, const int *idx) {

  fl(0,0,0,0) = 0.0;
  fl(1,0,0,0) = 0.0;
  fl(2,0,0,0) = 0.0;

  const double x1d = 0.08548942989301017*x1_B0(0,0,0);
  const int n_eddy = (x1d < 1.0 && x1d > 0.0) ? eddies : 0;

  for (int i = 0; i < n_eddy; i++) {
    const double *e = all + 7*i;
    const double rr = e[3] * e[3];
    const double xtildesq = e[0] * e[0] / rr;
    const double ytildesq = (e[1] - x1_B0(0,0,0)) * (e[1] - x1_B0(0,0,0)) / rr;
    double ztildesq = (e[2] - x2_B0(0,0,0)) * (e[2] - x2_B0(0,0,0)) / rr;
    if (xtildesq + ytildesq + ztildesq >= 1.0) {
      const double zg = (e[2] < 20.0) ? e[2] - x2_B0(0,0,0) + 40.0 : e[2] - x2_B0(0,0,0) - 40.0;
      ztildesq = zg * zg / rr;
    }
    if (xtildesq + ytildesq + ztildesq >= 1.0) continue;

    double shape = 1.0/1.85;
    shape *= exp(-0.5*xtildesq);
    shape *= exp(-0.5*ytildesq);
    shape *= exp(-0.5*ztildesq);

    fl(0,0,0,0) += a11[idx[1]] * e[4] * shape;
    fl(1,0,0,0) += (a21[idx[1]] * e[4] + a22[idx[1]] * e[5]) * shape;
    fl(2,0,0,0) += (a33[idx[1]] * e[6]) * shape;
  }
}

// DEBUG - will be removed
void KerFluctDiff(const ACC<double> &fl, const ACC<double> &ref, double *dmax, int *nz) {
  for (int c = 0; c < 3; c++) {
    const double d = fabs(fl(c,0,0,0) - ref(c,0,0,0));
    if (d > *dmax) *dmax = d;
  }
  if (fl(0,0,0,0) != 0.0 || fl(1,0,0,0) != 0.0 || fl(2,0,0,0) != 0.0) nz[0] += 1;
  if (ref(0,0,0,0) != 0.0 || ref(1,0,0,0) != 0.0 || ref(2,0,0,0) != 0.0) nz[1] += 1;
}
// end DEBUG

#endif /* _EDDY_KERNELS_H_ */
