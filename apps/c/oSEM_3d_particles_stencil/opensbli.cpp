#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include <cmath>

#include "constants.h"
#include "Pir_data.h"
#include "TBL_data.h"

#define OPS_3D
#define OPS_API 2
#include <ops_seq_v2.h>
#include <ops_particle_seq.h>
#include <ops_grid_part_seq_v2.h>

#include "common.h"
#include "opensbliblock00_kernels.h"
#include "eddy_kernels.h"
#include "grid_part_loop.h"
#include "ops_particle_random.h"
#include "io.h"

typedef double Real;

// rank;s check for its particle box
static void local_box(ops_particle p, Real *lo, Real *hi) {
  for (int d = 0; d < OPS_MAX_DIM; d++) { lo[d] = 1.0e30; hi[d] = -1.0e30; }
  ((BoundingBox<Real> *)p->box_block)->getLocalMaxMin(lo, hi);
}

static inline bool in_box(const Real *e, const Real *lo, const Real *hi) {
  return e[0] >= lo[0] && e[0] < hi[0] && e[1] >= lo[1] && e[1] < hi[1] &&
         e[2] >= lo[2] && e[2] < hi[2];
}

// appends eddy gid at e to this rank's list; eps from the same rand draw
static void add_eddy(ops_particle p, ops_dat pos, ops_dat r, ops_dat eps, ops_dat gid,
                     ops_dat exit_flag, const Real *e, const double *v, int id) {
  const size_t i = p->no_particles;
  if (i + 1 > p->Nmax) ops_particle_realloc_data(p, (int)(2 * p->Nmax + 1));
  Real *xp = (Real *)pos->data;
  xp[3 * i] = e[0];  xp[3 * i + 1] = e[1];  xp[3 * i + 2] = e[2];
  ((Real *)r->data)[i] = radius;
  Real *ep = (Real *)eps->data;
  ep[3 * i]     = (v[3] < 0.5) ? -1.0 : 1.0;
  ep[3 * i + 1] = (v[4] < 0.5) ? -1.0 : 1.0;
  ep[3 * i + 2] = (v[5] < 0.5) ? -1.0 : 1.0;
  ((int *)exit_flag->data)[i] = 0;
  ((int *)gid->data)[i] = id;
  p->mark_deletion[i] = 0;
  p->no_particles = i + 1;
}

static double z_period = 40.0, z_band = 0.0;

// the eddy gid at e, plus its z image if it has one, kept by the ranks owning them
static void place_eddy(ops_particle p, ops_dat pos, ops_dat r, ops_dat eps, ops_dat gid,
                       ops_dat exit_flag, const Real *e, const double *v, int id,
                       const Real *lo, const Real *hi) {
  if (in_box(e, lo, hi)) add_eddy(p, pos, r, eps, gid, exit_flag, e, v, id);
  Real im[3] = {e[0], e[1], e[2]};
  if (e[2] < z_band) im[2] = e[2] + z_period;
  else if (e[2] > z_period - z_band) im[2] = e[2] - z_period;
  else return;
  if (in_box(im, lo, hi)) add_eddy(p, pos, r, eps, gid, exit_flag, im, v, -(id + 1));
}

static void seed_eddies(ops_particle p, ops_dat pos, ops_dat r, ops_dat eps, ops_dat gid,
                        ops_dat exit_flag, int neddy) {
  Real lo[OPS_MAX_DIM], hi[OPS_MAX_DIM];
  local_box(p, lo, hi);
  p->no_particles = 0;
  double v[6];
  for (int i = 0; i < neddy; i++) {
    ops_prandom_uniform_gid(seed_gbl, i, 1u, rng_method, 6, v);
    const Real e[3] = {eddy_x_min + (eddy_x_max - eddy_x_min) * v[0],
                       eddy_y_min + (eddy_y_max - eddy_y_min) * v[1],
                       eddy_z_min + (eddy_z_max - eddy_z_min) * v[2]};
    place_eddy(p, pos, r, eps, gid, exit_flag, e, v, i, lo, hi);
  }
}

// deletes the marked eddies and re-creates np eddies at the inlet. 
// gids run from max_tag + 1
static void reinsert_eddies(ops_particle p, ops_dat pos, ops_dat r, ops_dat eps, ops_dat gid,
                            ops_dat exit_flag, int np, int max_tag) {
  const int *fl = (const int *)exit_flag->data;
  for (size_t i = 0; i < p->no_particles; i++) p->mark_deletion[i] = fl[i];

  Real lo[OPS_MAX_DIM], hi[OPS_MAX_DIM];
  local_box(p, lo, hi);
  double v[6];
  for (int j = 0; j < np; j++) {
    const int new_gid = max_tag + 1 + j;
    ops_prandom_uniform_gid(seed_gbl, new_gid, 0u, rng_method, 6, v);
    // x nudged by up to one convect step, so new eddies do not all share a plane
    const Real e[3] = {eddy_x_min + increment * v[0],
                       eddy_y_min + (eddy_y_max - eddy_y_min) * v[1],
                       eddy_z_min + (eddy_z_max - eddy_z_min) * v[2]};
    place_eddy(p, pos, r, eps, gid, exit_flag, e, v, new_gid, lo, hi);
  }
  ops_particle_remove_particles(p, true);
}

// rebuilds maps and refreshes the ghost eddies from neighbouring ranks
static void rebuild_maps(ops_particle p, ops_dat *dats, int ndats) {
  ops_particle_setup_maps_with_dats(p, dats, ndats);
  ops_particle_halo_transfer_group(OPS_HALO_GRP_BORDER, true);
}

// DEBUG - will be removed: global count, duplicated ids and eddies outside their owner's box
static void check_eddies(ops_particle p, ops_dat pos, ops_dat gid, int iter) {
  Real lo[OPS_MAX_DIM], hi[OPS_MAX_DIM];
  local_box(p, lo, hi);
  const int n = (int)p->no_particles;
  const Real *xp = (const Real *)pos->data;
  int out = 0;
  for (int i = 0; i < n; i++) if (!in_box(xp + 3 * i, lo, hi)) out++;
  const int *gp = (const int *)gid->data;
  std::vector<int> ids;
  int nimg = 0;
  for (int i = 0; i < n; i++) { if (gp[i] >= 0) ids.push_back(gp[i]); else nimg++; }
  const int nreal = (int)ids.size();
  int total = nreal, outside = out, images = nimg;
#ifdef OPS_MPI
  sub_block_list sb = OPS_sub_block_list[p->block->index];
  int nranks = 1;
  MPI_Comm_size(OPS_MPI_GLOBAL, &nranks);
  std::vector<int> cnt(nranks, 0), disp(nranks, 0);
  MPI_Allgather(&nreal, 1, MPI_INT, cnt.data(), 1, MPI_INT, OPS_MPI_GLOBAL);
  total = 0;
  for (int rr = 0; rr < nranks; rr++) { disp[rr] = total; total += cnt[rr]; }
  std::vector<int> all(total);
  MPI_Allgatherv(ids.data(), nreal, MPI_INT, all.data(), cnt.data(), disp.data(), MPI_INT,
                 OPS_MPI_GLOBAL);
  ids.swap(all);
  MPI_Allreduce(&out, &outside, 1, MPI_INT, MPI_SUM, OPS_MPI_GLOBAL);
  MPI_Allreduce(&nimg, &images, 1, MPI_INT, MPI_SUM, OPS_MPI_GLOBAL);
  (void)sb;
#endif
  std::sort(ids.begin(), ids.end());
  int dup = 0;
  for (size_t i = 1; i < ids.size(); i++) if (ids[i] == ids[i - 1]) dup++;
  ops_printf("EDDY iter %d owned %d of %d dup %d outside %d max_id %d images %d\n", iter,
             total, eddies, dup, outside, ids.empty() ? -1 : ids.back(), images);
}

// DEBUG - will be removed: every real eddy on every rank (Allgatherv)
static void gather_eddies(ops_particle p, ops_dat pos, ops_dat r, ops_dat eps, ops_dat gid,
                          double *all) {
  std::vector<int> real;
  for (size_t i = 0; i < p->no_particles; i++) if (((int *)gid->data)[i] >= 0) real.push_back(i);
  const int n = (int)real.size();
  std::vector<double> mine(8 * n);
  for (int k = 0; k < n; k++) {
    const int i = real[k];
    double *s = &mine[8 * k];
    s[0] = ((int *)gid->data)[i];
    for (int d = 0; d < 3; d++) s[1 + d] = ((Real *)pos->data)[3 * i + d];
    s[4] = ((Real *)r->data)[i];
    for (int d = 0; d < 3; d++) s[5 + d] = ((Real *)eps->data)[3 * i + d];
  }
  std::vector<double> buf = mine;
#ifdef OPS_MPI
  int nranks = 1;
  MPI_Comm_size(OPS_MPI_GLOBAL, &nranks);
  std::vector<int> cnt(nranks, 0), disp(nranks, 0);
  const int nv = 8 * n;
  MPI_Allgather(&nv, 1, MPI_INT, cnt.data(), 1, MPI_INT, OPS_MPI_GLOBAL);
  int total = 0;
  for (int rr = 0; rr < nranks; rr++) { disp[rr] = total; total += cnt[rr]; }
  buf.resize(total);
  MPI_Allgatherv(mine.data(), nv, MPI_DOUBLE, buf.data(), cnt.data(), disp.data(),
                 MPI_DOUBLE, OPS_MPI_GLOBAL);
#endif
  if ((int)buf.size() != 8 * eddies)
    throw OPSException(OPS_RUNTIME_ERROR, "total eddy count changed");
  std::vector<int> order(eddies);
  for (int i = 0; i < eddies; i++) order[i] = i;
  std::sort(order.begin(), order.end(),
            [&](int a, int b) { return buf[8 * a] < buf[8 * b]; });
  for (int i = 0; i < eddies; i++)
    for (int c = 0; c < 7; c++) all[7 * i + c] = buf[8 * order[i] + 1 + c];
}
// end DEBUG

int main(int argc, char **argv)
{
// Initializing OPS
ops_init(argc,argv,1);
// Set restart to 1 to restart the simulation from HDF5 file
restart = 0;
// User defined constant values
Lx1 = 100.0;

block0np0 = 750;
block0np1 = 250;
block0np2 = 150;
niter = 100;
write_output_file = 10;
seed_gbl = 182383739u;

int check_every = 0;  // DEBUG - will be removed (-check)
for (int a = 1; a < argc; a++) {
  if (!strcmp(argv[a], "-ngrid") && a + 3 < argc) {
    block0np0 = atoi(argv[a + 1]); block0np1 = atoi(argv[a + 2]); block0np2 = atoi(argv[a + 3]);
  }
  if (!strcmp(argv[a], "-niter") && a + 1 < argc) niter = atoi(argv[a + 1]);
  if (!strcmp(argv[a], "-nout") && a + 1 < argc) write_output_file = atoi(argv[a + 1]);
  if (!strcmp(argv[a], "-seed") && a + 1 < argc) seed_gbl = (unsigned int)strtoul(argv[a + 1], nullptr, 10);
  if (!strcmp(argv[a], "-check") && a + 1 < argc) check_every = atoi(argv[a + 1]);  // DEBUG - will be removed
}

Delta0block0 = 375.0/(block0np0-1);
Delta1block0 = 100.0/(block0np1-1);
Delta2block0 = 40.0/(block0np2);
double rkB[] = {(1.0/3.0), (15.0/16.0), (8.0/15.0)};
double rkA[] = {0, (-5.0/9.0), (-153.0/128.0)};
dt = 0.025;
HDF5_timing = 0;
Pr = 0.72;
Minf = 2.0;
r = pow(Pr, 0.33333333);
Re = 873.4;
gama = 1.4;
SuthT = 110.4;
RefT = 202.17;
Twall = 1 + 0.5 * r * (gama-1) * Minf*Minf;
by = 4.0;
inv2Delta0block0 = 1.0/(Delta0block0*Delta0block0);
inv2Delta1block0 = 1.0/(Delta1block0*Delta1block0);
inv2Delta2block0 = 1.0/(Delta2block0*Delta2block0);
inv2Minf = 1.0/(Minf*Minf);
invDelta0block0 = 1.0/(Delta0block0);
invDelta1block0 = 1.0/(Delta1block0);
invDelta2block0 = 1.0/(Delta2block0);
invLx1 = 1.0/(Lx1);
invPr = 1.0/(Pr);
invRe = 1.0/(Re);
invRefT = 1.0/(RefT);
inv_gamma_m1 = 1.0/((-1 + gama));
start_averaging = 0.5 * niter;
invniter = 1.0/(niter - start_averaging);

ny = (int)trunc(block0np1 * 0.6);
uinterp = (double*)malloc(ny * sizeof(double));

//------------------- eddy variables---------------------------
// oSEM_3d had y_cutotff at 150 - setting it to block0np1 in case the grid size changes
y_cutoff = (block0np1 < 150) ? block0np1 : 150;
ndata = 121;
a11 = (double*)malloc(y_cutoff * sizeof(double));
a21 = (double*)malloc(y_cutoff * sizeof(double));
a22 = (double*)malloc(y_cutoff * sizeof(double));
a33 = (double*)malloc(y_cutoff * sizeof(double));
delta = 11.6973525411;
radius = 0.2 * delta;
eddy_x_min = -radius;
eddy_x_max = radius;
eddy_y_min = 0.0 - radius;
eddy_y_max = delta + radius;
eddy_z_min = -radius;
eddy_z_max = 40.0 + radius;
rng_method = OPS_PRNG_MINSTD;
eddy_vol = std::abs((eddy_x_max - eddy_x_min) * (eddy_y_max - eddy_y_min) * (eddy_z_max - eddy_z_min));
eddies = trunc(eddy_vol/(radius*radius*radius));
increment = 1.0 * dt;

// Boundary-layer nodes on the stretched y grid: the only ones the eddies force
int j_bl = 0;
for (int j = 0; j < block0np1; j++) {
  const double y = Lx1 * sinh(by * invLx1 * Delta1block0 * j) / sinh(by);
  if (0.08548942989301017 * y >= 1.0) break;
  j_bl = j + 1;
}

// block0np1 * 0.6 = 150
if (ny > 150) {
  ops_printf("ny = %d exceeds the size of the reduction handle used for uinterp kernel\n", ny);
  ops_exit();
  exit(1);
}

// a11, a21, a22, a33 of size y_cutoff
// 4 * y_cutoff = 4 * 150 = 600
if (4 * y_cutoff > 600) {
  ops_printf("4*y_cutoff = %d exceeds the size of the reduction handle used for RST kernel\n", 
    4 * y_cutoff);
  ops_exit();
  exit(1);
}

ops_printf("\neddies = %d\n", eddies);  // DEBUG - will be removed
//-------------------------------------------------------------

ops_decl_const("Delta0block0" , 1, "double", &Delta0block0);
ops_decl_const("Delta1block0" , 1, "double", &Delta1block0);
ops_decl_const("Delta2block0" , 1, "double", &Delta2block0);
ops_decl_const("HDF5_timing" , 1, "int", &HDF5_timing);
ops_decl_const("Lx1" , 1, "double", &Lx1);
ops_decl_const("Minf" , 1, "double", &Minf);
ops_decl_const("Pr" , 1, "double", &Pr);
ops_decl_const("Re" , 1, "double", &Re);
ops_decl_const("RefT" , 1, "double", &RefT);
ops_decl_const("SuthT" , 1, "double", &SuthT);
ops_decl_const("Twall" , 1, "double", &Twall);
ops_decl_const("block0np0" , 1, "int", &block0np0);
ops_decl_const("block0np1" , 1, "int", &block0np1);
ops_decl_const("block0np2" , 1, "int", &block0np2);
ops_decl_const("by" , 1, "double", &by);
ops_decl_const("dt" , 1, "double", &dt);
ops_decl_const("gama" , 1, "double", &gama);
ops_decl_const("inv2Delta0block0" , 1, "double", &inv2Delta0block0);
ops_decl_const("inv2Delta1block0" , 1, "double", &inv2Delta1block0);
ops_decl_const("inv2Delta2block0" , 1, "double", &inv2Delta2block0);
ops_decl_const("inv2Minf" , 1, "double", &inv2Minf);
ops_decl_const("invDelta0block0" , 1, "double", &invDelta0block0);
ops_decl_const("invDelta1block0" , 1, "double", &invDelta1block0);
ops_decl_const("invDelta2block0" , 1, "double", &invDelta2block0);
ops_decl_const("invLx1" , 1, "double", &invLx1);
ops_decl_const("invPr" , 1, "double", &invPr);
ops_decl_const("invRe" , 1, "double", &invRe);
ops_decl_const("invRefT" , 1, "double", &invRefT);
ops_decl_const("inv_gamma_m1" , 1, "double", &inv_gamma_m1);
ops_decl_const("invniter" , 1, "double", &invniter);
ops_decl_const("niter" , 1, "int", &niter);
ops_decl_const("simulation_time" , 1, "double", &simulation_time);
ops_decl_const("start_iter" , 1, "int", &start_iter);
ops_decl_const("write_output_file" , 1, "int", &write_output_file);
ops_decl_const("ny", 1, "int", &ny);
ops_decl_const("uinterp", ny, "double", uinterp);
ops_decl_const("yprofdata", 121, "double", yprofdata);
ops_decl_const("uprofdata", 121, "double", uprofdata);


// ---------------------- eddy global constants-------------------------------
ops_decl_const("y_cutoff", 1, "int", &y_cutoff);
ops_decl_const("ndata", 1, "int", &ndata);
// ops_decl_const("ydata", ndata, "double", ydata);
// ops_decl_const("uudata", ndata, "double", uudata);
// ops_decl_const("uvdata", ndata, "double", uvdata);
// ops_decl_const("vvdata", ndata, "double", vvdata);
// ops_decl_const("wwdata", ndata, "double", wwdata);
ops_decl_const("delta", 1, "double", &delta);
ops_decl_const("radius", 1, "double", &radius);
ops_decl_const("eddy_vol", 1, "double", &eddy_vol);
ops_decl_const("eddies", 1, "int", &eddies);
ops_decl_const("increment", 1, "double", &increment);

ops_decl_const("eddy_x_min", 1, "double", &eddy_x_min);
ops_decl_const("eddy_x_max", 1, "double", &eddy_x_max);
ops_decl_const("eddy_y_min", 1, "double", &eddy_y_min);
ops_decl_const("eddy_y_max", 1, "double", &eddy_y_max);
ops_decl_const("eddy_z_min", 1, "double", &eddy_z_min);
ops_decl_const("eddy_z_max", 1, "double", &eddy_z_max);


//----------------------------------------------------------------------------


// Define and Declare OPS Block
ops_block opensbliblock00 = ops_decl_block(3, "opensbliblock00");
#include "defdec_data_set.h"
// Define and declare stencils
#include "stencils.h"
#include "bc_exchanges.h"

// d_grid: the solver's coordinates
ops_dat d_grid;
{
int halo_p[] = {1, 1, 1};
int halo_m[] = {-1, -1, -1};
int size[] = {block0np0, block0np1, block0np2};
int base[] = {0, 0, 0};
double* value = nullptr;
d_grid = ops_decl_dat(opensbliblock00, 3, size, base, halo_m, halo_p, value, "double", "d_grid");
}
// up, vp, wp on the inflow plane
ops_dat d_fluct;
{
int halo_p[] = {0, 2, 2};
int halo_m[] = {0, -2, -2};
int size[] = {1, block0np1, block0np2};
int base[] = {0, 0, 0};
double* value = nullptr;
d_fluct = ops_decl_dat(opensbliblock00, 3, size, base, halo_m, halo_p, value, "double", "d_fluct");
}
// inflow-plane coordinates, which the map projects onto its bins
ops_dat d_inlet;
{
int halo_p[] = {0, 2, 2};
int halo_m[] = {0, -2, -2};
int size[] = {1, block0np1, block0np2};
int base[] = {0, 0, 0};
double* value = nullptr;
d_inlet = ops_decl_dat(opensbliblock00, 3, size, base, halo_m, halo_p, value, "double", "d_inlet");
}
// DEBUG - will be removed
ops_dat d_fcheck;
{
int halo_p[] = {0, 2, 2};
int halo_m[] = {0, -2, -2};
int size[] = {1, block0np1, block0np2};
int base[] = {0, 0, 0};
double* value = nullptr;
d_fcheck = ops_decl_dat(opensbliblock00, 3, size, base, halo_m, halo_p, value, "double", "d_fcheck");
}
// end DEBUG
// map stencil
int s3d_map[] = {-1, 0, 0, 0, 0, 0, 1, 0, 0};
ops_stencil S3D_MAP = ops_decl_stencil(3, 3, s3d_map, "eddy_map");
std::vector<int> s_search;
for (int k = -1; k <= 1; k++)
  for (int j = -1; j <= 1; j++)
    for (int i = -1; i <= 1; i++) {
      s_search.push_back(i); s_search.push_back(j); s_search.push_back(k);
    }
ops_stencil S3D_SEARCH = ops_decl_stencil(3, 27, s_search.data(), "eddy_search");

int s3d_000[] = {0, 0, 0};
int stride_yz[] = {0, 1, 1};
ops_stencil S3D_000_STRID3D_YZ = ops_decl_strided_stencil(3, 1, s3d_000, stride_yz, "S3D_000_STRID3D_YZ");

// ----------------------------- the eddy particles ---------------------------

// buffer vars to transfer data to host
ops_reduction h_np      = ops_decl_reduction_handle(sizeof(int), "int", "eddy_exits");
ops_reduction h_maxid   = ops_decl_reduction_handle(sizeof(int), "int", "eddy_max_id");
// DEBUG
ops_reduction h_fdiff   = ops_decl_reduction_handle(sizeof(double), "double", "fluct_diff");
ops_reduction h_fnz     = ops_decl_reduction_handle(2 * sizeof(int), "int", "fluct_nonzero");
ops_reduction h_rhomin  = ops_decl_reduction_handle(sizeof(double), "double", "rho_min");
// end DEBUG

// capacity 150 to match the literal dimension below; sized ny it overflows whenever block0np1 < 250
ops_reduction h_uinterp = ops_decl_reduction_handle(150 * sizeof(double), "double", "uinterp_all");
ops_reduction h_rst     = ops_decl_reduction_handle(4 * y_cutoff * sizeof(double), "double", "rst_all");

// block box from the grid; the eddies' own box is the eddy region, which reaches
// outside the grid (x < 0, y < 0)
double dx_box[] = {0.0, 0.0, 0.0};
BoundingBox<Real> *box_block = ops_create_bounding_box(opensbliblock00, d_grid, 3, dx_box,
                                                       OPS_BOX_CONFORMING, OPS_BOX_TO_BLOCK);

z_band = radius;
double eddy_region_box[] = {eddy_x_min, eddy_y_min, eddy_z_min,
                            eddy_x_max, eddy_y_max, eddy_z_max};
BoundingBox<Real> *box = ops_create_bounding_box(opensbliblock00, 3, eddy_region_box,
                                                 OPS_BOX_NONCONFORMING, 0);
ops_particle eddy_particle = ops_decl_particle(opensbliblock00, "eddies", box);

int p_base[] = {0, 0, 0};
double *null_dbl = NULL;
int *null_int = NULL;

ops_dat eddy_particle_pos = ops_decl_particle_pos_dat(eddy_particle, 3, p_base, null_dbl, "double", "position");
ops_dat eddy_particle_r   = ops_decl_particle_dat(eddy_particle, 1, p_base, null_dbl, "double", "radius");
ops_dat eddy_particle_eps_xyz = ops_decl_particle_dat(eddy_particle, 3, p_base, null_dbl, "double", "eps");
ops_dat eddy_particle_id  = ops_decl_particle_dat(eddy_particle, 1, p_base, null_int, "int", "eddy_id");
ops_dat eddy_particle_exit = ops_decl_particle_dat(eddy_particle, 1, p_base, null_int, "int", "exit");

// bins one radius wide over the stretched grid, one bin of halo for the ghost band
int map_dm[] = {-1, -1, -1};
int map_dp[] = {1, 1, 1};
double dx_map[] = {radius, radius, radius};
ops_particle_mapping map = ops_decl_mapping(eddy_particle, d_inlet, S3D_MAP, OPS_WITH_VIRTUAL,
                                            map_dm, map_dp, OPS_NON_UNI_STAG, dx_map);

ops_dat dat_border[] = {eddy_particle_pos, eddy_particle_r, eddy_particle_eps_xyz, eddy_particle_id};
const int nborder = sizeof(dat_border)/sizeof(dat_border[0]);

double eddy_region[] = {eddy_x_min, eddy_x_max, eddy_y_min, eddy_y_max, eddy_z_min, eddy_z_max};
// Init OPS partition
double partition_start0, elapsed_partition_start0, partition_end0, elapsed_partition_end0;
ops_timers(&partition_start0, &elapsed_partition_start0);
ops_partition("");
printf("Rank %d passed partition\n", ops_get_proc());  // DEBUG - will be removed
// exit(-1);
ops_timers(&partition_end0, &elapsed_partition_end0);
ops_printf("-----------------------------------------\n MPI partition and reading input file time: %lf\n -----------------------------------------\n", elapsed_partition_end0-elapsed_partition_start0);
// Restart procedure
ops_printf("\033[1;32m");
if (restart == 1){
ops_printf("OpenSBLI is restarting from the input file: restart.h5\n");
}
else {
ops_printf("OpenSBLI is starting from the initial condition.\n");
}
ops_printf("\033[0m");
// Constants from HDF5 restart file
if (restart == 1){
ops_get_const_hdf5("simulation_time", 1, "double", (char*)&simulation_time, "restart.h5");
ops_get_const_hdf5("iter", 1, "int", (char*)&start_iter, "restart.h5");
}
else {
simulation_time = 0.0;
start_iter = 0;
}
tstart = simulation_time;

if (restart == 0){
int iteration_range_36_block0[] = {-5, block0np0 + 5, -5, block0np1 + 5, -5, block0np2 + 5};
ops_par_loop(opensbliblock00Kernel036, "Grid_based_initialisation0", opensbliblock00, 3, iteration_range_36_block0,
ops_arg_dat(rhoE_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(rhou0_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(rhou1_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(rhou2_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(x0_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(x2_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(rho_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(x1_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_idx());
}

int iteration_range_38_block0[] = {0, block0np0, 0, block0np1, 0, block0np2};
ops_par_loop(opensbliblock00Kernel038, "MetricsEquation evaluation", opensbliblock00, 3, iteration_range_38_block0,
ops_arg_dat(x1_B0, 1, stencil_0_00_44_00_19, "double", OPS_READ),
ops_arg_dat(D11_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(detJ_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(wk4_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_idx());

int iteration_range_39_block0[] = {0, 1, -2, block0np1 + 2, -2, block0np2 + 2};
ops_par_loop(opensbliblock00Kernel039, "Metric_copy_block0 boundary dir0 side0", opensbliblock00, 3, iteration_range_39_block0,
ops_arg_dat(D11_B0, 1, stencil_0_22_00_00_8, "double", OPS_RW),
ops_arg_dat(detJ_B0, 1, stencil_0_22_00_00_8, "double", OPS_RW));

int iteration_range_40_block0[] = {block0np0 - 1, block0np0, -2, block0np1 + 2, -2, block0np2 + 2};
ops_par_loop(opensbliblock00Kernel040, "Metric_copy_block0 boundary dir0 side1", opensbliblock00, 3, iteration_range_40_block0,
ops_arg_dat(D11_B0, 1, stencil_0_22_00_00_8, "double", OPS_RW),
ops_arg_dat(detJ_B0, 1, stencil_0_22_00_00_8, "double", OPS_RW));

int iteration_range_41_block0[] = {-2, block0np0 + 2, 0, 1, -2, block0np2 + 2};
ops_par_loop(opensbliblock00Kernel041, "Metric_copy_block0 boundary dir1 side0", opensbliblock00, 3, iteration_range_41_block0,
ops_arg_dat(D11_B0, 1, stencil_0_00_22_00_8, "double", OPS_RW),
ops_arg_dat(detJ_B0, 1, stencil_0_00_22_00_8, "double", OPS_RW));

int iteration_range_42_block0[] = {-2, block0np0 + 2, block0np1 - 1, block0np1, -2, block0np2 + 2};
ops_par_loop(opensbliblock00Kernel042, "Metric_copy_block0 boundary dir1 side1", opensbliblock00, 3, iteration_range_42_block0,
ops_arg_dat(D11_B0, 1, stencil_0_00_22_00_8, "double", OPS_RW),
ops_arg_dat(detJ_B0, 1, stencil_0_00_22_00_8, "double", OPS_RW));

ops_halo_transfer(periodicBC_direction2_side0_43_block0);
ops_halo_transfer(periodicBC_direction2_side1_44_block0);
int iteration_range_46_block0[] = {0, block0np0, 0, block0np1, 0, block0np2};
ops_par_loop(opensbliblock00Kernel046, "MetricsEquation evaluation", opensbliblock00, 3, iteration_range_46_block0,
ops_arg_dat(D11_B0, 1, stencil_0_00_44_00_19, "double", OPS_READ),
ops_arg_dat(SD111_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_idx());

// velocity profile initialisation
int iteration_range_uinterp[] = {0, 1, 0, ny, 0, 1};
ops_par_loop(uinterp_kernel, "uinterp_kernel", opensbliblock00, 3, iteration_range_uinterp,
ops_arg_dat(d_uinterp, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(x1_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_reduce(h_uinterp, 150, "double", OPS_INC),
ops_arg_idx());

{
std::vector<double> buf(150, 0.0);
ops_reduction_result(h_uinterp, buf.data());
for (int j = 0; j < ny; j++) uinterp[j] = buf[j];
}
ops_update_const("uinterp", ny, "double", uinterp);

// DEBUG - will be removed
for(int i{0}; i < ny; i++){
  ops_printf("u: %f \n", uinterp[i]);
}
// end DEBUG

// -------------------------eddy initialisation-----------------------

// Initialise the 3d grid, then partition the eddies.
{
int coord_range[] = {0, block0np0, 0, block0np1, 0, block0np2};
ops_par_loop(KerInitGrid, "KerInitGrid", opensbliblock00, 3, coord_range,
ops_arg_dat(d_grid, 3, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(x0_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(x1_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(x2_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ));
int inlet_range[] = {0, 1, -2, block0np1 + 2, -2, block0np2 + 2};
ops_par_loop(KerInitInlet, "KerInitInlet", opensbliblock00, 3, inlet_range,
ops_arg_dat(d_inlet, 3, S3D_000_STRID3D_YZ, "double", OPS_WRITE),
ops_arg_dat(x0_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(x1_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(x2_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ));
}

ops_particle_setup_partition();

ops_printf("eddy bins %.4f wide, 3x3x3 bin search, boundary-layer nodes j < %d\n", radius, j_bl);  // DEBUG - will be removed
seed_eddies(eddy_particle, eddy_particle_pos, eddy_particle_r, eddy_particle_eps_xyz,
            eddy_particle_id, eddy_particle_exit, eddies);
rebuild_maps(eddy_particle, dat_border, nborder);
// DEBUG - will be removed
check_eddies(eddy_particle, eddy_particle_pos, eddy_particle_id, 0);
if (check_every > 0) eddy_all = (double*)malloc(eddies * 7 * sizeof(double));
// end DEBUG

int interp_iter_range[] = {0, 1, 0, y_cutoff, 0, 1};
ops_par_loop(interp_RST, "interp_RST", opensbliblock00, 3, interp_iter_range,
ops_arg_dat(x1_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(d_a11, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(d_a21, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(d_a22, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(d_a33, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_gbl(ydata, ndata, "double", OPS_READ),
ops_arg_gbl(uudata, ndata, "double", OPS_READ),
ops_arg_gbl(uvdata, ndata, "double", OPS_READ),
ops_arg_gbl(vvdata, ndata, "double", OPS_READ),
ops_arg_gbl(wwdata, ndata, "double", OPS_READ),
ops_arg_reduce(h_rst, 600, "double", OPS_INC),
ops_arg_idx());

{
std::vector<double> rst(4 * y_cutoff, 0.0);
ops_reduction_result(h_rst, rst.data());
for (int j = 0; j < y_cutoff; j++) {
  a11[j] = rst[4*j+0]; a21[j] = rst[4*j+1];
  a22[j] = rst[4*j+2]; a33[j] = rst[4*j+3];
}
}

ops_decl_const("a11", y_cutoff, "double", a11);
ops_decl_const("a21", y_cutoff, "double", a21);
ops_decl_const("a22", y_cutoff, "double", a22);
ops_decl_const("a33", y_cutoff, "double", a33);

// DEBUG - will be removed
ops_printf("eddies: %i. Eddy volume: %f \n", eddies, eddy_vol);
ops_printf("xmax: %f, xmin: %f \n", eddy_x_max, eddy_x_min);
ops_printf("ymax: %f, ymin: %f \n", eddy_y_max, eddy_y_min);
ops_printf("zmax: %f, zmin: %f \n", eddy_z_max, eddy_z_min);

for (int i{0}; i < y_cutoff; i++){
  ops_printf("a11: %f, a21: %f, a22: %f, a33: %f \n", a11[i], a21[i], a22[i], a33[i]);
}
// end DEBUG


//--------------------------------------------------------------------

// Initialize loop timers
double cpu_start0, elapsed_start0, cpu_end0, elapsed_end0;
ops_timers(&cpu_start0, &elapsed_start0);
double inner_start, elapsed_inner_start;
double inner_end, elapsed_inner_end;
ops_timers(&inner_start, &elapsed_inner_start);

// DEBUG - will be removed
double t_cpu, t0, t1;
double t_convect = 0.0, t_maps = 0.0, t_fluct = 0.0;
for(iter=start_iter; iter<=start_iter+niter - 1; iter++)
{

simulation_time = tstart + dt*((iter - start_iter)+1);
ops_update_const("simulation_time", 1, "double", &simulation_time);
if(fmod(iter+1, write_output_file) == 0){
        ops_timers(&inner_end, &elapsed_inner_end);
        ops_printf("Iteration: %d. Time-step: %.3e. Simulation time: %.5f. Time/iteration: %lf.\n", iter+1, dt, simulation_time, (elapsed_inner_end - elapsed_inner_start)/write_output_file);
        ops_NaNcheck(rho_B0);

        // DEBUG - will be removed: rho_min print
        {
        int rmin_range[] = {0, block0np0, 0, block0np1, 0, block0np2};
        double rmin = 0.0;
        ops_par_loop(KerRhoMin, "KerRhoMin", opensbliblock00, 3, rmin_range,
        ops_arg_dat(rho_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
        ops_arg_reduce(h_rhomin, 1, "double", OPS_MIN));
        ops_reduction_result(h_rhomin, &rmin);
        ops_printf("   rho_min %.6f\n", rmin);
        }
        // end DEBUG

        ops_timers(&inner_start, &elapsed_inner_start);
}

ops_timers(&t_cpu, &t0);  // DEBUG - will be removed
// ------------------------ eddy convection -----------------------------------
ops_particle_par_loop(KerConvectEddies, "convect_eddies", eddy_particle,
(ops_particle_group) nullptr, 3, OPS_PARTICLE_ITERATE_LOCAL, eddy_region, map,
ops_arg_dat_particle(eddy_particle_pos, 3, "double", eddy_particle, map, OPS_RW),
ops_arg_dat_particle(eddy_particle_exit, 1, "int", eddy_particle, map, OPS_WRITE));

int np = 0, max_tag = -1;
ops_particle_par_loop(KerCountExits, "count_exits", eddy_particle,
(ops_particle_group) nullptr, 3, OPS_PARTICLE_ITERATE_LOCAL, eddy_region, map,
ops_arg_dat_particle(eddy_particle_exit, 1, "int", eddy_particle, map, OPS_READ),
ops_arg_dat_particle(eddy_particle_id, 1, "int", eddy_particle, map, OPS_READ),
ops_arg_reduce(h_np, 1, "int", OPS_INC),
ops_arg_reduce(h_maxid, 1, "int", OPS_MAX));
ops_reduction_result(h_np, &np);
ops_reduction_result(h_maxid, &max_tag);
ops_timers(&t_cpu, &t1); t_convect += t1 - t0; t0 = t1;  // DEBUG - will be removed

// leavers replaced at the inlet, then bins and ghosts rebuilt; no eddy changes rank
ops_particle_reset_virtual_particles(eddy_particle);
if (np > 0)
  reinsert_eddies(eddy_particle, eddy_particle_pos, eddy_particle_r, eddy_particle_eps_xyz,
                  eddy_particle_id, eddy_particle_exit, np, max_tag);
rebuild_maps(eddy_particle, dat_border, nborder);
ops_timers(&t_cpu, &t1); t_maps += t1 - t0;  // DEBUG - will be removed

// DEBUG - will be removed
if (check_every > 0 && (iter + 1) % check_every == 0)
  check_eddies(eddy_particle, eddy_particle_pos, eddy_particle_id, iter + 1);

// eddy sums per inflow node, by the grid-outer bin-stencil search (grid_part_loop.h)
ops_timers(&t_cpu, &t0);  // DEBUG - will be removed
{
int fl_range[] = {0, 1, -2, block0np1 + 2, -2, block0np2 + 2};
ops_par_loop(KerZeroFluct, "zero_fluct", opensbliblock00, 3, fl_range,
ops_arg_dat(d_fluct, 3, S3D_000_STRID3D_YZ, "double", OPS_WRITE));

// interior planes only: Kernel030's z-halo output is overwritten by the periodic
// transfer that follows it, so d_fluct's halo planes are never used
int search_range[] = {0, 1, 0, j_bl, 0, block0np2};
ops_par_grid_part_loop(KerEddyFluct, "eddy_fluct", eddy_particle, (ops_particle_group) nullptr,
map, S3D_SEARCH, 3, search_range,
ops_arg_dat(d_fluct, 3, S3D_000_STRID3D_YZ, "double", OPS_RW),
ops_arg_dat(d_inlet, 3, S3D_000_STRID3D_YZ, "double", OPS_READ),
ops_arg_dat_particle(eddy_particle_pos, 3, "double", eddy_particle, map, OPS_READ),
ops_arg_dat_particle(eddy_particle_r, 1, "double", eddy_particle, map, OPS_READ),
ops_arg_dat_particle(eddy_particle_eps_xyz, 3, "double", eddy_particle, map, OPS_READ),
ops_arg_idx());

}
ops_timers(&t_cpu, &t1); t_fluct += t1 - t0;  // DEBUG - will be removed

// DEBUG - will be removed
if (check_every > 0 && (iter + 1) % check_every == 0) {
gather_eddies(eddy_particle, eddy_particle_pos, eddy_particle_r, eddy_particle_eps_xyz,
              eddy_particle_id, eddy_all);
int chk_range[] = {0, 1, 0, j_bl, 0, block0np2};
ops_par_loop(KerEddyFluctAll, "eddy_fluct_all", opensbliblock00, 3, chk_range,
ops_arg_dat(d_fcheck, 3, S3D_000_STRID3D_YZ, "double", OPS_WRITE),
ops_arg_dat(x1_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(x2_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_gbl(eddy_all, eddies * 7, "double", OPS_READ),
ops_arg_idx());
double dmax = 0.0;
int nz[2] = {0, 0};
ops_par_loop(KerFluctDiff, "fluct_diff", opensbliblock00, 3, chk_range,
ops_arg_dat(d_fluct, 3, S3D_000_STRID3D_YZ, "double", OPS_READ),
ops_arg_dat(d_fcheck, 3, S3D_000_STRID3D_YZ, "double", OPS_READ),
ops_arg_reduce(h_fdiff, 1, "double", OPS_MAX),
ops_arg_reduce(h_fnz, 2, "int", OPS_INC));
ops_reduction_result(h_fdiff, &dmax);
ops_reduction_result(h_fnz, nz);
ops_printf("FLUCT iter %d max|search - all| %.3e  nonzero nodes search %d all %d\n",
           iter + 1, dmax, nz[0], nz[1]);
}
// end DEBUG

//-----------------------------------------------------------------------------------

int iteration_range_30_block0[] = {-2, 1, -2, block0np1 + 2, -2, block0np2 + 2};
ops_par_loop(opensbliblock00Kernel030, "Dirichlet boundary dir0 side0", opensbliblock00, 3, iteration_range_30_block0,
ops_arg_dat(x1_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(rhoE_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(rhou0_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(rhou1_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(rhou2_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(rho_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(x2_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(d_fluct, 3, S3D_000_STRID3D_YZ, "double", OPS_READ),
ops_arg_idx());

int iteration_range_31_block0[] = {block0np0 - 1, block0np0, -2, block0np1 + 2, -2, block0np2 + 2};
ops_par_loop(opensbliblock00Kernel031, "Extrapolation boundary dir0 side1", opensbliblock00, 3, iteration_range_31_block0,
ops_arg_dat(rhoE_B0, 1, stencil_0_12_00_00_9, "double", OPS_RW),
ops_arg_dat(rho_B0, 1, stencil_0_12_00_00_9, "double", OPS_RW),
ops_arg_dat(rhou0_B0, 1, stencil_0_12_00_00_9, "double", OPS_RW),
ops_arg_dat(rhou1_B0, 1, stencil_0_12_00_00_9, "double", OPS_RW),
ops_arg_dat(rhou2_B0, 1, stencil_0_12_00_00_9, "double", OPS_RW));

int iteration_range_32_block0[] = {-2, block0np0 + 2, 0, 1, -2, block0np2 + 2};
ops_par_loop(opensbliblock00Kernel032, "IsothermalWall boundary dir1 side0", opensbliblock00, 3, iteration_range_32_block0,
ops_arg_dat(rhoE_B0, 1, stencil_0_00_21_00_9, "double", OPS_RW),
ops_arg_dat(rho_B0, 1, stencil_0_00_22_00_11, "double", OPS_RW),
ops_arg_dat(rhou0_B0, 1, stencil_0_00_22_00_11, "double", OPS_RW),
ops_arg_dat(rhou1_B0, 1, stencil_0_00_22_00_11, "double", OPS_RW),
ops_arg_dat(rhou2_B0, 1, stencil_0_00_22_00_11, "double", OPS_RW));

int iteration_range_33_block0[] = {-2, block0np0 + 2, block0np1 - 1, block0np1 + 2, -2, block0np2 + 2};
ops_par_loop(opensbliblock00Kernel033, "Dirichlet boundary dir1 side1", opensbliblock00, 3, iteration_range_33_block0,
ops_arg_dat(rhoE_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(rhou0_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(rhou1_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(rho_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhou2_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW));

ops_halo_transfer(periodicBC_direction2_side0_34_block0);
ops_halo_transfer(periodicBC_direction2_side1_35_block0);
for(stage=0; stage<=2; stage++)
{
int iteration_range_1_block0[] = {-2, block0np0 + 2, -2, block0np1 + 2, -2, block0np2 + 2};
ops_par_loop(opensbliblock00Kernel001, "CRu0_B0", opensbliblock00, 3, iteration_range_1_block0,
ops_arg_dat(rho_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(rhou0_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(u0_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE));

int iteration_range_3_block0[] = {-2, block0np0 + 2, -2, block0np1 + 2, -2, block0np2 + 2};
ops_par_loop(opensbliblock00Kernel003, "CRu1_B0", opensbliblock00, 3, iteration_range_3_block0,
ops_arg_dat(rho_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(rhou1_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(u1_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE));

int iteration_range_5_block0[] = {-2, block0np0 + 2, -2, block0np1 + 2, -2, block0np2 + 2};
ops_par_loop(opensbliblock00Kernel005, "CRu2_B0", opensbliblock00, 3, iteration_range_5_block0,
ops_arg_dat(rho_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(rhou2_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(u2_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE));

int iteration_range_16_block0[] = {-2, block0np0 + 2, -2, block0np1 + 2, -2, block0np2 + 2};
ops_par_loop(opensbliblock00Kernel016, "CRp_B0", opensbliblock00, 3, iteration_range_16_block0,
ops_arg_dat(rhoE_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(rho_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(u0_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(u1_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(u2_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(p_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE));

int iteration_range_7_block0[] = {-2, block0np0 + 2, -2, block0np1 + 2, -2, block0np2 + 2};
ops_par_loop(opensbliblock00Kernel007, "CRT_B0", opensbliblock00, 3, iteration_range_7_block0,
ops_arg_dat(p_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(rho_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(T_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE));

int iteration_range_22_block0[] = {-2, block0np0 + 2, -2, block0np1 + 2, -2, block0np2 + 2};
ops_par_loop(opensbliblock00Kernel022, "CRmu_B0", opensbliblock00, 3, iteration_range_22_block0,
ops_arg_dat(T_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(mu_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE));

int iteration_range_0_block0[] = {0, block0np0, -2, block0np1 + 2, -2, block0np2 + 2};
ops_par_loop(opensbliblock00Kernel000, "Derivative evaluation CD u0_B0 xi0 ", opensbliblock00, 3, iteration_range_0_block0,
ops_arg_dat(u0_B0, 1, stencil_0_44_00_00_19, "double", OPS_READ),
ops_arg_dat(wk0_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_idx());

int iteration_range_2_block0[] = {0, block0np0, -2, block0np1 + 2, 0, block0np2};
ops_par_loop(opensbliblock00Kernel002, "Derivative evaluation CD u1_B0 xi0 ", opensbliblock00, 3, iteration_range_2_block0,
ops_arg_dat(u1_B0, 1, stencil_0_44_00_00_19, "double", OPS_READ),
ops_arg_dat(wk1_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_idx());

int iteration_range_4_block0[] = {0, block0np0, 0, block0np1, -2, block0np2 + 2};
ops_par_loop(opensbliblock00Kernel004, "Derivative evaluation CD u2_B0 xi0 ", opensbliblock00, 3, iteration_range_4_block0,
ops_arg_dat(u2_B0, 1, stencil_0_44_00_00_19, "double", OPS_READ),
ops_arg_dat(wk2_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_idx());

int iteration_range_6_block0[] = {0, block0np0, 0, block0np1, 0, block0np2};
ops_par_loop(opensbliblock00Kernel006, "Derivative evaluation CD T_B0 xi0 ", opensbliblock00, 3, iteration_range_6_block0,
ops_arg_dat(T_B0, 1, stencil_0_44_00_00_19, "double", OPS_READ),
ops_arg_dat(wk3_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_idx());

int iteration_range_8_block0[] = {0, block0np0, 0, block0np1, 0, block0np2};
ops_par_loop(opensbliblock00Kernel008, "Derivative evaluation CD u0_B0 xi1 ", opensbliblock00, 3, iteration_range_8_block0,
ops_arg_dat(u0_B0, 1, stencil_0_00_44_00_19, "double", OPS_READ),
ops_arg_dat(wk4_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_idx());

int iteration_range_9_block0[] = {0, block0np0, 0, block0np1, -2, block0np2 + 2};
ops_par_loop(opensbliblock00Kernel009, "Derivative evaluation CD u1_B0 xi1 ", opensbliblock00, 3, iteration_range_9_block0,
ops_arg_dat(u1_B0, 1, stencil_0_00_44_00_19, "double", OPS_READ),
ops_arg_dat(wk5_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_idx());

int iteration_range_10_block0[] = {0, block0np0, 0, block0np1, -2, block0np2 + 2};
ops_par_loop(opensbliblock00Kernel010, "Derivative evaluation CD u2_B0 xi1 ", opensbliblock00, 3, iteration_range_10_block0,
ops_arg_dat(u2_B0, 1, stencil_0_00_44_00_19, "double", OPS_READ),
ops_arg_dat(wk6_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_idx());

int iteration_range_11_block0[] = {0, block0np0, 0, block0np1, 0, block0np2};
ops_par_loop(opensbliblock00Kernel011, "Derivative evaluation CD T_B0 xi1 ", opensbliblock00, 3, iteration_range_11_block0,
ops_arg_dat(T_B0, 1, stencil_0_00_44_00_19, "double", OPS_READ),
ops_arg_dat(wk7_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_idx());

int iteration_range_12_block0[] = {0, block0np0, 0, block0np1, 0, block0np2};
ops_par_loop(opensbliblock00Kernel012, "Derivative evaluation CD u0_B0 xi2 ", opensbliblock00, 3, iteration_range_12_block0,
ops_arg_dat(u0_B0, 1, stencil_0_00_00_22_8, "double", OPS_READ),
ops_arg_dat(wk8_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE));

int iteration_range_13_block0[] = {0, block0np0, 0, block0np1, 0, block0np2};
ops_par_loop(opensbliblock00Kernel013, "Derivative evaluation CD u1_B0 xi2 ", opensbliblock00, 3, iteration_range_13_block0,
ops_arg_dat(u1_B0, 1, stencil_0_00_00_22_8, "double", OPS_READ),
ops_arg_dat(wk9_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE));

int iteration_range_14_block0[] = {0, block0np0, 0, block0np1, 0, block0np2};
ops_par_loop(opensbliblock00Kernel014, "Derivative evaluation CD u2_B0 xi2 ", opensbliblock00, 3, iteration_range_14_block0,
ops_arg_dat(u2_B0, 1, stencil_0_00_00_22_8, "double", OPS_READ),
ops_arg_dat(wk10_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE));

int iteration_range_15_block0[] = {0, block0np0, 0, block0np1, 0, block0np2};
ops_par_loop(opensbliblock00Kernel015, "Derivative evaluation CD T_B0 xi2 ", opensbliblock00, 3, iteration_range_15_block0,
ops_arg_dat(T_B0, 1, stencil_0_00_00_22_8, "double", OPS_READ),
ops_arg_dat(wk11_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE));

int iteration_range_28_block0[] = {0, block0np0, 0, block0np1, 0, block0np2};
ops_par_loop(opensbliblock00Kernel028, "Convective terms", opensbliblock00, 3, iteration_range_28_block0,
ops_arg_dat(D11_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(p_B0, 1, stencil_0_44_44_22_43, "double", OPS_READ),
ops_arg_dat(rhoE_B0, 1, stencil_0_44_44_22_43, "double", OPS_READ),
ops_arg_dat(rho_B0, 1, stencil_0_44_44_22_43, "double", OPS_READ),
ops_arg_dat(rhou0_B0, 1, stencil_0_44_44_22_43, "double", OPS_READ),
ops_arg_dat(rhou1_B0, 1, stencil_0_44_44_22_43, "double", OPS_READ),
ops_arg_dat(rhou2_B0, 1, stencil_0_44_44_22_43, "double", OPS_READ),
ops_arg_dat(u0_B0, 1, stencil_0_44_00_00_19, "double", OPS_READ),
ops_arg_dat(u1_B0, 1, stencil_0_00_44_00_19, "double", OPS_READ),
ops_arg_dat(u2_B0, 1, stencil_0_00_00_22_11, "double", OPS_READ),
ops_arg_dat(wk0_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(wk10_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(wk1_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(wk2_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(wk4_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(wk5_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(wk6_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(wk8_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(wk9_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(Residual0_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(Residual1_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(Residual2_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(Residual3_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(Residual4_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_idx());

int iteration_range_29_block0[] = {0, block0np0, 0, block0np1, 0, block0np2};
ops_par_loop(opensbliblock00Kernel029, "Viscous terms", opensbliblock00, 3, iteration_range_29_block0,
ops_arg_dat(D11_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(SD111_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(T_B0, 1, stencil_0_44_44_22_43, "double", OPS_READ),
ops_arg_dat(mu_B0, 1, stencil_0_44_44_22_43, "double", OPS_READ),
ops_arg_dat(u0_B0, 1, stencil_0_44_44_22_43, "double", OPS_READ),
ops_arg_dat(u1_B0, 1, stencil_0_44_44_22_43, "double", OPS_READ),
ops_arg_dat(u2_B0, 1, stencil_0_44_44_22_43, "double", OPS_READ),
ops_arg_dat(wk0_B0, 1, stencil_0_00_44_22_27, "double", OPS_READ),
ops_arg_dat(wk10_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(wk11_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(wk1_B0, 1, stencil_0_00_44_00_19, "double", OPS_READ),
ops_arg_dat(wk2_B0, 1, stencil_0_00_00_22_11, "double", OPS_READ),
ops_arg_dat(wk3_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(wk4_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(wk5_B0, 1, stencil_0_00_00_22_11, "double", OPS_READ),
ops_arg_dat(wk6_B0, 1, stencil_0_00_00_22_11, "double", OPS_READ),
ops_arg_dat(wk7_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(wk8_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(wk9_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(Residual1_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(Residual2_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(Residual3_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(Residual4_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_idx());

int iteration_range_49_block0[] = {0, block0np0, 0, block0np1, 0, block0np2};
ops_par_loop(opensbliblock00Kernel049, "Temporal solution advancement", opensbliblock00, 3, iteration_range_49_block0,
ops_arg_dat(Residual0_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(Residual1_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(Residual2_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(Residual3_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(Residual4_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(rhoE_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhoE_RKold_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rho_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rho_RKold_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhou0_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhou0_RKold_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhou1_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhou1_RKold_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhou2_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhou2_RKold_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_gbl(&rkA[stage], 1, "double", OPS_READ),
ops_arg_gbl(&rkB[stage], 1, "double", OPS_READ));

int iteration_range_30_block0[] = {-2, 1, -2, block0np1 + 2, -2, block0np2 + 2};
ops_par_loop(opensbliblock00Kernel030, "Dirichlet boundary dir0 side0", opensbliblock00, 3, iteration_range_30_block0,
ops_arg_dat(x1_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(rhoE_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(rhou0_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(rhou1_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(rhou2_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(rho_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(x2_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(d_fluct, 3, S3D_000_STRID3D_YZ, "double", OPS_READ),
ops_arg_idx());

int iteration_range_31_block0[] = {block0np0 - 1, block0np0, -2, block0np1 + 2, -2, block0np2 + 2};
ops_par_loop(opensbliblock00Kernel031, "Extrapolation boundary dir0 side1", opensbliblock00, 3, iteration_range_31_block0,
ops_arg_dat(rhoE_B0, 1, stencil_0_12_00_00_9, "double", OPS_RW),
ops_arg_dat(rho_B0, 1, stencil_0_12_00_00_9, "double", OPS_RW),
ops_arg_dat(rhou0_B0, 1, stencil_0_12_00_00_9, "double", OPS_RW),
ops_arg_dat(rhou1_B0, 1, stencil_0_12_00_00_9, "double", OPS_RW),
ops_arg_dat(rhou2_B0, 1, stencil_0_12_00_00_9, "double", OPS_RW));

int iteration_range_32_block0[] = {-2, block0np0 + 2, 0, 1, -2, block0np2 + 2};
ops_par_loop(opensbliblock00Kernel032, "IsothermalWall boundary dir1 side0", opensbliblock00, 3, iteration_range_32_block0,
ops_arg_dat(rhoE_B0, 1, stencil_0_00_21_00_9, "double", OPS_RW),
ops_arg_dat(rho_B0, 1, stencil_0_00_22_00_11, "double", OPS_RW),
ops_arg_dat(rhou0_B0, 1, stencil_0_00_22_00_11, "double", OPS_RW),
ops_arg_dat(rhou1_B0, 1, stencil_0_00_22_00_11, "double", OPS_RW),
ops_arg_dat(rhou2_B0, 1, stencil_0_00_22_00_11, "double", OPS_RW));

int iteration_range_33_block0[] = {-2, block0np0 + 2, block0np1 - 1, block0np1 + 2, -2, block0np2 + 2};
ops_par_loop(opensbliblock00Kernel033, "Dirichlet boundary dir1 side1", opensbliblock00, 3, iteration_range_33_block0,
ops_arg_dat(rhoE_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(rhou0_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(rhou1_B0, 1, stencil_0_00_00_00_3, "double", OPS_WRITE),
ops_arg_dat(rho_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhou2_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW));

ops_halo_transfer(periodicBC_direction2_side0_34_block0);
ops_halo_transfer(periodicBC_direction2_side1_35_block0);
}
if(iter > start_averaging){
int iteration_range_47_block0[] = {0, block0np0, 0, block0np1, 0, block0np2};
ops_par_loop(opensbliblock00Kernel047, "user kernel InTheSimulation", opensbliblock00, 3, iteration_range_47_block0,
ops_arg_dat(rhoE_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(rho_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(rhou0_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(rhou1_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(rhou2_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(rhoE_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rho_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhou0_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhou0u0_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhou0u1_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhou0u2_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhou1_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhou1u1_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhou1u2_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhou2_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhou2u2_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhorhou0u0_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW));

int iteration_range_new01_block0[] = {0, block0np0, 0, block0np1, 0, block0np2};
ops_par_loop(opensbliblock00Kernel_new01, "opensbliblock00Kernel_new01", opensbliblock00, 3, iteration_range_new01_block0,
ops_arg_dat(mu_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(rho_B0, 1, stencil_0_00_44_00_16, "double", OPS_READ),
ops_arg_dat(rhou0_B0, 1, stencil_0_00_44_00_16, "double", OPS_READ),
ops_arg_dat(rhou1_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(rhou2_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(D11_B0, 1, stencil_0_00_00_00_3, "double", OPS_READ),
ops_arg_dat(taux0x1_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(l_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(mu_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(du0dx1_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(u0_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(u1_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(u2_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(u0u0_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(u1u1_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(u2u2_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(u0u1_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(utau_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_idx());
}

if (fmod(1 + iter,write_output_file) == 0 || iter == 0){
HDF5_IO_Write_0_opensbliblock00_dynamic(opensbliblock00, iter, rho_B0, rhou0_B0, rhou1_B0, rhou2_B0, rhoE_B0, x0_B0, x1_B0, x2_B0, D11_B0, T_B0, mu_B0, p_B0, HDF5_timing);
}


}
ops_timers(&cpu_end0, &elapsed_end0);
ops_printf("\nTimings are:\n");
ops_printf("-----------------------------------------\n");
ops_printf("Total Wall time %lf\n",elapsed_end0-elapsed_start0);
// DEBUG - will be removed
ops_printf("eddy cost per iteration (s): convect %.3e  reinsert + maps %.3e  fluct search %.3e\n",
           t_convect / niter, t_maps / niter, t_fluct / niter);

int iteration_range_48_block0[] = {0, block0np0, 0, block0np1, 0, block0np2};
ops_par_loop(opensbliblock00Kernel048, "user kernel AfterSimulationEnds", opensbliblock00, 3, iteration_range_48_block0,
ops_arg_dat(rhoE_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rho_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhou0_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhou0u0_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhou0u1_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhou0u2_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhou1_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhou1u1_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhou1u2_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhou2_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhou2u2_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(rhorhou0u0_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(taux0x1_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(l_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(du0dx1_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(mu_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(u0_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(u1_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(u2_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(u0u0_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(u1u1_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(u2u2_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(u0u1_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW),
ops_arg_dat(utau_mean_B0, 1, stencil_0_00_00_00_3, "double", OPS_RW));

HDF5_IO_Write_0_opensbliblock00(opensbliblock00, rho_B0, rhou0_B0, rhou1_B0, rhou2_B0, rhoE_B0, x0_B0, x1_B0, x2_B0, D11_B0, T_B0, mu_B0, p_B0, HDF5_timing);
HDF5_IO_Write_1_opensbliblock00(opensbliblock00, rho_mean_B0, rhou0_mean_B0, rhou1_mean_B0, rhou2_mean_B0, rhoE_mean_B0, rhou0u0_mean_B0, rhou1u1_mean_B0, rhou2u2_mean_B0, rhou0u1_mean_B0, rhou1u2_mean_B0, rhou0u2_mean_B0, rhou0u0_mean_B0, taux0x1_mean_B0, l_mean_B0, du0dx1_mean_B0, mu_mean_B0, u0_mean_B0, u1_mean_B0, u2_mean_B0, u0u0_mean_B0, u1u1_mean_B0, u2u2_mean_B0, u0u1_mean_B0, utau_mean_B0, HDF5_timing);


// run with OPS_DIAGS=2 or this function will have no output
ops_timing_output_stdout();

// ops_exit() segfaults in ops_mpi_exit (ops_mpi_partition.cpp:1563), so shut down here
fflush(nullptr);
#ifdef OPS_MPI
MPI_Barrier(OPS_MPI_GLOBAL);
MPI_Finalize();
#endif
return 0;
//Main program end 
}
