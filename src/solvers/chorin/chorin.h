#ifndef CHORIN_H
#define CHORIN_H

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include "FEM/assemble/assemble.h"
#include "FEM/assemble/convection_operator.h"
#include "FEM/finite_element/dof_handler.h"
#include "FEM/finite_element/finite_element.h"
#include "FEM/postprocessing/postprocessing.h"
#include "helpers/helpers.h"
#include "math/function.h"
#include "mesh/mesh.h"
#include "performance/performance.h"

namespace nsfem::solvers {
using Eigen::MatrixXd, Eigen::VectorXd;
using namespace nsfem::assembly;
using namespace nsfem::postprocessing;
using namespace nsfem::performance;
using nsfem::fem::FE, nsfem::fem::DOFHandler;
using nsfem::mesh::Mesh, nsfem::mesh::get_physical_group_dofs,
    nsfem::mesh::get_dirichlet_values;
using nsfem::postprocessing::compute_pressure_difference,
    nsfem::postprocessing::compute_cylinder_forces;
using SparseMatrix = Eigen::SparseMatrix<double>;

class Chorin {
 public:
  Chorin(const Mesh& mesh,
         const FE& velocity_fe,
         const FE& pressure_fe,
         const DOFHandler& velocity_dofh,
         const DOFHandler& pressure_dofh,
         const double dt,
         double T,
         VecFunction ns_u_dir_func,
         STFunction ns_p_dir_func,
         double viscosity,
         std::size_t mesh_id,
         double mesh_step_size,
         bool stop_when_stationary);

  const VectorXd& get_velocity() const { return u; }
  const VectorXd& get_pressure() const { return p; }

  /* Find the maximum allowable timestep that satisfies the CFL condition,
   * multiplied by a factor in (0, 1] */
  static double find_max_cfl_timestep(const Mesh& mesh,
                                      const double viscosity,
                                      const double max_velocity,
                                      const double factor);

  void solve();

  void print_stationarity_info(const double curr_time,
                               const int curr_step,
                               const std::size_t n_steps,
                               const double cd,
                               const double cl,
                               const double pressure_difference,
                               bool is_stationary);

  std::size_t get_nsteps() const;

  /* Whether the drag and lift coefficients (and pressure difference)'s relative
   * differences stop changing by a given tolerance */
  bool reached_stationarity;

  double get_computational_time() const;
  double get_simulation_time() const;
  double get_abs_cd_err() const;
  double get_abs_cl_err() const;
  double get_abs_pd_err() const;

 private:
  const Mesh& mesh;
  const FE& velocity_fe;
  const FE& pressure_fe;
  const DOFHandler& velocity_dofh;
  const DOFHandler& pressure_dofh;
  const int nv;
  const int NV;
  const int np;

  VectorXd velocity;
  VectorXd pressure;

  VectorXd u_initial;

  VectorXd u;
  VectorXd p;

  VecFunction ns_u_dir_func;
  STFunction ns_p_dir_func;

  double dt{};
  double T{};
  double monitoring_interval{};
  double viscosity{};
  std::size_t n_steps{};
  std::size_t mesh_id{};
  double mesh_step_size{};
  bool stop_when_stationary;

  double abs_cd_err{};
  double abs_cl_err{};
  double abs_pd_err{};

  double computational_time{};
  double simulation_time{};
};

void write_abs_err_to_csv(const std::string& filename, const DFGErrors& errors);
}  // namespace nsfem::solvers

#endif
