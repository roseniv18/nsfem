#ifndef CONVERGENCE_H
#define CONVERGENCE_H

#include <Eigen/Dense>
#include <chrono>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include "FEM/finite_element/P1_element.h"
#include "FEM/finite_element/P2_element.h"
#include "FEM/finite_element/dof_handler.h"
#include "FEM/finite_element/finite_element.h"
#include "FEM/mapping/fe_mapping.h"
#include "FEM/postprocessing/postprocessing.h"
#include "FEM/quadrature/quadrature.h"
#include "math/function.h"
#include "mesh/mesh.h"
#include "mesh/parser.h"
#include "solvers/chorin/chorin.h"

namespace nsfem::convergence {

using Eigen::MatrixXd, Eigen::VectorXd, Eigen::Vector2d;
using nsfem::fem::FE, nsfem::fem::DOFHandler;
using nsfem::mapping::FEMap2D;
using nsfem::mesh::Mesh, nsfem::mesh::Element, nsfem::mesh::Node;
using nsfem::postprocessing::DFGResults, nsfem::postprocessing::DFGErrors;
using std::sin, std::numbers::pi, std::exp;

struct ObservedConvergence {
  double drag;
  double lift;
  double pressure_difference;
};

constexpr double h1 = 0.05;
constexpr double h2 = 0.025;
constexpr double h3 = 0.0125;
constexpr double h4 = 0.00625;
constexpr double h5 = 0.003125;

constexpr double max_T = 9.0;

const std::string h1_mesh_filename = "dfg_005.msh";
const std::string h2_mesh_filename = "dfg_0025.msh";
const std::string h3_mesh_filename = "dfg_00125.msh";
const std::string h4_mesh_filename = "dfg_000625.msh";
const std::string h5_mesh_filename = "dfg_0003125.msh";

class Convergence {
 public:
  Convergence();

  void spatial_convergence(const FE& velocity_fe,
                           const FE& pressure_fe,
                           const std::string& fe_pair,
                           const double dt);
  void temporal_convergence(const FE& velocity_fe, const FE& pressure_fe);

  void print_results() const;
  void print_errors() const;
  void print_convergences() const;

  void write_spatial_convergence_to_csv(
      const std::string& fe_pair,
      const std::vector<double>& mesh_sizes,
      const std::vector<DFGResults>& results,
      const std::vector<DFGErrors>& errors,
      const std::vector<ObservedConvergence>& convergences,
      const std::vector<bool>& reached_stationarity,
      const std::vector<double>& total_computational_time_ms,
      const std::vector<double>& simulation_time_s,
      const double dt);

  const std::vector<double>& get_mesh_sizes() const;
  const std::vector<std::string>& get_mesh_filenames() const;

  double T;

 private:
  std::vector<double> mesh_sizes;
  std::vector<std::string> mesh_filenames;

  std::vector<DFGResults> spatial_results;
  std::vector<DFGErrors> spatial_errors;
  std::vector<ObservedConvergence> spatial_convergences;

  std::vector<bool> reached_stationarity;

  std::vector<double> computational_times;
  std::vector<double> simulation_times;

  std::vector<DFGResults> temporal_results;
  std::vector<DFGErrors> temporal_errors;
  std::vector<ObservedConvergence> temporal_convergences;
  std::vector<double> timesteps;
};

double element_l2_err_sq(const std::size_t element_id,
                         const Mesh& mesh,
                         const Element& element,
                         const FE& fe,
                         const DOFHandler& dofh,
                         const VectorXd& fem_sol,
                         STFunction exact_sol,
                         const double t);

double element_l2_err_sq(const std::size_t element_id,
                         const Mesh& mesh,
                         const Element& element,
                         const FE& fe,
                         const DOFHandler& dofh,
                         const VectorXd& fem_sol,
                         VecFunction exact_sol,
                         const double t);

double global_l2_err(const Mesh& mesh,
                     const FE& fe,
                     const DOFHandler& dofh,
                     const VectorXd& fem_sol,
                     STFunction exact_sol,
                     const double t);

double global_l2_err(const Mesh& mesh,
                     const FE& fe,
                     const DOFHandler& dofh,
                     const VectorXd& fem_sol,
                     VecFunction exact_sol,
                     const double t);

//  STOKES
Vector2d stokes_func(const double x, const double y, const double viscosity);
Vector2d stokes_dir_func(const double x, const double y, const double t);
double stokes_ux_func(const double x, const double y, const double t);
double stokes_uy_func(const double x, const double y, const double t);
double stokes_p_func(const double x, const double y, const double t);

// NAVIER STOKES
Vector2d ns_u_dir_func(const double x, const double y, const double t);
double ns_p_dir_func(const double x, const double y, const double t);

//  POISSON
double dir_func(const double x, const double y, const double t = 0.0);
double func(const double x, const double y, const double t = 0.0);
double sol_func(const double x, const double y, const double t = 0.0);
VectorXd analytical_sol(const Mesh& mesh,
                        const FE& fe,
                        const DOFHandler& dofh,
                        STFunction exact_sol,
                        const double t);

// HEAT
double h_dir_func(const double x, const double y, const double t);
double h_func(const double x, const double y, const double t);
double h_initial_func(const double x, const double y, const double t = 0.0);
double h_sol_func(const double x, const double y, const double t);

}  // namespace nsfem::convergence
#endif
