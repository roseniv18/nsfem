#ifndef POSTPROCESSING_H
#define POSTPROCESSING_H

#include <Eigen/Dense>
#include "FEM/finite_element/dof_handler.h"
#include "helpers/helpers.h"
#include "mesh/mesh.h"

namespace nsfem::postprocessing {
using nsfem::fem::DOFHandler;
using nsfem::mesh::Mesh;

/* DFG Benchmark parameters
https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark1_re20.html
*/
constexpr double rho = 1.0;
constexpr double U_mean = 0.2;
constexpr double H = 0.41;
constexpr double Umax = 0.3;
constexpr double D = 0.1;
constexpr double factor = 2.0 / (rho * U_mean * U_mean * D);
constexpr double ref_drag_coefficient = 5.57953523384;
constexpr double ref_lift_coefficient = 0.010618948146;
constexpr double ref_pressure_difference = 0.11752016697;
constexpr double viscosity = 0.001;
constexpr double cylinder_diameter = 0.1;

constexpr double T = 9.0;
constexpr double cfl_dt_factor = 0.7;

constexpr double tol_drag = 1e-3;
constexpr double tol_lift = 1e-3;
constexpr double tol_pressure = 1e-3;

struct DFGResults {
  double drag_force{};
  double lift_force{};

  double drag_coefficient{};
  double lift_coefficient{};

  double pressure_difference{};
};

struct DFGErrors {
  double drag_abs_err;
  double lift_abs_err;
  double pressure_difference_abs_err;

  double drag_relative_err;
  double lift_relative_err;
  double pressure_difference_relative_err;
};

Eigen::Vector2d compute_cylinder_forces(const Mesh& mesh,
                                        const FE& velocity_fe,
                                        const FE& pressure_fe,
                                        const DOFHandler& velocity_dofh,
                                        const DOFHandler& pressure_dofh,
                                        const Eigen::VectorXd& u,
                                        const Eigen::VectorXd& p,
                                        double viscosity);

double compute_pressure_difference(const Mesh& mesh,
                                   const DOFHandler& pressure_dofh,
                                   const Eigen::VectorXd& p);

DFGResults analyze(const Mesh& mesh,
                   const FE& velocity_fe,
                   const FE& pressure_fe,
                   const DOFHandler& velocity_dofh,
                   const DOFHandler& pressure_dofh,
                   const VectorXd& chorin_u,
                   const VectorXd& chorin_p,
                   const double viscosity);

DFGErrors get_abs_dfg_errors(const DFGResults& results);
}  // namespace nsfem::postprocessing

#endif
