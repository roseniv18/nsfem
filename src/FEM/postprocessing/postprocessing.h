#include <Eigen/Dense>
#include "FEM/finite_element/dof_handler.h"
#include "helpers/helpers.h"
#include "mesh/mesh.h"

namespace nsfem::postprocessing {
using nsfem::fem::DOFHandler;
using nsfem::mesh::Mesh;
/*
https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark1_re20.html
*/
struct DFGResults {
  double drag_force{};
  double lift_force{};

  double drag_coefficient{};
  double lift_coefficient{};

  double pressure_difference{};
};

Eigen::Vector2d compute_cylinder_forces(const Mesh& mesh,
                                        const FE& velocity_fe,
                                        const FE& pressure_fe,
                                        const DOFHandler& pressure_dofh,
                                        const DOFHandler& velocity_dofh,
                                        const Eigen::VectorXd& u,
                                        const Eigen::VectorXd& p,
                                        double viscosity);

double compute_pressure_difference(const Mesh& mesh,
                                   const DOFHandler& pressure_dofh,
                                   const Eigen::VectorXd& p);
}  // namespace nsfem::postprocessing
