#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

#include <gmsh.h>

#include "FEM/convergence/convergence.h"
#include "FEM/finite_element/P1_element.h"
#include "FEM/finite_element/P2_element.h"
#include "mesh/parser.h"
#include "solvers/chorin/chorin.h"
#include "solvers/heat_eq/heat_eq.h"
#include "solvers/poisson/poisson.h"
#include "solvers/stokes/stokes.h"

using Eigen::VectorXd;

void solve_poisson(const Mesh& mesh, const FE& fe, const DOFHandler& dofh);
void solve_heat_eq(const Mesh& mesh,
                   const FE& fe,
                   const DOFHandler& dofh,
                   const double dt,
                   const double T);
void solve_stokes(const Mesh& mesh,
                  const FE& velocity_fe,
                  const FE& pressure_fe,
                  const DOFHandler& velocity_dofh,
                  const DOFHandler& pressure_dofh,
                  const double viscosity);
void solve_chorin(const Mesh& mesh,
                  const FE& velocity_fe,
                  const FE& pressure_fe,
                  const DOFHandler& velocity_dofh,
                  const DOFHandler& pressure_dofh,
                  const double dt,
                  const double T,
                  const double viscosity);

int main() {
  // --------------------------------------------------------------------------
  // Read mesh
  // --------------------------------------------------------------------------

  gmsh::initialize();

  nsfem::mesh::create_unit_square_mesh(0.1, 1, "square.msh");

  Mesh mesh = nsfem::parser::read_mesh("square.msh");

  //   nsfem::parser::print_mesh(mesh);

  build_unique_edges_list(mesh);

  //   std::cout << "Number of elements: " << mesh.elements.size() << '\n';
  //   std::cout << "Number of unique edges: " << mesh.unique_edges.size() <<
  //   '\n'; std::cout << "Edge ids of element 213: "
  //             << mesh.elements.at(213).edge_ids.at(0) << " "
  //             << mesh.elements.at(213).edge_ids.at(1) << " "
  //             << mesh.elements.at(213).edge_ids.at(2) << '\n';

  //

  const nsfem::fem::P2_FE poisson_fe;
  const nsfem::fem::P2_FE velocity_fe;
  const nsfem::fem::P1_FE pressure_fe;

  const DOFHandler poisson_dofh(mesh, poisson_fe);
  const DOFHandler velocity_dofh(mesh, velocity_fe);
  const DOFHandler pressure_dofh(mesh, pressure_fe);

  // --------------------------------------------------------------------------
  // Poisson
  // --------------------------------------------------------------------------
  solve_poisson(mesh, poisson_fe, poisson_dofh);

  // --------------------------------------------------------------------------
  // Heat equation
  // --------------------------------------------------------------------------
  solve_heat_eq(mesh, poisson_fe, poisson_dofh, 0.01, 1.0);

  // --------------------------------------------------------------------------
  // Stokes equation (P2/P1 Taylor Hood)
  // --------------------------------------------------------------------------
  solve_stokes(mesh, velocity_fe, pressure_fe, velocity_dofh, pressure_dofh,
               1.0);

  // --------------------------------------------------------------------------
  // Chorin (P2/P1 Taylor Hood)
  // --------------------------------------------------------------------------
  nsfem::mesh::create_dfg_mesh(0.01, 2, "dfg_2d.msh");

  Mesh dfg_mesh = nsfem::parser::read_mesh("dfg_2d.msh");

  build_unique_edges_list(dfg_mesh);

  std::cout << "\n--- DFG mesh ---\n";
  //   nsfem::parser::print_mesh(dfg_mesh);

  const DOFHandler dfg_velocity_dofh(dfg_mesh, velocity_fe);
  const DOFHandler dfg_pressure_dofh(dfg_mesh, pressure_fe);

  const auto start = std::chrono::high_resolution_clock::now();

  const double T = 15.0;
  const double dt = 0.0005;

  solve_chorin(dfg_mesh, velocity_fe, pressure_fe, dfg_velocity_dofh,
               dfg_pressure_dofh, dt, T, 0.001);

  const auto end = std::chrono::high_resolution_clock::now();

  const auto chorin_duraition =
      std::chrono::duration_cast<std::chrono::seconds>(end - start);

  std::cout << "Chorin solver took " << chorin_duraition
            << " seconds for T: " << T << " and dt: " << dt << '\n';

  gmsh::finalize();

  return 0;
}

void solve_poisson(const Mesh& mesh, const FE& fe, const DOFHandler& dofh) {
  std::cout << "========================================\n";
  std::cout << "Poisson equation\n";
  std::cout << "========================================\n";

  nsfem::solvers::Poisson poisson(mesh, fe, dofh, nsfem::convergence::func,
                                  nsfem::convergence::dir_func);

  const VectorXd poisson_sol = poisson.solve();

  const VectorXd poisson_exact = nsfem::convergence::analytical_sol(
      mesh, fe, dofh, nsfem::convergence::sol_func, 0.0);

  std::cout << "----------\n";
  std::cout << "L2 error = "
            << nsfem::convergence::global_l2_err(mesh, fe, dofh, poisson_sol,
                                                 nsfem::convergence::sol_func,
                                                 0.0)
            << '\n';

  double poisson_max_error = 0.0;

  std::cout << "poisson_sol.size() = " << poisson_sol.size() << '\n';
  std::cout << "mesh.nodes.size() = " << mesh.nodes.size() << '\n';
  std::cout << "global ndofs = " << dofh.get_global_ndofs() << '\n';

  for (Eigen::Index i = 0; i < poisson_sol.size(); ++i) {
    poisson_max_error = std::max(poisson_max_error,
                                 std::abs(poisson_sol(i) - poisson_exact(i)));
  }

  std::cout << "Max nodal error = " << poisson_max_error << '\n';

  auto [poisson_min_it, poisson_max_it] =
      std::minmax_element(poisson_sol.begin(), poisson_sol.end());

  std::cout << "FEM min = " << *poisson_min_it << '\n';
  std::cout << "FEM max = " << *poisson_max_it << '\n';
}

void solve_heat_eq(const Mesh& mesh,
                   const FE& fe,
                   const DOFHandler& dofh,
                   const double dt,
                   const double T) {
  std::cout << "\n========================================\n";
  std::cout << "Heat equation\n";
  std::cout << "========================================\n";

  nsfem::solvers::HeatEq heat_eq(mesh, fe, dofh, dt, T,
                                 nsfem::convergence::h_func,
                                 nsfem::convergence::h_dir_func);

  const VectorXd heat_sol = heat_eq.solve();

  std::cout << "----------\n";
  std::cout << "L2 error = "
            << nsfem::convergence::global_l2_err(
                   mesh, fe, dofh, heat_sol, nsfem::convergence::h_sol_func, T)
            << '\n';
}

void solve_stokes(const Mesh& mesh,
                  const FE& velocity_fe,
                  const FE& pressure_fe,
                  const DOFHandler& velocity_dofh,
                  const DOFHandler& pressure_dofh,
                  const double viscosity) {
  nsfem::solvers::Stokes stokes(mesh, velocity_fe, pressure_fe, velocity_dofh,
                                pressure_dofh, nsfem::convergence::stokes_func,
                                nsfem::convergence::stokes_dir_func, viscosity);

  const VectorXd stokes_sol = stokes.solve();

  const Eigen::Index nv = velocity_dofh.get_global_ndofs();
  const Eigen::Index np = pressure_dofh.get_global_ndofs();

  const VectorXd ux = stokes_sol.head(nv);
  const VectorXd uy = stokes_sol.segment(nv, nv);
  const VectorXd p = stokes_sol.tail(np);

  const auto first_triangle = std::find_if(
      mesh.elements.begin(), mesh.elements.end(), [](const auto& element) {
        return nsfem::mesh::is_triangle_type(element.type);
      });

  if (first_triangle == mesh.elements.end())
    throw std::runtime_error("No triangular elements found!");

  const double pressure_reference_x =
      mesh.nodes.at(first_triangle->node_ids.at(0)).x;

  VectorXd pressure_aligned = p;
  pressure_aligned.array() += pressure_reference_x;

  const double ux_l2_err = nsfem::convergence::global_l2_err(
      mesh, velocity_fe, velocity_dofh, ux, nsfem::convergence::stokes_ux_func,
      0.0);

  const double uy_l2_err = nsfem::convergence::global_l2_err(
      mesh, velocity_fe, velocity_dofh, uy, nsfem::convergence::stokes_uy_func,
      0.0);

  const double velocity_l2_err =
      std::sqrt(ux_l2_err * ux_l2_err + uy_l2_err * uy_l2_err);

  const double pressure_l2_err = nsfem::convergence::global_l2_err(
      mesh, pressure_fe, pressure_dofh, pressure_aligned,
      nsfem::convergence::stokes_p_func, 0.0);

  std::cout << "\n========================================\n";
  std::cout << "Stokes equation\n";
  std::cout << "========================================\n";

  std::cout << "Velocity DOFs (scalar): " << nv << '\n';
  std::cout << "Pressure DOFs: " << np << '\n';
  std::cout << "Total DOFs: " << stokes_sol.size() << '\n';

  std::cout << "----------\n";
  std::cout << "L2 error (ux): " << ux_l2_err << '\n';
  std::cout << "L2 error (uy): " << uy_l2_err << '\n';
  std::cout << "L2 error (velocity): " << velocity_l2_err << '\n';
  std::cout << "L2 error (pressure): " << pressure_l2_err << '\n';

  std::cout << "Pinned pressure DOF: " << p(0) << '\n';

  std::cout << "Expected L2 convergence: " << '\n';
  std::cout << "P2 Velocity: O(h^3) " << '\n';
  std::cout << "P1 Pressure: O(h^2)" << '\n';
}

void solve_chorin(const Mesh& mesh,
                  const FE& velocity_fe,
                  const FE& pressure_fe,
                  const DOFHandler& velocity_dofh,
                  const DOFHandler& pressure_dofh,
                  const double dt,
                  const double T,
                  const double viscosity) {
  std::cout << "\n========================================\n";
  std::cout << "Navier-Stokes Chorin Solver\n";
  std::cout << "========================================\n";

  nsfem::solvers::Chorin chorin(mesh, velocity_fe, pressure_fe, velocity_dofh,
                                pressure_dofh, dt, T,
                                nsfem::convergence::ns_u_dir_func,
                                nsfem::convergence::ns_p_dir_func, viscosity);

  chorin.solve();

  const VectorXd chorin_u = chorin.get_velocity();
  const VectorXd chorin_p = chorin.get_pressure();

  if (!chorin_u.allFinite() || !chorin_p.allFinite()) {
    throw std::runtime_error("Chorin produced non-finite solution values!");
  }

  std::cout << "----------\n";
  std::cout << "Chorin solution diagnostics\n";

  std::cout << "Velocity vector size: " << chorin_u.size() << '\n';
  std::cout << "Pressure vector size: " << chorin_p.size() << '\n';

  std::cout << "Maximum absolute velocity coefficient: "
            << chorin_u.cwiseAbs().maxCoeff() << '\n';

  std::cout << "Pressure range: [" << chorin_p.minCoeff() << ", "
            << chorin_p.maxCoeff() << "]\n";

  const Eigen::Vector2d forces = nsfem::postprocessing::compute_cylinder_forces(
      mesh, velocity_fe, pressure_fe, velocity_dofh, pressure_dofh, chorin_u,
      chorin_p, viscosity);

  const double pressure_difference =
      nsfem::postprocessing::compute_pressure_difference(mesh, pressure_dofh,
                                                         chorin_p);

  constexpr double rho = 1.0;
  constexpr double U_mean = 0.2;
  constexpr double D = 0.1;

  const double factor = 2.0 / (rho * U_mean * U_mean * D);

  const double drag_coefficient = factor * forces.x();
  const double lift_coefficient = factor * forces.y();

  constexpr double ref_drag_coefficient = 5.57953523384;
  constexpr double ref_lift_coefficient = 0.010618948146;
  constexpr double ref_pressure_difference = 0.11752016697;

  const double drag_relative_err =
      std::abs(drag_coefficient - ref_drag_coefficient) /
      std::abs(ref_drag_coefficient);

  const double lift_relative_err =
      std::abs(lift_coefficient - ref_lift_coefficient) /
      std::abs(ref_lift_coefficient);

  const double pressure_difference_relative_err =
      std::abs(pressure_difference - ref_pressure_difference) /
      std::abs(ref_pressure_difference);

  std::cout << "\n--- Cylinder forces ---\n";
  std::cout << "Drag force: " << forces.x() << '\n';
  std::cout << "Lift force: " << forces.y() << '\n';
  std::cout << "Drag coefficient: " << drag_coefficient << '\n';
  std::cout << "Lift coefficient: " << lift_coefficient << '\n';

  std::cout << "\n--- Relative errors ---\n";
  std::cout << "Drag coefficient err: " << drag_relative_err << '\n';
  std::cout << "Lift coefficient err: " << lift_relative_err << '\n';
  std::cout << "Pressure difference err: " << pressure_difference_relative_err
            << '\n';
}
