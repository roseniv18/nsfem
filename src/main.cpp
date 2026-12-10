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
#include "performance/performance.h"
#include "solvers/chorin/chorin.h"
#include "solvers/heat_eq/heat_eq.h"
#include "solvers/poisson/poisson.h"
#include "solvers/stokes/stokes.h"

using Eigen::VectorXd;

void solve_poisson();
void solve_heat_eq(const double dt, const double T);
void solve_stokes(const double viscosity);
void solve_chorin();

int main(int argc, char** argv) {
  constexpr std::array<std::string_view, 6> valid_modes{
      "poisson", "heateq", "stokes", "chorin", "benchmark", "convergence"};

  std::string mode{};

  for (int i = 1; i < argc; i++) {
    if (argv[i] == std::string_view{"-m"}) {
      if (i + 1 < argc)
        mode = argv[i + 1];

      else {
        std::cerr << "Error: -m requires an argument!" << '\n';
        return 1;
      }
    }
  }

  if (mode.empty()) {
    std::cerr << "Error: No mode specified! (use -m <mode>)" << '\n';
    std::cout << "Supported modes are: " << '\n';

    for (int i = 0; i < valid_modes.size(); i++) {
      std::cout << valid_modes[i] << '\n';
    }

    return 1;
  }

  gmsh::initialize();

  if (mode == "poisson") {
    solve_poisson();
  } else if (mode == "heateq") {
    solve_heat_eq(0.01, 1.0);
  } else if (mode == "stokes") {
    solve_stokes(1.0);
  } else if (mode == "chorin") {
    Eigen::setNbThreads(1);
    solve_chorin();
  } else if (mode == "benchmark") {
  } else if (mode == "convergence") {
    const auto start = std::chrono::high_resolution_clock::now();

    nsfem::convergence::Convergence convergence_dfg;

    convergence_dfg.print_results();
    convergence_dfg.print_errors();
    convergence_dfg.print_convergences();

    const auto end = std::chrono::high_resolution_clock::now();

    const auto study_duration =
        std::chrono::duration_cast<std::chrono::seconds>(end - start);

    std::cout << "Convergence study for Chorin took " << study_duration << " s"
              << '\n';
  } else {
    std::cerr << "Invalid mode specified!" << '\n';
    return 1;
  }

  std::cout << "Eigen threads: " << Eigen::nbThreads() << '\n';

  gmsh::finalize();
  return 0;
}

void solve_poisson() {
  nsfem::mesh::create_unit_square_mesh(0.1, 1, "square.msh");

  Mesh mesh = nsfem::parser::read_mesh("square.msh");
  build_unique_edges_list(mesh);

  const nsfem::fem::P2_FE fe;

  const DOFHandler dofh(mesh, fe);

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

void solve_heat_eq(const double dt, const double T) {
  nsfem::mesh::create_unit_square_mesh(0.1, 1, "square.msh");

  Mesh mesh = nsfem::parser::read_mesh("square.msh");
  build_unique_edges_list(mesh);

  const nsfem::fem::P2_FE fe;

  const DOFHandler dofh(mesh, fe);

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

void solve_stokes(const double viscosity) {
  nsfem::mesh::create_unit_square_mesh(0.1, 1, "square.msh");

  Mesh mesh = nsfem::parser::read_mesh("square.msh");
  build_unique_edges_list(mesh);

  const nsfem::fem::P2_FE velocity_fe;
  const nsfem::fem::P1_FE pressure_fe;

  const DOFHandler velocity_dofh(mesh, velocity_fe);
  const DOFHandler pressure_dofh(mesh, pressure_fe);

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

void solve_chorin() {
  const std::string mesh_filename{"dfg_00125.msh"};

  Mesh dfg_mesh = nsfem::parser::read_mesh(mesh_filename);
  build_unique_edges_list(dfg_mesh);

  const nsfem::fem::P2_FE dfg_velocity_fe;
  const nsfem::fem::P1_FE dfg_pressure_fe;

  const DOFHandler dfg_velocity_dofh(dfg_mesh, dfg_velocity_fe);
  const DOFHandler dfg_pressure_dofh(dfg_mesh, dfg_pressure_fe);

  //   timestep
  const double dt = nsfem::solvers::Chorin::find_max_cfl_timestep(
      dfg_mesh, nsfem::postprocessing::viscosity, nsfem::postprocessing::Umax,
      nsfem::postprocessing::cfl_dt_factor);

  nsfem::solvers::Chorin chorin(
      dfg_mesh, dfg_velocity_fe, dfg_pressure_fe, dfg_velocity_dofh,
      dfg_pressure_dofh, dt, nsfem::postprocessing::T,
      nsfem::convergence::ns_u_dir_func, nsfem::convergence::ns_p_dir_func,
      nsfem::postprocessing::viscosity, true);

  chorin.solve();
}
