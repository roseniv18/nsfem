#include <Eigen/Dense>
#include <chrono>
#include <fstream>
#include <iostream>
#include <string>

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

void solve_chorin(const std::string& mesh_file);

int main(int argc, char** argv) {
  constexpr std::array<std::string_view, 6> valid_modes{
      "poisson", "heateq", "stokes", "chorin", "benchmark", "convergence"};

  std::string mode{};
  std::string mesh_file{};

  for (int i = 1; i < argc; i++) {
    if (argv[i] == std::string_view{"-m"}) {
      if (i + 1 < argc)
        mode = argv[i + 1];

      else {
        std::cerr << "Error: -m requires an argument!" << '\n';
        return 1;
      }
    } else if (argv[i] == std::string_view{"-meshfile"}) {
      if (i + 1 < argc)
        mesh_file = argv[i + 1];

      else {
        std::cerr << "Error: -meshfile requires an argument!" << '\n';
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

  if (mesh_file.empty() && mode != "convergence") {
    std::cerr << "Error: No mesh file specified! (use -meshfile <file>)"
              << '\n';

    return 1;
  }

  gmsh::initialize();

  if (mode == "poisson") {
    nsfem::solvers::solve_poisson();
  } else if (mode == "heateq") {
    nsfem::solvers::solve_heat_eq(0.01, 1.0);
  } else if (mode == "stokes") {
    nsfem::solvers::solve_stokes(1.0);
  } else if (mode == "chorin") {
    Eigen::setNbThreads(1);
    solve_chorin(mesh_file);
  } else if (mode == "benchmark") {
  } else if (mode == "convergence") {
    const auto start = std::chrono::high_resolution_clock::now();

    nsfem::convergence::Convergence convergence_dfg;

    convergence_dfg.temporal_convergence();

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

void solve_chorin(const std::string& mesh_file) {
  Mesh dfg_mesh = nsfem::parser::read_mesh(mesh_file);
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
