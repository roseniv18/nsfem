#include <Eigen/Dense>
#include <array>
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <string>

#include <gmsh.h>

#include "FEM/convergence/convergence.h"
#include "FEM/finite_element/P1_element.h"
#include "FEM/finite_element/P1b_element.h"
#include "FEM/finite_element/P2_element.h"
#include "mesh/parser.h"
#include "performance/performance.h"
#include "solvers/chorin/chorin.h"
#include "solvers/heat_eq/heat_eq.h"
#include "solvers/poisson/poisson.h"
#include "solvers/stokes/stokes.h"

using Eigen::VectorXd;

void solve_chorin(const std::size_t mesh_id,
                  const FE& dfg_velocity_fe,
                  const FE& dfg_pressure_fe,
                  const double dt,
                  const double T);

using namespace nsfem::fem;
using namespace nsfem::solvers;
using namespace nsfem::postprocessing;
using namespace nsfem::convergence;

int main(int argc, char** argv) {
  constexpr std::array<std::string_view, 6> valid_modes{
      "poisson", "heateq", "stokes", "chorin", "benchmark", "convergence"};

  std::string mode{};
  std::string pair{"P2P1"};
  std::size_t meshid{};

  for (int i = 1; i < argc; i++) {
    if (argv[i] == std::string_view{"-m"}) {
      if (i + 1 < argc)
        mode = argv[++i];

      else {
        std::cerr << "Error: -m requires an argument!" << '\n';
        return 1;
      }
    }

    else if (argv[i] == std::string_view{"-meshid"}) {
      if (i + 1 < argc) {
        std::string_view val{argv[++i]};
        auto [ptr, ec] =
            std::from_chars(val.data(), val.data() + val.size(), meshid);

        if (ec != std::errc() || ptr != val.data() + val.size()) {
          std::cerr << "Error: -meshid must be a valid positive integer!\n";
          return 1;
        }
      } else {
        std::cerr << "Error: -meshid requires an argument!\n";
        return 1;
      }
    }

    else if (argv[i] == std::string_view{"-element"}) {
      if (i + 1 < argc) {
        pair = argv[++i];

        if (pairs.find(pair) == pairs.end()) {
          std::cerr << "Invalid finite element pair: " << pair << '\n';
          std::cerr << "Supported finite element pairs:\n";

          for (const auto& [name, types] : pairs) {
            std::cerr << " " << name << '\n';
          }

          return 1;
        }
      } else {
        std::cerr << "Error: -element requires an argument!\n";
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

  if (meshid == 0 && mode != "convergence") {
    std::cerr << "Error: No mesh id specified! (use -meshid <id>) (id: 1, 2, "
                 "3, 4, 5)"
              << '\n';

    return 1;
  }

  const auto& [dfg_velocity_fe_type, dfg_pressure_fe_type] = pairs.at(pair);

  const auto dfg_velocity_fe = FE::build_fe_type(dfg_velocity_fe_type);
  const auto dfg_pressure_fe = FE::build_fe_type(dfg_pressure_fe_type);

  std::cout << "INITIALIZING WITH " << pair << " finite element pair" << '\n';

  gmsh::initialize();

  const double dt = 2.0 * 1e-4;
  const double T = 0.1;

  if (mode == "poisson") {
    solve_poisson();
  } else if (mode == "heateq") {
    solve_heat_eq(0.01, 1.0);
  } else if (mode == "stokes") {
    solve_stokes(1.0);
  } else if (mode == "chorin") {
    Eigen::setNbThreads(1);
    solve_chorin(meshid, *dfg_velocity_fe, *dfg_pressure_fe, dt, T);
  } else if (mode == "benchmark") {
  } else if (mode == "convergence") {
    const auto start = std::chrono::high_resolution_clock::now();

    Convergence convergence_dfg;

    convergence_dfg.spatial_convergence(*dfg_velocity_fe, *dfg_pressure_fe,
                                        pair, dt);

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

void solve_chorin(const std::size_t mesh_id,
                  const FE& dfg_velocity_fe,
                  const FE& dfg_pressure_fe,
                  const double dt,
                  const double T) {
  Convergence conv;

  const std::string& mesh_filename = conv.get_mesh_filenames()[mesh_id - 1];
  const double mesh_step_size = conv.get_mesh_sizes()[mesh_id - 1];

  Mesh dfg_mesh = nsfem::parser::read_mesh(mesh_filename);

  build_unique_edges_list(dfg_mesh);

  const DOFHandler dfg_velocity_dofh(dfg_mesh, dfg_velocity_fe);
  const DOFHandler dfg_pressure_dofh(dfg_mesh, dfg_pressure_fe);

  Chorin chorin(dfg_mesh, dfg_velocity_fe, dfg_pressure_fe, dfg_velocity_dofh,
                dfg_pressure_dofh, dt, T, ns_u_dir_func, ns_p_dir_func,
                viscosity, mesh_id, mesh_step_size, true);

  chorin.solve();
}
