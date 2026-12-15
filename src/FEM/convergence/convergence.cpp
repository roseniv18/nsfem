#include "convergence.h"

namespace nsfem::convergence {
Convergence::Convergence()
    : mesh_sizes{h1, h2, h3, h4},
      mesh_filenames{h1_mesh_filename, h2_mesh_filename, h3_mesh_filename,
                     h4_mesh_filename},
      T{max_T} {
  //   initial timestep
  const Mesh& mesh_temporal_analysis =
      nsfem::parser::read_mesh(mesh_filenames.at(3));

  const double initial_dt = nsfem::solvers::Chorin::find_max_cfl_timestep(
      mesh_temporal_analysis, nsfem::postprocessing::viscosity,
      nsfem::postprocessing::Umax, 0.85);
  timesteps = {initial_dt, initial_dt / 2.0, initial_dt / 4.0,
               initial_dt / 8.0};

  const std::size_t ns = mesh_sizes.size();
  const std::size_t nt = timesteps.size();

  spatial_results.reserve(ns);
  spatial_errors.reserve(ns);
  spatial_convergences.reserve(ns - 1);

  temporal_results.reserve(nt);
  temporal_errors.reserve(nt);
  temporal_convergences.reserve(nt - 1);

  reached_stationarity.reserve(ns);
}

void Convergence::spatial_convergence(const FE& velocity_fe,
                                      const FE& pressure_fe,
                                      const std::string& fe_pair,
                                      const double dt) {
  spatial_results.clear();
  spatial_errors.clear();
  spatial_convergences.clear();

  reached_stationarity.clear();

  computational_times.clear();
  simulation_times.clear();
  const std::size_t n = mesh_sizes.size();

  for (int i = 0; i < n; i++) {
    const double curr_mesh_size = mesh_sizes.at(i);
    const std::string& curr_mesh_filename = mesh_filenames.at(i);

    Mesh mesh = nsfem::parser::read_mesh(curr_mesh_filename);

    std::size_t n_triangles = 0;
    std::size_t n_boundary = 0;

    for (const auto& element : mesh.elements) {
      if (is_triangle_type(element.type))
        n_triangles++;

      if (is_line_type(element.type))
        n_boundary++;
    }

    nsfem::mesh::build_unique_edges_list(mesh);

    const DOFHandler dfg_velocity_dofh(mesh, velocity_fe);
    const DOFHandler dfg_pressure_dofh(mesh, pressure_fe);

    nsfem::solvers::Chorin chorin(
        mesh, velocity_fe, pressure_fe, dfg_velocity_dofh, dfg_pressure_dofh,
        dt, T, nsfem::convergence::ns_u_dir_func,
        nsfem::convergence::ns_p_dir_func, nsfem::postprocessing::viscosity,
        i + 1, curr_mesh_size, true);

    chorin.solve();

    computational_times.push_back(chorin.get_computational_time());
    simulation_times.push_back(chorin.get_simulation_time());

    const auto& velocity = chorin.get_velocity();
    const auto& pressure = chorin.get_pressure();

    const DFGResults& result = nsfem::postprocessing::analyze(
        mesh, velocity_fe, pressure_fe, dfg_velocity_dofh, dfg_pressure_dofh,
        velocity, pressure, nsfem::postprocessing::viscosity);

    const DFGErrors& abs_error =
        nsfem::postprocessing::get_abs_dfg_errors(result);

    reached_stationarity.push_back(chorin.reached_stationarity);

    if (!reached_stationarity.at(i))
      std::cerr << "WARNING: Chorin solver did not reach stationary / laminar "
                   "flow for mesh with h = "
                << curr_mesh_size << '\n';

    spatial_results.push_back(result);
    spatial_errors.push_back(abs_error);

    std::cout << "\nDFG results for mesh " << i + 1 << ":\n";

    std::cout << "  Drag: " << result.drag_coefficient << '\n';

    std::cout << "  Lift: " << result.lift_coefficient << '\n';

    std::cout << "  Pressure difference: " << result.pressure_difference
              << '\n';

    std::cout << "Absolute errors:\n";

    std::cout << "  Drag: " << abs_error.drag_abs_err << '\n';

    std::cout << "  Lift: " << abs_error.lift_abs_err << '\n';

    std::cout << "  Pressure difference: "
              << abs_error.pressure_difference_abs_err << '\n';
  }

  //   Calculate the observed convergence orders between mesh resolutions
  for (int i = 1; i < n; i++) {
    const DFGErrors& curr = spatial_errors.at(i);
    const DFGErrors& prev = spatial_errors.at(i - 1);

    const double h_coarse = mesh_sizes.at(i - 1);
    const double h_fine = mesh_sizes.at(i);

    const double refinement_ratio = h_coarse / h_fine;

    ObservedConvergence convergence;

    convergence.drag = std::log(prev.drag_abs_err / curr.drag_abs_err) /
                       std::log(refinement_ratio);

    convergence.lift = std::log(prev.lift_abs_err / curr.lift_abs_err) /
                       std::log(refinement_ratio);

    convergence.pressure_difference =
        std::log(prev.pressure_difference_abs_err /
                 curr.pressure_difference_abs_err) /
        std::log(refinement_ratio);

    spatial_convergences.push_back(convergence);
  }

  //   export to csv
  write_spatial_convergence_to_csv(fe_pair, mesh_sizes, spatial_results,
                                   spatial_errors, spatial_convergences,
                                   reached_stationarity, computational_times,
                                   simulation_times, dt);
}

void Convergence::write_spatial_convergence_to_csv(
    const std::string& fe_pair,
    const std::vector<double>& mesh_sizes,
    const std::vector<DFGResults>& results,
    const std::vector<DFGErrors>& errors,
    const std::vector<ObservedConvergence>& convergences,
    const std::vector<bool>& reached_stationarity,
    const std::vector<double>& total_computational_time_ms,
    const std::vector<double>& simulation_time_s,
    const double dt) {
  const std::size_t n = mesh_sizes.size();

  // -------------------------------------------------------------
  // Validate input dimensions.
  // -------------------------------------------------------------

  if (results.size() != n || errors.size() != n ||
      reached_stationarity.size() != n ||
      total_computational_time_ms.size() != n ||
      simulation_time_s.size() != n ||
      convergences.size() != (n > 0 ? n - 1 : 0)) {
    throw std::invalid_argument(
        "Inconsistent data dimensions in spatial convergence CSV.");
  }

  // -------------------------------------------------------------
  // Prepare output directory and filename.
  // -------------------------------------------------------------

  const std::filesystem::path output_dir = "convergence_results";

  std::filesystem::create_directories(output_dir);

  std::string safe_name;

  for (const unsigned char c : fe_pair) {
    if (std::isalnum(c) || c == '_' || c == '-')
      safe_name += static_cast<char>(c);
    else
      safe_name += '_';
  }

  if (safe_name.empty())
    safe_name = "FE_pair";

  const std::filesystem::path output_path =
      output_dir / (safe_name + "_spatial_convergence.csv");

  std::ofstream file(output_path);

  if (!file.is_open()) {
    throw std::runtime_error("Failed to open spatial convergence CSV: " +
                             output_path.string());
  }

  file << std::setprecision(17);

  // Escape string values for CSV.
  const auto csv_escape = [](const std::string& value) {
    if (value.find_first_of(",\"\n\r") == std::string::npos)
      return value;

    std::string escaped = "\"";

    for (const char c : value) {
      if (c == '"')
        escaped += "\"\"";
      else
        escaped += c;
    }

    escaped += '"';
    return escaped;
  };

  // -------------------------------------------------------------
  // CSV header.
  // -------------------------------------------------------------

  file << "fe_pair,"
       << "mesh_id,"
       << "mesh_size,"
       << "dt,"
       << "quantity,"
       << "value,"
       << "absolute_error,"
       << "observed_convergence_order,"
       << "reached_stationarity,"
       << "computational_time_ms,"
       << "simulation_time_s\n";

  // -------------------------------------------------------------
  // Write three records per mesh.
  // -------------------------------------------------------------

  for (std::size_t i = 0; i < n; ++i) {
    const DFGResults& result = results.at(i);
    const DFGErrors& error = errors.at(i);

    const double mesh_size = mesh_sizes.at(i);

    const double computational_time = total_computational_time_ms.at(i);

    const double simulation_time = simulation_time_s.at(i);

    const bool stationary = reached_stationarity.at(i);

    // No observed convergence order for the coarsest mesh.
    double cd_order = std::numeric_limits<double>::quiet_NaN();

    double cl_order = std::numeric_limits<double>::quiet_NaN();

    double pressure_order = std::numeric_limits<double>::quiet_NaN();

    // The order comparing mesh i-1 with mesh i is associated
    // with the finer mesh (i).
    if (i > 0) {
      const ObservedConvergence& convergence = convergences.at(i - 1);

      cd_order = convergence.drag;
      cl_order = convergence.lift;
      pressure_order = convergence.pressure_difference;
    }

    // ---------------------------------------------------------
    // Write one quantity to CSV.
    // ---------------------------------------------------------

    const auto write_row = [&file, &csv_escape, &fe_pair, i, mesh_size, dt,
                            stationary, computational_time, simulation_time](
                               const std::string& quantity, const double value,
                               const double abs_error,
                               const double observed_order) {
      file << csv_escape(fe_pair) << ',' << i + 1 << ',' << mesh_size << ','
           << dt << ',' << quantity << ',' << value << ',' << abs_error << ',';

      // Leave unavailable orders empty.
      if (std::isfinite(observed_order))
        file << observed_order;

      file << ',' << (stationary ? 1 : 0) << ',' << computational_time << ','
           << simulation_time << '\n';
    };

    write_row("drag_coefficient", result.drag_coefficient, error.drag_abs_err,
              cd_order);

    write_row("lift_coefficient", result.lift_coefficient, error.lift_abs_err,
              cl_order);

    write_row("pressure_difference", result.pressure_difference,
              error.pressure_difference_abs_err, pressure_order);
  }

  file.close();

  if (!file) {
    throw std::runtime_error("Failed while writing spatial convergence CSV: " +
                             output_path.string());
  }

  std::cout << "Spatial convergence CSV successfully written: " << output_path
            << '\n';
}

void Convergence::temporal_convergence(const FE& velocity_fe,
                                       const FE& pressure_fe) {
  std::cout << "--- BEGINNING TEMPORAL CONVERGENCE ANALYSIS ---" << '\n';

  temporal_results.clear();
  temporal_errors.clear();
  temporal_convergences.clear();

  const std::size_t mesh_id = 4;
  const std::string& mesh_filename = mesh_filenames.at(mesh_id - 1);
  const double mesh_step_size = mesh_sizes.at(mesh_id - 1);

  Mesh mesh = nsfem::parser::read_mesh(mesh_filename);
  std::cout << "--- MESH STEP SIZE:  " << mesh_step_size << " ---" << '\n';

  nsfem::mesh::build_unique_edges_list(mesh);

  const DOFHandler dfg_velocity_dofh(mesh, velocity_fe);
  const DOFHandler dfg_pressure_dofh(mesh, pressure_fe);

  for (std::size_t i = 0; i < timesteps.size(); i++) {
    const double dt = timesteps.at(i);
    std::cout << "--- CURRENT TIME STEP: " << dt << " ---" << '\n';

    nsfem::solvers::Chorin chorin(
        mesh, velocity_fe, pressure_fe, dfg_velocity_dofh, dfg_pressure_dofh,
        dt, T, nsfem::convergence::ns_u_dir_func,
        nsfem::convergence::ns_p_dir_func, nsfem::postprocessing::viscosity,
        mesh_id, mesh_step_size, false);

    chorin.solve();

    const auto& velocity = chorin.get_velocity();
    const auto& pressure = chorin.get_pressure();

    const DFGResults& result = nsfem::postprocessing::analyze(
        mesh, velocity_fe, pressure_fe, dfg_velocity_dofh, dfg_pressure_dofh,
        velocity, pressure, nsfem::postprocessing::viscosity);

    const DFGErrors& abs_error =
        nsfem::postprocessing::get_abs_dfg_errors(result);

    temporal_results.push_back(result);
    temporal_errors.push_back(abs_error);
  }

  //   Calculate the observed convergence orders between time steps
  for (std::size_t i = 0; i + 2 < temporal_results.size(); ++i) {
    const DFGResults& q0 = temporal_results.at(i);
    const DFGResults& q1 = temporal_results.at(i + 1);
    const DFGResults& q2 = temporal_results.at(i + 2);

    const double refinement_ratio = timesteps.at(i) / timesteps.at(i + 1);

    ObservedConvergence convergence;

    convergence.drag =
        std::log(std::abs(q0.drag_coefficient - q1.drag_coefficient) /
                 std::abs(q1.drag_coefficient - q2.drag_coefficient)) /
        std::log(refinement_ratio);

    convergence.lift =
        std::log(std::abs(q0.lift_coefficient - q1.lift_coefficient) /
                 std::abs(q1.lift_coefficient - q2.lift_coefficient)) /
        std::log(refinement_ratio);

    convergence.pressure_difference =
        std::log(std::abs(q0.pressure_difference - q1.pressure_difference) /
                 std::abs(q1.pressure_difference - q2.pressure_difference)) /
        std::log(refinement_ratio);

    temporal_convergences.push_back(convergence);
  }
}

void Convergence::print_results() const {
  if (spatial_results.size() > 0) {
    std::cout << "\n--- DFG Spatial Refinement Results ---\n";

    for (std::size_t i = 0; i < spatial_results.size(); i++) {
      const DFGResults& curr = spatial_results.at(i);

      std::cout << "\n Mesh size: " << mesh_sizes.at(i) << '\n';
      std::cout << "Drag C_d: " << curr.drag_coefficient << '\n';
      std::cout << "Lift C_l: " << curr.lift_coefficient << '\n';
      std::cout << "Pressure difference p_diff: " << curr.pressure_difference
                << '\n';
    }
  } else {
    std::cerr << "Did not find computed spatial results!" << '\n';
  }

  if (temporal_results.size() > 0) {
    std::cout << "\n--- DFG Temporal Refinement Results (against DFG "
                 "reference) ---\n";

    for (std::size_t i = 0; i < temporal_results.size(); i++) {
      const DFGResults& curr = temporal_results.at(i);

      std::cout << "\n Time step: " << timesteps.at(i) << '\n';
      std::cout << "Drag C_d: " << curr.drag_coefficient << '\n';
      std::cout << "Lift C_l: " << curr.lift_coefficient << '\n';
      std::cout << "Pressure difference p_diff: " << curr.pressure_difference
                << '\n';
    }
  } else {
    std::cerr << "Did not find computed temporal results!" << '\n';
  }
}

void Convergence::print_errors() const {
  if (spatial_errors.size() > 0) {
    std::cout << "\n--- DFG Spatial Refinement Errors ---\n";

    for (std::size_t i = 0; i < spatial_errors.size(); i++) {
      const DFGErrors& curr = spatial_errors.at(i);

      std::cout << "\n Mesh size: " << mesh_sizes.at(i) << '\n';
      std::cout << "Drag C_d abs error: " << curr.drag_abs_err << '\n';
      std::cout << "Lift C_l abs error: " << curr.lift_abs_err << '\n';
      std::cout << "Pressure difference p_diff abs error: "
                << curr.pressure_difference_abs_err << '\n';
    }
  } else {
    std::cerr << "Did not find computed spatial errors!" << '\n';
  }

  if (temporal_errors.size() > 0) {
    std::cout << "\n--- DFG Temporal Refinement Errors ---\n";

    for (std::size_t i = 0; i < temporal_errors.size(); i++) {
      const DFGErrors& curr = temporal_errors.at(i);

      std::cout << "\n Time step: " << timesteps.at(i) << '\n';
      std::cout << "Drag C_d abs error: " << curr.drag_abs_err << '\n';
      std::cout << "Lift C_l abs error: " << curr.lift_abs_err << '\n';
      std::cout << "Pressure difference p_diff abs error: "
                << curr.pressure_difference_abs_err << '\n';
    }
  } else {
    std::cerr << "Did not find computed temporal errors!" << '\n';
  }
}

void Convergence::print_convergences() const {
  if (spatial_convergences.size() > 0) {
    std::cout << "\n--- Observed Spatial Convergence rates ---\n";

    for (std::size_t i = 1; i < spatial_convergences.size(); i++) {
      const ObservedConvergence& curr = spatial_convergences.at(i - 1);

      std::cout << "\n Refinement: " << mesh_sizes.at(i) << " -> "
                << mesh_sizes.at(i + 1) << '\n';

      std::cout << "Drag C_d: " << curr.drag << '\n';
      std::cout << "Lift C_l: " << curr.lift << '\n';
      std::cout << "Pressure difference p_diff: " << curr.pressure_difference
                << '\n';
    }
  } else {
    std::cerr << "Did not find computed spatial convergence rates!" << '\n';
  }

  if (temporal_convergences.size() > 0) {
    std::cout << "\n--- Observed Temporal Convergence rates ---\n";

    for (std::size_t i = 0; i < temporal_convergences.size(); i++) {
      const ObservedConvergence& curr = temporal_convergences.at(i - 1);

      std::cout << "\n Timesteps: " << timesteps.at(i) << " -> "
                << timesteps.at(i + 1) << " -> " << timesteps.at(i + 2) << '\n';

      std::cout << "Drag C_d: " << curr.drag << '\n';
      std::cout << "Lift C_l: " << curr.lift << '\n';
      std::cout << "Pressure difference p_diff: " << curr.pressure_difference
                << '\n';
    }
  } else {
    std::cerr << "Did not find computed temporal convergence rates!" << '\n';
  }
}

double element_l2_err_sq(const std::size_t element_id,
                         const Mesh& mesh,
                         const Element& element,
                         const FE& fe,
                         const DOFHandler& dofh,
                         const VectorXd& fem_sol,
                         STFunction exact_sol,
                         const double t) {
  if (!is_triangle_type(element.type)) {
    throw std::invalid_argument(
        "L2 error integration requires a triangular element.");
  }

  const std::vector<Node>& element_nodes = get_element_nodes(element, mesh);

  const auto geometry_fe = FE::build_geo_type(element.type);
  const FEMap2D mapping(element, element_nodes, *geometry_fe);

  const std::size_t n = fe.get_ndofs();

  const auto element_dofs = dofh.get_global_dofs(element_id);

  if (element_dofs.size() != n) {
    throw std::runtime_error(
        "Local DOF count does not match the solution Finite Element.");
  }

  VectorXd u_local(static_cast<Eigen::Index>(n));

  for (std::size_t i = 0; i < n; i++) {
    u_local(static_cast<Eigen::Index>(i)) =
        fem_sol(static_cast<Eigen::Index>(element_dofs.at(i)));
  }

  const auto quad_basis = fe.bfs_at_quad(quad_nodes);

  double element_l2err_sq = 0.0;

  for (std::size_t q = 0; q < quad_nodes.size(); q++) {
    const RefNode& pt = quad_nodes.at(q);

    const auto phys_point = mapping.physical_point(pt);
    const double detJ = std::abs(mapping.det_jacobian(pt));

    const double u_exact = exact_sol(phys_point.x, phys_point.y, t);

    double u_h = 0.0;

    for (std::size_t i = 0; i < n; i++) {
      const double phi = quad_basis.at(i).at(q);

      u_h += u_local(static_cast<Eigen::Index>(i)) * phi;
    }

    const double error = u_exact - u_h;

    element_l2err_sq += detJ * quad_weights.at(q) * error * error;
  }

  return element_l2err_sq;
}

double element_l2_err_sq(const std::size_t element_id,
                         const Mesh& mesh,
                         const Element& element,
                         const FE& fe,
                         const DOFHandler& dofh,
                         const VectorXd& fem_sol,
                         VecFunction exact_sol,
                         const double t) {
  if (!is_triangle_type(element.type)) {
    throw std::invalid_argument(
        "L2 error integration requires a triangular element.");
  }

  const std::vector<Node>& element_nodes = get_element_nodes(element, mesh);

  const auto geometry_fe = FE::build_geo_type(element.type);
  const FEMap2D mapping(element, element_nodes, *geometry_fe);

  const std::size_t n = fe.get_ndofs();
  const std::size_t N = 2 * n;
  const std::size_t global_n = dofh.get_global_ndofs();

  const auto element_dofs = dofh.get_global_dofs(element_id);

  if (element_dofs.size() != n) {
    throw std::runtime_error(
        "Local DOF count does not match the solution Finite Element.");
  }

  VectorXd u_local(static_cast<Eigen::Index>(N));

  for (std::size_t i = 0; i < n; i++) {
    // x component
    u_local(static_cast<Eigen::Index>(i)) =
        fem_sol(static_cast<Eigen::Index>(element_dofs.at(i)));

    // y component
    u_local(static_cast<Eigen::Index>(i + n)) =
        fem_sol(static_cast<Eigen::Index>(element_dofs.at(i) + global_n));
  }

  const auto quad_basis = fe.bfs_at_quad(quad_nodes);

  double element_l2err_sq = 0.0;

  for (std::size_t q = 0; q < quad_nodes.size(); q++) {
    const RefNode& pt = quad_nodes.at(q);

    const auto phys_point = mapping.physical_point(pt);
    const double detJ = std::abs(mapping.det_jacobian(pt));

    const auto u_exact = exact_sol(phys_point.x, phys_point.y, t);

    double u_h_x = 0.0;
    double u_h_y = 0.0;

    for (std::size_t i = 0; i < n; i++) {
      const double phi = quad_basis.at(i).at(q);

      u_h_x += u_local(static_cast<Eigen::Index>(i)) * phi;
      u_h_y += u_local(static_cast<Eigen::Index>(i + n)) * phi;
    }

    const double error_x = u_exact.x() - u_h_x;
    const double error_y = u_exact.y() - u_h_y;

    element_l2err_sq +=
        detJ * quad_weights.at(q) * (error_x * error_x + error_y * error_y);
  }

  return element_l2err_sq;
}

double global_l2_err(const Mesh& mesh,
                     const FE& fe,
                     const DOFHandler& dofh,
                     const VectorXd& fem_sol,
                     STFunction exact_sol,
                     const double t) {
  double l2_error_sq = 0.0;

  if (fem_sol.size() != dofh.get_global_ndofs()) {
    throw std::invalid_argument(
        "FEM solution vector size does not equal global DOF count [SCALAR "
        "FUNCTION CASE]");
  }

  for (std::size_t e = 0; e < mesh.elements.size(); e++) {
    const Element& el = mesh.elements.at(e);

    if (!is_triangle_type(el.type))
      continue;

    l2_error_sq +=
        element_l2_err_sq(e, mesh, el, fe, dofh, fem_sol, exact_sol, t);
  }

  return std::sqrt(l2_error_sq);
}

double global_l2_err(const Mesh& mesh,
                     const FE& fe,
                     const DOFHandler& dofh,
                     const VectorXd& fem_sol,
                     VecFunction exact_sol,
                     const double t) {
  double l2_error_sq = 0.0;

  if (fem_sol.size() != dofh.get_global_ndofs() * 2) {
    throw std::invalid_argument(
        "FEM solution vector size does not equal global DOF count [VECTOR "
        "FUNCTION CASE]");
  }

  for (std::size_t e = 0; e < mesh.elements.size(); e++) {
    const Element& el = mesh.elements.at(e);

    if (!is_triangle_type(el.type))
      continue;

    l2_error_sq +=
        element_l2_err_sq(e, mesh, el, fe, dofh, fem_sol, exact_sol, t);
  }

  return std::sqrt(l2_error_sq);
}

const std::vector<double>& Convergence::get_mesh_sizes() const {
  return mesh_sizes;
}
const std::vector<std::string>& Convergence::get_mesh_filenames() const {
  return mesh_filenames;
}

/** STOKES
 * Analytical solution of -Δu + ∇p = f,  ∇·u = 0 (ν = 1)
 * u(.,.) = 0, dOmega (homogeneous Dirichlet BC)
 * ∫_Ω p dΩ = 0 (zero-mean pressure constraint)
 * domain is unit square [0,1] X [0,1]
 *
 * psi(x,y) = x^2(1-x)^2y^2(1-y)^2 (stream function)
 * a(s) := s^2(1-s)^2
 * u_x(x,y) = dPsi/dx = a(x)a'(y)
 * u_y(x,y) = -dPsi/dy = -a'(x)a(y)
 * p(x,y) = x
 *
 */
double a(double s) {
  return s * s * (1.0 - s) * (1.0 - s);
}

double da(double s) {
  return 2.0 * s - 6.0 * s * s + 4.0 * s * s * s;
}

double d2a(double s) {
  return 2.0 - 12.0 * s + 12.0 * s * s;
}

double d3a(double s) {
  return -12.0 + 24.0 * s;
}

Vector2d stokes_func(const double x, const double y, const double viscosity) {
  const double fx = -viscosity * (d2a(x) * da(y) + a(x) * d3a(y)) + 1.0;
  const double fy = viscosity * (d3a(x) * a(y) + da(x) * d2a(y));

  return Vector2d(fx, fy);
}

Vector2d stokes_dir_func(const double, const double, const double) {
  return Vector2d::Zero();
}

double stokes_ux_func(const double x, const double y, const double) {
  return a(x) * da(y);
}

double stokes_uy_func(const double x, const double y, const double) {
  return -da(x) * a(y);
}

double stokes_p_func(const double x, const double, const double) {
  return x;
}

/** NAVIER STOKES */

/**
 * u =
 * inflow function at the inlet
 * 0, everywhere else
 */
Vector2d ns_u_dir_func(const double x, const double y, const double t) {
  constexpr double tol = 1e-10;

  if (std::abs(x) < tol) {
    const double ux = 4.0 * nsfem::postprocessing::Umax * y *
                      (nsfem::postprocessing::H - y) /
                      (nsfem::postprocessing::H * nsfem::postprocessing::H);

    return Eigen::Vector2d(ux, 0.0);
  }

  return Eigen::Vector2d(0.0, 0.0);
}

double ns_p_dir_func(const double, const double, const double) {
  return 0.0;
}

/** POISSON
 * Analytical solution of -𝚫u = 2π^2*sin(πx)*sin(πy)
 * u = 0, boundary
 * domain is unit square [0,1] X [0,1]
 */

// Dirichlet Function
// ? params: x,y,t
double dir_func(const double, const double, const double) {
  return 0.0;
}

// RHS Function
// ? params: x,y,t
double func(const double x, const double y, const double) {
  return 2.0 * pi * pi * sin(pi * x) * sin(pi * y);
}

// Analytical Solution Function
// ? params: x,y,t
double sol_func(const double x, const double y, const double) {
  return sin(pi * x) * sin(pi * y);
}

VectorXd analytical_sol(const Mesh& mesh,
                        const FE& fe,
                        const DOFHandler& dofh,
                        STFunction exact_sol,
                        const double t) {
  const std::size_t global_ndofs = dofh.get_global_ndofs();

  const std::size_t n = fe.get_ndofs();

  const auto ref_nodes = fe.get_ref_nodes();

  if (ref_nodes.size() != n) {
    throw std::runtime_error(
        "Reference node count does not match the solution Finite Element DOF "
        "count.");
  }

  VectorXd vec = VectorXd::Zero(static_cast<Eigen::Index>(global_ndofs));

  for (std::size_t e = 0; e < mesh.elements.size(); e++) {
    const Element& element = mesh.elements.at(e);

    if (!is_triangle_type(element.type))
      continue;

    const auto element_nodes = get_element_nodes(element, mesh);

    const auto geometry_fe = FE::build_geo_type(element.type);

    const FEMap2D mapping(element, element_nodes, *geometry_fe);

    const auto element_dofs = dofh.get_global_dofs(e);

    if (element_dofs.size() != n) {
      throw std::runtime_error(
          "Local DOF count does not match the solution Finite Element DOF "
          "count.");
    }

    for (std::size_t i = 0; i < n; i++) {
      const auto phys_point = mapping.physical_point(ref_nodes.at(i));

      const double value = exact_sol(phys_point.x, phys_point.y, t);

      const std::size_t global_dof = element_dofs.at(i);

      vec(static_cast<Eigen::Index>(global_dof)) = value;
    }
  }

  return vec;
}

/** HEAT EQUATION
 * Analytical solution of du/dt​ − Δu = 0
 * u(x,y,0) = sin(πx) * sin(πy) (initial condition)
 * u(.,.,t) = 0, dOmega (homogeneous Dirichlet BC)
 * domain is unit square [0,1] X [0,1]
 */

// Dirichlet Function
// ? params: x,y,t
double h_dir_func(const double, const double, const double) {
  return 0.0;
}

// RHS Function
// ? params: x,y,t
double h_func(const double, const double, const double) {
  return 0.0;
}

// Analytical Solution Function
// ? params: x,y,t
double h_sol_func(const double x, const double y, const double t) {
  return sin(pi * x) * sin(pi * y) * exp(-2.0 * pi * pi * t);
}

// Initial Condition
// ? params: x,y,t
double h_initial_func(const double x, const double y, const double) {
  return sin(pi * x) * sin(pi * y);
}

}  // namespace nsfem::convergence
