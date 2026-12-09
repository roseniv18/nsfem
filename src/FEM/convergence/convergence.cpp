#include "convergence.h"

namespace nsfem::convergence {
Convergence::Convergence()
    : mesh_sizes{h1, h2, h3, h4},
      mesh_filenames{h1_mesh_filename, h2_mesh_filename, h3_mesh_filename,
                     h4_mesh_filename} {
  const std::size_t n = mesh_sizes.size();
  results.reserve(n);
  errors.reserve(n);
  convergences.reserve(n - 1);

  const nsfem::fem::P2_FE velocity_fe;
  const nsfem::fem::P1_FE pressure_fe;
  const double T = 9.0;  // final time

  for (int i = 0; i < n; i++) {
    const double curr_step_size = mesh_sizes.at(i);
    const std::string& curr_mesh_filename = mesh_filenames.at(i);

    std::cout << "Computing results for mesh size " << curr_step_size << " ... "
              << '\n';

    Mesh mesh = nsfem::parser::read_mesh(curr_mesh_filename);

    //   timestep
    const double dt = nsfem::solvers::Chorin::find_max_cfl_timestep(
        mesh, nsfem::postprocessing::viscosity, nsfem::postprocessing::Umax,
        0.85);

    std::cout << "\n--- Mesh diagnostics ---\n";
    std::cout << "Filename: " << curr_mesh_filename << '\n';
    std::cout << "Number of nodes: " << mesh.nodes.size() << '\n';
    std::cout << "Number of elements: " << mesh.elements.size() << '\n';
    std::cout << "Approximate maximum timestep for CFL stability: " << dt
              << '\n';

    std::size_t n_triangles = 0;
    std::size_t n_boundary = 0;

    for (const auto& element : mesh.elements) {
      if (is_triangle_type(element.type))
        n_triangles++;

      if (is_line_type(element.type))
        n_boundary++;
    }

    std::cout << "Number of triangles: " << n_triangles << '\n';
    std::cout << "Number of boundary elements: " << n_boundary << '\n';

    nsfem::mesh::build_unique_edges_list(mesh);

    const DOFHandler dfg_velocity_dofh(mesh, velocity_fe);
    const DOFHandler dfg_pressure_dofh(mesh, pressure_fe);

    std::cout << "Velocity global DOFs: "
              << dfg_velocity_dofh.get_global_ndofs() << '\n';

    std::cout << "Pressure global DOFs: "
              << dfg_pressure_dofh.get_global_ndofs() << '\n';

    nsfem::solvers::Chorin chorin(
        mesh, velocity_fe, pressure_fe, dfg_velocity_dofh, dfg_pressure_dofh,
        dt, T, nsfem::convergence::ns_u_dir_func,
        nsfem::convergence::ns_p_dir_func, nsfem::postprocessing::viscosity);

    chorin.solve();

    const auto& velocity = chorin.get_velocity();
    const auto& pressure = chorin.get_pressure();

    const DFGResults& result = nsfem::postprocessing::analyze(
        mesh, velocity_fe, pressure_fe, dfg_velocity_dofh, dfg_pressure_dofh,
        velocity, pressure, nsfem::postprocessing::viscosity);

    const DFGErrors& error = nsfem::postprocessing::get_dfg_errors(result);

    results.push_back(result);
    errors.push_back(error);
  }

  //   Calculate the observed convergence orders between mesh resolutions
  for (int i = 1; i < n; i++) {
    const DFGErrors& curr = errors.at(i);
    const DFGErrors& prev = errors.at(i - 1);

    const double h_coarse = mesh_sizes.at(i - 1);
    const double h_fine = mesh_sizes.at(i);

    const double refinement_ratio = h_coarse / h_fine;

    ObservedConvergence convergence;

    convergence.drag =
        std::log(prev.drag_relative_err / curr.drag_relative_err) /
        std::log(refinement_ratio);

    convergence.lift =
        std::log(prev.lift_relative_err / curr.lift_relative_err) /
        std::log(refinement_ratio);

    convergence.pressure_difference =
        std::log(prev.pressure_difference_relative_err /
                 curr.pressure_difference_relative_err) /
        std::log(refinement_ratio);

    convergences.push_back(convergence);
  }
}

const std::vector<DFGResults> Convergence::get_results() const {
  return results;
}

const std::vector<DFGErrors> Convergence::get_errors() const {
  return errors;
}

const std::vector<ObservedConvergence> Convergence::get_convergences() const {
  return convergences;
}

void Convergence::print_results() {
  if (results.size() == 0)
    throw std::runtime_error("Did not find computed results! ");

  std::cout << "\n--- DFG Results ---\n";

  for (std::size_t i = 0; i < mesh_sizes.size(); i++) {
    const DFGResults& curr = results.at(i);

    std::cout << "\n Mesh size: " << mesh_sizes.at(i) << '\n';
    std::cout << "Drag C_d: " << curr.drag_coefficient << '\n';
    std::cout << "Lift C_l: " << curr.lift_coefficient << '\n';
    std::cout << "Pressure difference p_diff: " << curr.pressure_difference
              << '\n';
  }
}

void Convergence::print_errors() {
  if (errors.size() == 0)
    throw std::runtime_error("Did not find computed errors! ");

  std::cout << "\n--- DFG Errors ---\n";

  for (std::size_t i = 0; i < mesh_sizes.size(); i++) {
    const DFGErrors& curr = errors.at(i);

    std::cout << "\n Mesh size: " << mesh_sizes.at(i) << '\n';
    std::cout << "Drag C_d relative error: " << curr.drag_relative_err << '\n';
    std::cout << "Lift C_l relative error: " << curr.lift_relative_err << '\n';
    std::cout << "Pressure difference p_diff relative error: "
              << curr.pressure_difference_relative_err << '\n';
  }
}

void Convergence::print_convergences() {
  if (convergences.size() == 0)
    throw std::runtime_error("Did not find computed convergence rates! ");

  std::cout << "\n--- Observed Convergence rates ---\n";

  for (std::size_t i = 1; i < mesh_sizes.size(); i++) {
    const ObservedConvergence& curr = convergences.at(i - 1);

    std::cout << "\n Refinement: " << mesh_sizes.at(i - 1) << " -> "
              << mesh_sizes.at(i) << '\n';
    std::cout << "Drag C_d: " << curr.drag << '\n';
    std::cout << "Lift C_l: " << curr.lift << '\n';
    std::cout << "Pressure difference p_diff: " << curr.pressure_difference
              << '\n';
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

  const auto element_dofs = dofh.get_element_dof_indices(element_id);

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

  const auto element_dofs = dofh.get_element_dof_indices(element_id);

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

    const auto element_dofs = dofh.get_element_dof_indices(e);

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
