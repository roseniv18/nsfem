#include "FEM/postprocessing/postprocessing.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace nsfem::postprocessing {

double compute_pressure_difference(const Mesh& mesh,
                                   const DOFHandler& pressure_dofh,
                                   const Eigen::VectorXd& p) {
  const double p_front = value_at_vertex(mesh, pressure_dofh, p, 0.15, 0.20);

  const double p_rear = value_at_vertex(mesh, pressure_dofh, p, 0.25, 0.20);

  const double pressure_difference = p_front - p_rear;

  //   std::cout << "\n--- DFG pressure difference ---\n";
  //   std::cout << "Front pressure: " << p_front << '\n';
  //   std::cout << "Rear pressure: " << p_rear << '\n';
  //   std::cout << "Pressure difference: " << pressure_difference << '\n';

  return pressure_difference;
}

Eigen::Vector2d compute_cylinder_forces(const Mesh& mesh,
                                        const FE& velocity_fe,
                                        const FE& pressure_fe,
                                        const DOFHandler& velocity_dofh,
                                        const DOFHandler& pressure_dofh,
                                        const Eigen::VectorXd& u,
                                        const Eigen::VectorXd& p,
                                        double viscosity) {
  const std::size_t nv = velocity_dofh.get_global_ndofs();
  const std::size_t np = pressure_dofh.get_global_ndofs();

  // Validate solution vector sizes.
  if (u.size() != static_cast<Eigen::Index>(2 * nv))
    throw std::invalid_argument("Invalid velocity vector size.");

  if (p.size() != static_cast<Eigen::Index>(np))
    throw std::invalid_argument("Invalid pressure vector size.");

  if (!std::isfinite(viscosity) || viscosity <= 0.0)
    throw std::invalid_argument("Viscosity must be positive.");

  Eigen::Vector2d force = Eigen::Vector2d::Zero();

  // Four-point Gauss-Legendre quadrature on [-1, 1].
  constexpr std::array<double, 4> quad_points = {
      -0.8611363115940525752, -0.3399810435848562648, 0.3399810435848562648,
      0.8611363115940525752};

  constexpr std::array<double, 4> quad_weights = {
      0.3478548451374538574, 0.6521451548625461426, 0.6521451548625461426,
      0.3478548451374538574};

  std::size_t integrated_edges = 0;

  // Iterate over boundary elements.
  for (std::size_t e = 0; e < mesh.elements.size(); e++) {
    const Element& boundary = mesh.elements.at(e);

    if (!is_line_type(boundary.type))
      continue;

    if (!belongs_to_physical_group(mesh, boundary, "Cylinder"))
      continue;

    // Only Line2 and Line3 are currently supported.
    if (boundary.type != ElementType::Line2 &&
        boundary.type != ElementType::Line3) {
      throw std::runtime_error("Unsupported cylinder boundary element type.");
    }

    // A boundary line must have exactly one associated mesh edge.
    if (boundary.edge_ids.size() != 1)
      throw std::runtime_error(
          "Unexpected number of edge IDs in cylinder boundary element.");

    // Line2: two endpoints.
    // Line3: two endpoints followed by the midpoint.
    const std::size_t expected_boundary_nodes =
        boundary.type == ElementType::Line2 ? 2 : 3;

    if (boundary.node_ids.size() != expected_boundary_nodes)
      throw std::runtime_error(
          "Unexpected number of nodes in cylinder boundary element.");

    const std::size_t edge_id = boundary.edge_ids.at(0);

    // -------------------------------------------------------------
    // Find the triangle adjacent to the boundary edge.
    // -------------------------------------------------------------

    const Element* triangle = nullptr;
    std::size_t triangle_id = 0;

    for (std::size_t t = 0; t < mesh.elements.size(); t++) {
      const Element& candidate = mesh.elements.at(t);

      if (!is_triangle_type(candidate.type))
        continue;

      const auto it = std::find(candidate.edge_ids.begin(),
                                candidate.edge_ids.end(), edge_id);

      if (it == candidate.edge_ids.end())
        continue;

      if (triangle != nullptr)
        throw std::runtime_error(
            "Multiple triangles found adjacent to cylinder boundary edge.");

      triangle = &candidate;
      triangle_id = t;
    }

    if (triangle == nullptr)
      throw std::runtime_error("No triangle found adjacent to cylinder edge.");

    // -------------------------------------------------------------
    // Validate supported boundary/triangle geometry combinations.
    // -------------------------------------------------------------

    const bool linear_pair = boundary.type == ElementType::Line2 &&
                             triangle->type == ElementType::Triangle3;

    const bool quadratic_pair = boundary.type == ElementType::Line3 &&
                                triangle->type == ElementType::Triangle6;

    if (!linear_pair && !quadratic_pair) {
      throw std::runtime_error(
          "Unsupported boundary/triangle geometry combination.");
    }

    // -------------------------------------------------------------
    // Construct the mapping for the adjacent triangle.
    // -------------------------------------------------------------

    const auto geometry_fe = FE::build_geo_type(triangle->type);

    auto triangle_nodes = nsfem::mesh::get_element_nodes(*triangle, mesh);

    const mapping::FEMap2D mapping(*triangle, triangle_nodes, *geometry_fe);

    const auto& ref_nodes = geometry_fe->get_ref_nodes();

    const std::size_t expected_triangle_nodes =
        triangle->type == ElementType::Triangle3 ? 3 : 6;

    if (triangle->node_ids.size() != expected_triangle_nodes ||
        ref_nodes.size() != expected_triangle_nodes) {
      throw std::runtime_error(
          "Unexpected number of nodes in triangle geometry.");
    }

    // -------------------------------------------------------------
    // Obtain local-to-global DOF mappings.
    // -------------------------------------------------------------

    const auto& velocity_dofs =
        velocity_dofh.get_element_dof_indices(triangle_id);

    const auto& pressure_dofs =
        pressure_dofh.get_element_dof_indices(triangle_id);

    // -------------------------------------------------------------
    // Find the reference coordinates of the boundary endpoints.
    // -------------------------------------------------------------

    const auto local_vertex_index = [&](std::size_t node_id) -> std::size_t {
      // Triangle vertices occupy local positions 0, 1, 2.
      for (std::size_t a = 0; a < 3; a++) {
        if (triangle->node_ids.at(a) == node_id)
          return a;
      }

      throw std::runtime_error(
          "Boundary endpoint not found in adjacent triangle.");
    };

    const std::size_t local_a = local_vertex_index(boundary.node_ids.at(0));

    const std::size_t local_b = local_vertex_index(boundary.node_ids.at(1));

    if (local_a == local_b)
      throw std::runtime_error(
          "Invalid boundary edge: identical endpoint nodes.");

    const RefNode& ref_a = ref_nodes.at(local_a);
    const RefNode& ref_b = ref_nodes.at(local_b);

    const Eigen::Vector2d ref_a_vec(ref_a.xi, ref_a.eta);
    const Eigen::Vector2d ref_b_vec(ref_b.xi, ref_b.eta);

    // -------------------------------------------------------------
    // Validate the quadratic boundary midpoint.
    // -------------------------------------------------------------

    if (quadratic_pair) {
      const std::size_t global_mid = boundary.node_ids.at(2);

      bool midpoint_found = false;

      // Triangle6 local ordering:
      // 0, 1, 2: vertices
      // 3, 4, 5: midside nodes
      for (std::size_t a = 3; a < 6; a++) {
        if (triangle->node_ids.at(a) == global_mid) {
          midpoint_found = true;

          const RefNode& ref_mid = ref_nodes.at(a);

          const Eigen::Vector2d ref_mid_vec(ref_mid.xi, ref_mid.eta);

          // In the reference triangle, the midside node
          // must lie halfway between the edge endpoints.
          const Eigen::Vector2d expected_mid = 0.5 * (ref_a_vec + ref_b_vec);

          if ((ref_mid_vec - expected_mid).norm() > 1e-12) {
            throw std::runtime_error(
                "Triangle6 midside node does not belong "
                "to the selected reference edge.");
          }

          break;
        }
      }

      if (!midpoint_found) {
        throw std::runtime_error(
            "Line3 midpoint does not match an adjacent "
            "Triangle6 midside node.");
      }
    }

    // -------------------------------------------------------------
    // Reference edge parameterization.
    //
    // Both linear and quadratic isoparametric triangles use a
    // straight reference edge. The Triangle6 mapping introduces
    // the curvature in physical space.
    // -------------------------------------------------------------

    const Eigen::Vector2d ref_tangent = 0.5 * (ref_b_vec - ref_a_vec);

    // -------------------------------------------------------------
    // Calculate an interior point for normal orientation.
    //
    // Map the reference triangle centroid to physical space.
    // -------------------------------------------------------------

    RefNode ref_center;

    ref_center.xi =
        (ref_nodes.at(0).xi + ref_nodes.at(1).xi + ref_nodes.at(2).xi) / 3.0;

    ref_center.eta =
        (ref_nodes.at(0).eta + ref_nodes.at(1).eta + ref_nodes.at(2).eta) / 3.0;

    const auto phys_center = mapping.physical_point(ref_center);

    const Eigen::Vector2d interior_point(phys_center.x, phys_center.y);

    // -------------------------------------------------------------
    // Integrate stress traction over the boundary edge.
    // -------------------------------------------------------------

    for (std::size_t q = 0; q < quad_points.size(); q++) {
      const double xi = quad_points.at(q);
      const double weight = quad_weights.at(q);

      // Map the quadrature coordinate from [-1, 1] to [0, 1].
      const double s = 0.5 * (xi + 1.0);

      // Reference point on the edge.
      RefNode ref_q;

      ref_q.xi = (1.0 - s) * ref_a.xi + s * ref_b.xi;

      ref_q.eta = (1.0 - s) * ref_a.eta + s * ref_b.eta;

      // Physical quadrature point.
      const auto phys_q = mapping.physical_point(ref_q);

      const Eigen::Vector2d x_q(phys_q.x, phys_q.y);

      // Physical tangent, including the geometry mapping.
      const Eigen::Vector2d tangent = mapping.jacobian(ref_q) * ref_tangent;

      const double tangent_norm = tangent.norm();

      if (!std::isfinite(tangent_norm) || tangent_norm < 1e-14) {
        throw std::runtime_error("Degenerate cylinder boundary edge.");
      }

      // -----------------------------------------------------
      // Determine the normal pointing from the cylinder
      // towards the fluid.
      // -----------------------------------------------------

      Eigen::Vector2d n(tangent.y(), -tangent.x());

      n /= tangent_norm;

      if (n.dot(interior_point - x_q) < 0.0)
        n = -n;

      // -----------------------------------------------------
      // Evaluate velocity basis gradients.
      // -----------------------------------------------------

      const auto phys_grads = mapping.gen_local_phys_grads(velocity_fe, ref_q);

      if (phys_grads.size() != velocity_dofs.size())
        throw std::runtime_error(
            "Velocity basis gradients and DOF mapping "
            "have incompatible sizes.");

      Eigen::Vector2d grad_ux = Eigen::Vector2d::Zero();

      Eigen::Vector2d grad_uy = Eigen::Vector2d::Zero();

      // Velocity vector uses component-major ordering:
      //
      // u = [u_x(0), ..., u_x(nv-1),
      //      u_y(0), ..., u_y(nv-1)].

      for (std::size_t j = 0; j < velocity_dofs.size(); j++) {
        const std::size_t dof = velocity_dofs.at(j);

        if (dof >= nv)
          throw std::runtime_error("Invalid velocity DOF index.");

        const Eigen::Index index = static_cast<Eigen::Index>(dof);

        grad_ux += u(index) * phys_grads.at(j);

        grad_uy += u(static_cast<Eigen::Index>(nv) + index) * phys_grads.at(j);
      }

      // -----------------------------------------------------
      // Evaluate pressure at the quadrature point.
      // -----------------------------------------------------

      const auto pressure_bfs = pressure_fe.evaluate_bfs(ref_q);

      if (pressure_bfs.size() != pressure_dofs.size())
        throw std::runtime_error(
            "Pressure basis functions and DOF mapping "
            "have incompatible sizes.");

      double pressure_q = 0.0;

      for (std::size_t j = 0; j < pressure_dofs.size(); j++) {
        const std::size_t dof = pressure_dofs.at(j);

        if (dof >= np)
          throw std::runtime_error("Invalid pressure DOF index.");

        pressure_q += pressure_bfs.at(j) * p(static_cast<Eigen::Index>(dof));
      }

      // -----------------------------------------------------
      // Calculate traction:
      //
      // sigma = nu * grad(u) - p * I
      //
      // traction = sigma * n
      // -----------------------------------------------------

      Eigen::Vector2d traction;

      traction.x() = viscosity * grad_ux.dot(n) - pressure_q * n.x();

      traction.y() = viscosity * grad_uy.dot(n) - pressure_q * n.y();

      // -----------------------------------------------------
      // Boundary integration:
      //
      // ds = |dx/dxi| dxi
      // -----------------------------------------------------

      force += weight * tangent_norm * traction;
    }

    integrated_edges++;
  }

  if (integrated_edges == 0)
    throw std::runtime_error("No cylinder boundary edges were found.");

  return force;
}

DFGResults analyze(const Mesh& mesh,
                   const FE& velocity_fe,
                   const FE& pressure_fe,
                   const DOFHandler& velocity_dofh,
                   const DOFHandler& pressure_dofh,
                   const VectorXd& chorin_u,
                   const VectorXd& chorin_p,
                   const double viscosity) {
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

  const Eigen::Vector2d forces =
      compute_cylinder_forces(mesh, velocity_fe, pressure_fe, velocity_dofh,
                              pressure_dofh, chorin_u, chorin_p, viscosity);

  const double pressure_difference =
      compute_pressure_difference(mesh, pressure_dofh, chorin_p);

  const double drag_coefficient = factor * forces.x();
  const double lift_coefficient = factor * forces.y();

  std::cout << "\n--- Cylinder forces ---\n";
  std::cout << "Drag force: " << forces.x() << '\n';
  std::cout << "Lift force: " << forces.y() << '\n';
  std::cout << "Drag coefficient: " << drag_coefficient << '\n';
  std::cout << "Lift coefficient: " << lift_coefficient << '\n';

  DFGResults results;

  results.drag_force = forces.x();
  results.lift_force = forces.y();

  results.drag_coefficient = factor * forces.x();
  results.lift_coefficient = factor * forces.y();

  results.pressure_difference = pressure_difference;

  return results;
}

DFGErrors get_dfg_errors(const DFGResults& results) {
  DFGErrors errors;

  errors.drag_relative_err =
      std::abs(results.drag_coefficient - ref_drag_coefficient) /
      std::abs(ref_drag_coefficient);

  errors.lift_relative_err =
      std::abs(results.lift_coefficient - ref_lift_coefficient) /
      std::abs(ref_lift_coefficient);

  errors.pressure_difference_relative_err =
      std::abs(results.pressure_difference - ref_pressure_difference) /
      std::abs(ref_pressure_difference);

  std::cout << "\n--- Relative errors ---\n";
  std::cout << "Drag coefficient err: " << errors.drag_relative_err << '\n';
  std::cout << "Lift coefficient err: " << errors.lift_relative_err << '\n';
  std::cout << "Pressure difference err: "
            << errors.pressure_difference_relative_err << '\n';

  return errors;
}

}  // namespace nsfem::postprocessing
