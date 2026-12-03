#include "assemble.h"

namespace nsfem::assembly {

VectorXd gen_local_stokes_forcing_vector(const FEMap2D& mapping,
                                         const FE& velocity_fe,
                                         const StokesFunction& forcing,
                                         const double viscosity) {
  const int velocity_ndofs = velocity_fe.get_ndofs();

  VectorXd F = VectorXd::Zero(2 * velocity_ndofs);

  for (std::size_t q = 0; q < quad_nodes.size(); q++) {
    const RefNode& pt = quad_nodes.at(q);

    const double weight = quad_weights.at(q);

    const auto bfs = velocity_fe.evaluate_bfs(pt);

    const auto detJ = mapping.det_jacobian(pt);
    const PhysNode phys_point = mapping.physical_point(pt);

    const Eigen::Vector2d f = forcing(phys_point.x, phys_point.y, viscosity);

    for (int i = 0; i < velocity_ndofs; i++) {
      F(i) += weight * std::abs(detJ) * bfs.at(i) * f.x();
      F(velocity_ndofs + i) += weight * std::abs(detJ) * bfs.at(i) * f.y();
    }
  }

  return F;
}

SparseMatrix asm_stokes_matrix(const Mesh& mesh,
                               const FE& velocity_fe,
                               const FE& pressure_fe,
                               const DOFHandler& velocity_dofh,
                               const DOFHandler& pressure_dofh,
                               const double viscosity) {
  const std::size_t global_vel_ndofs = velocity_dofh.get_global_ndofs();
  const std::size_t global_pres_ndofs = pressure_dofh.get_global_ndofs();
  const int n_vel = velocity_fe.get_ndofs();
  const int local_vel_ndofs = 2 * n_vel;
  const int local_pres_ndofs = pressure_fe.get_ndofs();

  const std::size_t global_ndofs = 2 * global_vel_ndofs + global_pres_ndofs;

  //   Global ordering follows component-major layout: [ux, uy, p]
  const Eigen::Index velocity_offset =
      static_cast<Eigen::Index>(global_vel_ndofs);

  const Eigen::Index pressure_offset = 2 * velocity_offset;

  std::vector<Eigen::Triplet<double>> triplets;

  const std::size_t entries_per_element =
      static_cast<std::size_t>(local_vel_ndofs) * local_vel_ndofs +
      2 * static_cast<std::size_t>(local_vel_ndofs) * local_pres_ndofs;

  triplets.reserve(mesh.elements.size() * entries_per_element);

  /* Determine the geometric element's type from the mesh elements. This assumes
  that:
  - All computational triangular elements are the same type ( for example
  Triangle3)
  */
  nsfem::mesh::ElementType el_type{};

  for (std::size_t e = 0; e < mesh.elements.size(); e++) {
    const Element& element = mesh.elements.at(e);

    if (is_triangle_type(element.type)) {
      el_type = element.type;
      break;
    }
  }

  const auto fe_geo = FE::build_geo_type(el_type);

  for (std::size_t e = 0; e < mesh.elements.size(); e++) {
    const Element& element = mesh.elements.at(e);

    if (!is_triangle_type(element.type))
      continue;

    const auto el_nodes = get_element_nodes(element, mesh);

    const auto el_vel_dofs = velocity_dofh.get_element_dof_indices(e);

    const auto el_pres_dofs = pressure_dofh.get_element_dof_indices(e);

    const FEMap2D mapping(element, el_nodes, *fe_geo);

    // local velocity stiffness matrix
    const MatrixXd K =
        gen_local_velocity_stiffness_matr(mapping, velocity_fe, viscosity);

    // local velocity-pressure coupling matrix
    const MatrixXd B =
        gen_local_velocity_pressure_matr(mapping, velocity_fe, pressure_fe);

    // precompute global DOF mapping for this element
    std::vector<Eigen::Index> vel_global_dofs;
    vel_global_dofs.reserve(local_vel_ndofs);

    for (int i = 0; i < local_vel_ndofs; i++) {
      const Eigen::Index global_dof = static_cast<Eigen::Index>(
          component_major_global_dof(i, n_vel, global_vel_ndofs, el_vel_dofs));

      vel_global_dofs.push_back(global_dof);
    }

    // Assemble velocity stiffness block
    for (int i = 0; i < local_vel_ndofs; i++) {
      const Eigen::Index I = vel_global_dofs.at(i);

      for (int j = 0; j < local_vel_ndofs; j++) {
        const double value = K(i, j);

        if (value == 0.0)
          continue;

        const Eigen::Index J = vel_global_dofs.at(j);

        triplets.emplace_back(I, J, value);
      }
    }

    // Assemble pressure-velocity coupling block
    for (int i = 0; i < local_vel_ndofs; i++) {
      const Eigen::Index I = vel_global_dofs.at(i);

      for (int j = 0; j < local_pres_ndofs; j++) {
        const double value = -B(i, j);

        if (value == 0.0)
          continue;

        const Eigen::Index J =
            pressure_offset + static_cast<Eigen::Index>(el_pres_dofs.at(j));

        triplets.emplace_back(I, J, value);
        triplets.emplace_back(J, I, value);
      }
    }
  }

  SparseMatrix A(global_ndofs, global_ndofs);

  A.setFromTriplets(triplets.begin(), triplets.end());

  A.makeCompressed();

  return A;
}

VectorXd asm_stokes_rhs(const Mesh& mesh,
                        const FE& velocity_fe,
                        const DOFHandler& velocity_dofh,
                        const DOFHandler& pressure_dofh,
                        StokesFunction stokes_f_func,
                        const double viscosity) {
  const std::size_t global_vel_ndofs = velocity_dofh.get_global_ndofs();
  const std::size_t pressure_ndofs = pressure_dofh.get_global_ndofs();
  const int n_vel = velocity_fe.get_ndofs();
  const int local_vel_ndofs = 2 * n_vel;
  const std::size_t global_ndofs = 2 * global_vel_ndofs + pressure_ndofs;

  VectorXd rhs = VectorXd::Zero(global_ndofs);

  /* Determine the geometric element's type from the mesh elements. This assumes
  that:
  - All computational triangular elements are the same type ( for example
  Triangle3)
  */
  nsfem::mesh::ElementType el_type{};

  for (std::size_t e = 0; e < mesh.elements.size(); e++) {
    const Element& element = mesh.elements.at(e);

    if (is_triangle_type(element.type)) {
      el_type = element.type;
      break;
    }
  }

  const auto fe_geo = FE::build_geo_type(el_type);

  for (std::size_t e = 0; e < mesh.elements.size(); e++) {
    const Element& element = mesh.elements.at(e);

    if (!is_triangle_type(element.type))
      continue;

    const auto el_nodes = get_element_nodes(element, mesh);

    const auto el_vel_dofs = velocity_dofh.get_element_dof_indices(e);

    const auto el_pres_dofs = pressure_dofh.get_element_dof_indices(e);

    const FEMap2D mapping(element, el_nodes, *fe_geo);

    // local forcing vector
    const VectorXd F = gen_local_stokes_forcing_vector(
        mapping, velocity_fe, stokes_f_func, viscosity);

    // precompute global DOF mapping for this element
    std::vector<Eigen::Index> vel_global_dofs;
    vel_global_dofs.reserve(local_vel_ndofs);

    for (int i = 0; i < local_vel_ndofs; i++) {
      const Eigen::Index global_dof = static_cast<Eigen::Index>(
          component_major_global_dof(i, n_vel, global_vel_ndofs, el_vel_dofs));

      vel_global_dofs.push_back(global_dof);
    }

    // Assemble global forcing vector
    for (int i = 0; i < local_vel_ndofs; i++) {
      const Eigen::Index I = vel_global_dofs.at(i);

      rhs(I) += F(i);

      //   pressure part is 0
    }
  }

  return rhs;
}

}  // namespace nsfem::assembly
