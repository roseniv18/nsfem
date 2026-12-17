#ifndef ELEMENT_CACHE_H
#define ELEMENT_CACHE_H

#include <Eigen/Dense>
#include <vector>

#include "FEM/finite_element/dof_handler.h"
#include "FEM/finite_element/finite_element.h"
#include "FEM/mapping/fe_mapping.h"
#include "FEM/quadrature/quadrature.h"
#include "mesh/mesh.h"

namespace nsfem::assembly {

struct MappingData {
  double weight;
  std::vector<Eigen::Vector2d> phys_grads;
};

struct ElementData {
  std::vector<std::size_t> global_dofs;
  std::vector<MappingData> mapping_data;
};

// precompute basis function values
std::vector<std::vector<double>> precompute_basis(
    const nsfem::fem::FE& fe,
    const std::vector<RefNode>& quad_nodes);

// precompute element mapping data
std::vector<ElementData> precompute_mapping(
    const nsfem::mesh::Mesh& mesh,
    const nsfem::fem::FE& fe,
    const nsfem::fem::FE& fe_geo,
    const nsfem::fem::DOFHandler& dofh,
    const std::vector<RefNode>& quad_nodes,
    const std::vector<double>& quad_weights);
}  // namespace nsfem::assembly
#endif
