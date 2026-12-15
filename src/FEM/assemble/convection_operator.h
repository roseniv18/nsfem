#ifndef CONVECTION_OPERATOR_H
#define CONVECTION_OPERATOR_H

#include <Eigen/Dense>

#include <omp.h>

#include <vector>

#include "FEM/finite_element/dof_handler.h"
#include "FEM/finite_element/finite_element.h"
#include "FEM/mapping/fe_mapping.h"
#include "mesh/mesh.h"

using namespace nsfem::mesh;
using namespace nsfem::fem;
using namespace nsfem::mapping;
using Eigen::VectorXd;

struct MappingData {
  double weight;
  std::vector<Vector2d> phys_grads;
};

struct ElementData {
  std::vector<std::size_t> global_dofs;
  std::vector<MappingData> mapping_data;
};

class ConvectionOperator {
 public:
  ConvectionOperator(const Mesh& mesh,
                     const FE& fe,
                     const FE& fe_geo,
                     const DOFHandler& dofh,
                     const std::vector<RefNode>& quad_nodes,
                     const std::vector<double>& quad_weights);

  VectorXd apply(const VectorXd& ux, const VectorXd& uy) const;

  std::vector<ElementData> precompute_mapping(
      const Mesh& mesh,
      const FE& fe,
      const FE& fe_geo,
      const DOFHandler& dofh,
      const std::vector<RefNode>& quad_nodes,
      const std::vector<double>& quad_weights);

 private:
  const Mesh& mesh;
  const FE& fe;
  const FE& fe_geo;
  const DOFHandler& dofh;
  const std::vector<RefNode>& quad_nodes;
  const std::vector<double>& quad_weights;

  std::vector<std::vector<double>> bf_values;

  std::vector<ElementData> element_cache;

  Eigen::Index nv;        // global DOFs
  Eigen::Index local_nv;  // local DODFs
};

#endif
