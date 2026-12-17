#ifndef CONVECTION_OPERATOR_H
#define CONVECTION_OPERATOR_H

#include <omp.h>
#include <Eigen/Dense>
#include <vector>

#include "FEM/assemble/element_cache.h"
#include "FEM/finite_element/dof_handler.h"
#include "FEM/finite_element/finite_element.h"
#include "mesh/mesh.h"

using namespace nsfem::mesh;
using namespace nsfem::fem;
using namespace nsfem::mapping;
using namespace nsfem::assembly;
using Eigen::VectorXd;

class ConvectionOperator {
 public:
  ConvectionOperator(const Mesh& mesh,
                     const FE& fe,
                     const FE& fe_geo,
                     const DOFHandler& dofh,
                     const std::vector<RefNode>& quad_nodes,
                     const std::vector<double>& quad_weights);

  VectorXd apply(const VectorXd& ux, const VectorXd& uy) const;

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
