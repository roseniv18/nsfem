cmake_minimum_required(VERSION 3.24)

project(NSFEM LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)

find_package(OpenMP REQUIRED)

include(FetchContent)
include(GoogleTest)

FetchContent_Declare(
googletest
URL https://github.com/google/googletest/archive/d94a7326e97c9d564950e36c48ac402ba4933985.zip
)

FetchContent_MakeAvailable(googletest)

FetchContent_Declare(
eigen
URL https://gitlab.com/libeigen/eigen/-/archive/5.0.0/eigen-5.0.0.tar.gz
)

FetchContent_MakeAvailable(eigen)

enable_testing()

add_library(fem
	src/mesh/parser.cpp
	src/mesh/mesh.cpp

	src/FEM/finite_element/finite_element.cpp
	src/FEM/finite_element/P1_element.cpp
	src/FEM/finite_element/P1b_element.cpp
	src/FEM/finite_element/P2_element.cpp
	src/FEM/finite_element/dof_handler.cpp

	src/FEM/mapping/fe_mapping.cpp

	src/FEM/assemble/element_cache.cpp
	src/FEM/assemble/mass_matrix.cpp
	src/FEM/assemble/stiffness_matrix.cpp
	src/FEM/assemble/vel_stiffness_matrix.cpp
	src/FEM/assemble/vel_pres_matrix.cpp
	src/FEM/assemble/load_vector.cpp
	src/FEM/assemble/convection_matrix.cpp
	src/FEM/assemble/convection_operator.cpp
	src/FEM/assemble/pressure_gradient_matrix.cpp
	src/FEM/assemble/divergence_matrix.cpp
	src/FEM/assemble/apply_dirichlet_bc.cpp
	src/FEM/assemble/asm_stokes.cpp
	src/FEM/assemble/build_block_diagonal_matrix.cpp

	src/FEM/quadrature/quadrature.cpp

	src/FEM/convergence/convergence.cpp

	src/performance/performance.cpp

	src/FEM/postprocessing/postprocessing.cpp

	src/linalg/conjugate_gradient.cpp
	src/solvers/heat_eq/heat_eq.cpp
	src/solvers/poisson/poisson.cpp
	src/solvers/stokes/stokes.cpp
	src/solvers/chorin/chorin.cpp
	src/helpers/helpers.cpp
)

target_include_directories(fem PUBLIC 
${CMAKE_CURRENT_SOURCE_DIR}/src 
${eigen_SOURCE_DIR}
)

target_link_libraries(fem PUBLIC OpenMP::OpenMP_CXX)

# target_compile_options(fem PUBLIC -Wall -Wextra)
target_compile_options(fem PUBLIC -O3 -march=native)

# GMSH SDK Directory
set(GMSH_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../gmsh-4.15.2-Linux64-sdk")
target_include_directories(fem BEFORE PUBLIC
 "${CMAKE_CURRENT_SOURCE_DIR}/third_party/gmsh_cwrap")
target_include_directories(fem PUBLIC "${GMSH_DIR}/include")
target_link_directories(fem PUBLIC "${GMSH_DIR}/lib")
target_link_libraries(fem PUBLIC gmsh)
message(STATUS "Gmsh directory: ${GMSH_DIR}")
message(STATUS "Gmsh include directory: ${GMSH_DIR}/include")

add_executable(nsfem src/main.cpp)

target_link_libraries(nsfem PRIVATE fem)

add_executable(tests 
	tests/mapping/mapping_test.cpp 

	tests/FEM/finite_element/P1_element_test.cpp 
	tests/FEM/finite_element/P1b_element_test.cpp 
	tests/FEM/finite_element/P2_element_test.cpp 
	tests/FEM/finite_element/dof_test.cpp 

	tests/FEM/assemble/local_stiffness_matrix_test.cpp
	tests/FEM/assemble/local_mass_matrix_test.cpp
	tests/FEM/assemble/local_velocity_stiffness_matrix_test.cpp
	tests/FEM/assemble/local_velocity_pressure_matrix_test.cpp
	tests/FEM/assemble/local_forcing_vector_test.cpp
	tests/FEM/assemble/ns_local_matrices_test.cpp
	tests/FEM/assemble/assembly_test.cpp
	tests/FEM/assemble/stokes_assembly_test.cpp
	tests/FEM/assemble/navier_stokes_assembly_test.cpp
	tests/FEM/assemble/dirichlet_bc_test.cpp
	tests/FEM/assemble/mixed_order_test.cpp

	tests/linalg/cg_test.cpp

	tests/solvers/poisson_test.cpp
	tests/solvers/heat_eq_test.cpp
	tests/solvers/stokes_test.cpp
)

target_link_libraries(tests PRIVATE fem GTest::gtest_main)

gtest_discover_tests(tests)
