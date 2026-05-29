find_package(MPI REQUIRED)

add_executable(convolution_mpi convolution.cpp)

target_compile_options(convolution_mpi PRIVATE
  -O3
  -march=native
  -ffast-math
  -Wall
  -Wextra
  -Wpedantic
)

target_link_libraries(convolution_mpi PRIVATE MPI::MPI_CXX)
