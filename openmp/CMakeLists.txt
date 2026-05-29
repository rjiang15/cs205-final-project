find_package(OpenMP REQUIRED)

add_executable(convolution_omp convolution.cpp)

target_compile_options(convolution_omp PRIVATE
  -O3
  -march=native
  -ffast-math
  -Wall
  -Wextra
  -Wpedantic
)

target_link_libraries(convolution_omp PRIVATE OpenMP::OpenMP_CXX)
