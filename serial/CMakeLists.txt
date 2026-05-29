add_executable(convolution_serial convolution.cpp)

target_compile_options(convolution_serial PRIVATE
  -O3
  -march=native
  -ffast-math
  -Wall
  -Wextra
  -Wpedantic
)
