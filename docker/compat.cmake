# Injected with -DCMAKE_PROJECT_INCLUDE (runs right after project()) so that the
# upstream sources build on Ubuntu 20.04 (GCC 9, OpenCV 4) without being edited:
#  - calibration.cpp uses std::default_random_engine without #include <random>
#  - CV_HSV2BGR moved to opencv2/imgproc/types_c.h in OpenCV 4
# ("SHELL:" keeps CMake from de-duplicating the repeated -include flag)
add_compile_options("SHELL:-include random" "SHELL:-include opencv2/imgproc/types_c.h")
