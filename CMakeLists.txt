cmake_minimum_required(VERSION 3.14)
project(fast_compressor_core CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(pybind11 REQUIRED)
find_package(OpenMP REQUIRED)

pybind11_add_module(fast_compressor_core
    src/bindings.cpp
    src/compressor.cpp
)

if(OpenMP_CXX_FOUND)
    # إضافة خيارات التجميع لـ OpenMP
    target_compile_options(fast_compressor_core PRIVATE ${OpenMP_CXX_FLAGS})
    # ربط OpenMP ومكتبة gomp الخاصة بـ MinGW GCC صراحةً
    target_link_libraries(fast_compressor_core PRIVATE OpenMP::OpenMP_CXX gomp)
    set_target_properties(fast_compressor_core PROPERTIES LINK_FLAGS "${OpenMP_CXX_FLAGS}")
endif()