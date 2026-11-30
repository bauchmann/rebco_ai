# The in-process binding of Project-Rat's MLFMM (rat_ext.cpp), one precision per configure:
#   cmake -S ext/rat -B b -DRAT_EXT_PREC=fp32|fp64 -DPython_EXECUTABLE=... -Dnanobind_DIR=...
#         -DCMAKE_PREFIX_PATH="<prefix>/<prec>;<prefix>;<view>"
# Driven by build.sh against an archive of docs/dev/profile_3d/rat_build.sh (docs/dev/RAT_BUILD.md).
cmake_minimum_required(VERSION 3.24)
project(rebco_rat_ext LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT RAT_EXT_PREC MATCHES "^fp(32|64)$")
    message(FATAL_ERROR "RAT_EXT_PREC must be fp32 or fp64")
endif()
find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)
find_package(RatCommon REQUIRED)
find_package(RatMLFMM REQUIRED)
set(NAME _rebco_rat_${RAT_EXT_PREC})
nanobind_add_module(${NAME} NB_STATIC rat_ext.cpp)
target_compile_definitions(${NAME} PRIVATE RAT_EXT_NAME=${NAME} RAT_EXT_PREC=${RAT_EXT_PREC})
target_link_libraries(${NAME} PRIVATE Rat::MLFMM Rat::Common)
# The module sits in <prefix>/python; RAT's library of ITS precision is found relative to it, never by an absolute
# path (RAT_BUILD.md: the first archive's absolute RUNPATH). DT_RPATH, not DT_RUNPATH, so that LD_LIBRARY_PATH
# cannot hand it the other precision's libratmlfmm (both have the soname libratmlfmm.so.3.003).
set_target_properties(${NAME} PROPERTIES SKIP_BUILD_RPATH OFF BUILD_WITH_INSTALL_RPATH ON
    INSTALL_RPATH "\$ORIGIN/../${RAT_EXT_PREC}/lib64/rat" INSTALL_RPATH_USE_LINK_PATH OFF)
target_link_options(${NAME} PRIVATE "-Wl,--disable-new-dtags")
