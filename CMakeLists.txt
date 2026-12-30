# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

cmake_minimum_required(VERSION 3.20)
project(accretix CXX)

# HPX with the distributed runtime, a parcelport, supervision, and the
# components component_storage and process
find_package(HPX REQUIRED)

option(ACCRETIX_WITH_TESTS "Run the demonstrator as tests with ctest" ON)

# A language model through the HPX engine of llama.cpp, from the branch
# hpx-engine of TheHPXProject/llama.cpp: either built from its sources in
# LLAMA_CPP_DIR, or, if LLAMA_CPP_DIR is empty, an installed one found with
# find_package (llama-hpx-engine_DIR or CMAKE_PREFIX_PATH)
option(ACCRETIX_WITH_LLAMA "Use a language model through llama.cpp" OFF)

if(ACCRETIX_WITH_LLAMA)
  set(LLAMA_CPP_DIR
      ""
      CACHE PATH "The sources of llama.cpp with the HPX engine"
  )

  if(NOT LLAMA_CPP_DIR)
    # the installed engine brings the imported targets llama-hpx-engine,
    # llama-common and llama
    find_package(llama-hpx-engine CONFIG REQUIRED)
    message(STATUS "The HPX engine of llama.cpp: ${llama-hpx-engine_DIR}")
  else()
    if(NOT EXISTS "${LLAMA_CPP_DIR}/tools/hpx-continuous-batch-gate/engine.h")
      message(
        FATAL_ERROR
          "LLAMA_CPP_DIR (${LLAMA_CPP_DIR}) has no HPX engine, use the branch "
          "hpx-engine of https://github.com/TheHPXProject/llama.cpp"
      )
    endif()

    # Only the library, the common part and the engine. llama.cpp's compute
    # threads are HPX threads (GGML_HPX): they share the cores with the agents
    # instead of competing with them.
    foreach(option LLAMA_BUILD_COMMON LLAMA_BUILD_TOOLS
                   LLAMA_BUILD_HPX_CONTINUOUS_BATCH_GATE GGML_HPX
    )
      set(${option}
          ON
          CACHE BOOL "" FORCE
      )
    endforeach()
    foreach(option LLAMA_BUILD_SERVER LLAMA_BUILD_EXAMPLES LLAMA_BUILD_TESTS
                   LLAMA_CURL LLAMA_OPENSSL GGML_OPENMP
    )
      set(${option}
          OFF
          CACHE BOOL "" FORCE
      )
    endforeach()

    add_subdirectory("${LLAMA_CPP_DIR}" llama.cpp EXCLUDE_FROM_ALL)
  endif()
endif()

# The tools on the Tensix cores of a Tenstorrent card: needs HPX with the module
# async_tensix (HPX_WITH_TENSIX) and the compiler for the Tensix cores (sfpi)
option(ACCRETIX_WITH_TENSIX "Run the tools on Tensix cores too" OFF)

if(ACCRETIX_WITH_TENSIX)
  if(NOT HPX_WITH_TENSIX OR NOT COMMAND add_hpx_tensix_program)
    message(
      FATAL_ERROR
        "ACCRETIX_WITH_TENSIX needs HPX built with HPX_WITH_TENSIX=ON and the "
        "compiler for the Tensix cores"
    )
  endif()
endif()

# The agents as tools for other programs, over MCP (the Model Context Protocol),
# and the MCP server accretix_mcp. Needs OpenSSL 3 and the headers of Boost;
# mcp-cpp-sdk (Apache-2.0) is downloaded, and nlohmann/json (MIT) as well if it
# isn't installed.
option(ACCRETIX_WITH_MCP "Offer the agents over MCP" OFF)

if(ACCRETIX_WITH_MCP)
  if(CMAKE_VERSION VERSION_LESS 3.28)
    message(FATAL_ERROR "ACCRETIX_WITH_MCP needs CMake 3.28 or newer")
  endif()

  include(FetchContent)
  # An installed nlohmann/json is used if there is one. Otherwise mcp-cpp-sdk,
  # which looks for it with find_package, finds the one downloaded here.
  find_package(nlohmann_json 3.12.0 CONFIG QUIET)
  if(NOT nlohmann_json_FOUND)
    fetchcontent_declare(
      nlohmann_json
      URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
      URL_HASH
        SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
      DOWNLOAD_EXTRACT_TIMESTAMP FALSE EXCLUDE_FROM_ALL SYSTEM
      OVERRIDE_FIND_PACKAGE
    )
    # the install rules of mcp-cpp-sdk need those of nlohmann/json; neither of
    # the two is installed (EXCLUDE_FROM_ALL)
    set(JSON_Install ON)
    fetchcontent_makeavailable(nlohmann_json)
  endif()

  # version 0.5.0
  fetchcontent_declare(
    mcp-cpp-sdk
    GIT_REPOSITORY https://github.com/yurirocha15/mcp-cpp-sdk.git
    GIT_TAG 6396cda33d12db58ffae1b692e67e7458c8237cf
    EXCLUDE_FROM_ALL SYSTEM
  )
  block()
  set(MCP_CPP_SDK_BUILD_SHARED OFF)
  set(BUILD_TESTING OFF)
  fetchcontent_makeavailable(mcp-cpp-sdk)
  endblock()
endif()

# Agents whose tools are written in Python, in files that are given at run time
# (--python-tools). Needs Python 3.14.1 or newer, with its library for programs
# that embed it: older ones can't be told where the stack of an HPX thread ends,
# and a recursion without an end could crash the program. With a free-threaded
# Python, several agents can run such tools at the same time. pybind11
# (BSD-3-Clause) is downloaded.
option(ACCRETIX_WITH_PYTHON "Offer agents with tools written in Python" OFF)

if(ACCRETIX_WITH_PYTHON)
  # Both kinds of Python will do. CMake looks for a free-threaded one only if it
  # is asked to, which it understands since 3.30.
  if(NOT DEFINED Python_FIND_ABI AND CMAKE_VERSION VERSION_GREATER_EQUAL 3.30)
    set(Python_FIND_ABI "ANY" "ANY" "ANY" "ANY")
  endif()

  # pybind11 takes the Python that is found here
  find_package(
    Python 3.14.1 REQUIRED COMPONENTS Interpreter Development.Module
                                      Development.Embed
  )

  include(FetchContent)
  # v3.1.0
  fetchcontent_declare(
    pybind11
    GIT_REPOSITORY https://github.com/pybind/pybind11.git
    GIT_TAG 97bf890db679505a14dfe547a5e77bb2bd05dc90
    EXCLUDE_FROM_ALL SYSTEM
  )
  fetchcontent_makeavailable(pybind11)
endif()

# As HPX does: the program and the tests in bin, the libraries in lib, and the
# plugin libraries with the kinds of agents in lib/hpx (see src/CMakeLists.txt).
# The runtime looks for plugins in lib/hpx next to the directory of the
# executable, so that every executable of the build finds them.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib")

# The RPATHs of the build refer to its directories relative to each binary
# ($ORIGIN), so that a copy of bin, lib and lib/hpx, for instance on the card's
# nodes, still finds the libraries of AccretiX.
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)

add_subdirectory(src)

if(ACCRETIX_WITH_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
