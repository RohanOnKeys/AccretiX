# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# The tools on Tensix cores, in Tenstorrent's simulator ttsim: no card needed.
# Each test runs on a single locality, which is all they need, so they are
# started directly.

# rod_crossover: from which size of the rod on a Tensix core is faster than the
# CPU, with the kernels on larger rods, which are in AccretiX's program (the
# kernel list of simulation.hpp). Built also without ttsim: on the nodes of a
# card it measures with --card.
add_executable(rod_crossover rod_crossover.cpp)
target_link_libraries(rod_crossover PRIVATE accretix_tensix)
target_compile_options(rod_crossover PRIVATE -Wall -Wextra)

if(NOT HPX_TENSIX_TTSIM_LIBRARY)
  message(STATUS "AccretiX: no ttsim, the Tensix tests are left out")
  return()
endif()

# rod_kernels: the kernels give the same bits on a Tensix core as on the CPU;
# choosing_executor: the choice of the side; plate: both for the plate
foreach(test rod_kernels choosing_executor plate)
  add_unit_test(
    tensix.${test} ${test}
    LIBRARIES accretix_tensix
    ARGUMENTS --ttsim=${HPX_TENSIX_TTSIM_LIBRARY}
  )

  # ttsim simulates every cycle, which takes its time
  set_tests_properties(tensix.${test} PROPERTIES TIMEOUT 600)
endforeach()

# the plate's tools answer the questions about it
add_unit_test(
  tensix.plate_tools plate_tools
  LIBRARIES accretix_agents accretix_heat
  ARGUMENTS --ttsim=${HPX_TENSIX_TTSIM_LIBRARY}
            --questions=${PROJECT_SOURCE_DIR}/questions/plate.txt
)

set_tests_properties(tensix.plate_tools PROPERTIES TIMEOUT 600)

# the larger rods give the same bits on a Tensix core as on the CPU: one call of
# each size
add_test(NAME tensix.rod_sizes COMMAND rod_crossover
                                       --ttsim=${HPX_TENSIX_TTSIM_LIBRARY}
)
set_tests_properties(tensix.rod_sizes PROPERTIES TIMEOUT 600)

# a stopped agent gives back its Tensix core
add_unit_test(
  tensix.agent_stop agent_stop
  LIBRARIES accretix_agents accretix_heat
  ARGUMENTS --ttsim=${HPX_TENSIX_TTSIM_LIBRARY}
)

set_tests_properties(tensix.agent_stop PROPERTIES TIMEOUT 600)
