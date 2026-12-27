# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# The demonstrator answers all questions right, or it fails. The tests run it
# with hpxrun.py, which comes with HPX, on several localities, with agents that
# are moved, parked or lost on the way.

find_package(Python3 REQUIRED COMPONENTS Interpreter)

find_program(HPXRUN hpxrun.py HINTS "${HPX_PREFIX}/bin" REQUIRED)

# HPX refuses to start a locality with more threads than the machine has
# processing units. The runners of GitHub for private repositories have only 2,
# so 2 is the default; all localities of a test share the same cores, which the
# tests don't mind.
set(ACCRETIX_TEST_THREADS
    2
    CACHE STRING "Number of HPX worker threads of each locality in the tests"
)

# Adds a test that runs the demonstrator on the given number of localities, with
# the given options of the demonstrator. The test is called
# demo.<demo_prefix><name>, and gets the options in demo_options as well, if the
# caller sets these variables (see add_demo_tests). The agents are those for the
# rod, or of demo_kind if the caller sets demo_questions, a file with other
# questions.
function(add_demo_test name localities)
  if(demo_questions)
    set(kind ${demo_kind})
    set(questions "${demo_questions}")
  else()
    set(kind rod)
    set(questions "${PROJECT_SOURCE_DIR}/questions/heat.txt")
  endif()

  add_test(
    NAME demo.${demo_prefix}${name}
    COMMAND
      "${Python3_EXECUTABLE}" "${HPXRUN}" $<TARGET_FILE:accretix> -l
      ${localities} -t ${ACCRETIX_TEST_THREADS} -p tcp -- --kind=${kind}
      --questions "${questions}" ${ARGN} ${demo_options}
  )

  # the localities of one run use fixed TCP ports on this machine
  set_tests_properties(
    demo.${demo_prefix}${name} PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE
  )
endfunction()

# The tests below link the library of the agents, and the plugin library of the
# kinds where they call its functions directly. They are in bin, like the
# program, so the runtime finds the plugins in lib/hpx as it does for the
# program.

# Adds the test program <program>_test, built from <program>_test.cpp and linked
# with the LIBRARIES, and the test <name> that runs it with the ARGUMENTS on one
# locality. Also used by tests/tensix.
function(add_unit_test name program)
  cmake_parse_arguments(PARSE_ARGV 2 unit "" "" "LIBRARIES;ARGUMENTS")

  add_executable(${program}_test ${program}_test.cpp)
  target_link_libraries(${program}_test PRIVATE ${unit_LIBRARIES})
  target_compile_options(${program}_test PRIVATE -Wall -Wextra)

  add_test(NAME ${name} COMMAND ${program}_test ${unit_ARGUMENTS})
endfunction()

# Adds the test <name>_moved, which runs the test program <program>_test on two
# localities with hpxrun.py: what it creates moves to the other locality
function(add_moved_test name program)
  add_test(
    NAME ${name}_moved
    COMMAND "${Python3_EXECUTABLE}" "${HPXRUN}" $<TARGET_FILE:${program}_test>
            -l 2 -t ${ACCRETIX_TEST_THREADS} -p tcp
  )

  # the localities of one run use fixed TCP ports on this machine
  set_tests_properties(${name}_moved PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
endfunction()

# The definitions of the agents, and their versions. With the kernels on the
# CPUs: tests/tensix has the tests of the Tensix cores.
add_unit_test(
  definitions definition
  LIBRARIES accretix_agents accretix_heat HPX::wrap_main
  ARGUMENTS --hpx:threads=1
)

# The script of the rod with the wordings of the questions it accepts
add_unit_test(
  rod_script rod_script
  LIBRARIES accretix_agents HPX::wrap_main
  ARGUMENTS --hpx:threads=1
)

# The agent that asks others, without a hub
add_unit_test(
  coordinator coordinator
  LIBRARIES accretix_agents accretix_heat
  ARGUMENTS --hpx:threads=2
            --questions=${PROJECT_SOURCE_DIR}/questions/both.txt
)

# What all agents have in common, with an agent and the scripted model, and with
# agents that move to the other locality
add_unit_test(
  agent_base agent_base
  LIBRARIES accretix_agents accretix_heat HPX::wrap_main
  ARGUMENTS --hpx:threads=2
)

add_moved_test(agent_base agent_base)

# The KV store's parts of each conversation (model/session_parts_store.hpp),
# with synthetic parts in llama.cpp's format
if(ACCRETIX_WITH_LLAMA)
  add_unit_test(
    session_parts_store session_parts_store LIBRARIES accretix_agents
                                                      llama-hpx-engine
  )

  # and the component around it (model/kv_store.hpp), on one locality and moving
  # between two
  add_unit_test(
    kv_store kv_store
    LIBRARIES accretix_agents llama-hpx-engine HPX::wrap_main
    ARGUMENTS --hpx:threads=2
  )

  add_moved_test(kv_store kv_store)

  # The calls of tools that models write without the tags of their chat template
  # (model/reply_parsing.hpp)
  add_unit_test(
    untagged_call untagged_call LIBRARIES accretix_agents llama-hpx-engine
  )

  # The reading of a reply that isn't valid JSON, against the regular
  # expressions of what it accepts
  add_unit_test(
    reply_scanner reply_scanner LIBRARIES accretix_agents llama-hpx-engine
  )
endif()

# The hub, with questions of several clients at the same time, and with agents
# on the other locality
add_unit_test(
  hub hub
  LIBRARIES accretix_agents accretix_heat HPX::wrap_main
  ARGUMENTS --hpx:threads=2
)

set_tests_properties(hub PROPERTIES TIMEOUT 120)

add_moved_test(hub hub)

# Localities that the program starts itself while it runs, and that leave or are
# killed. The program runs on one locality, which accepts the others.
# Supervision takes a locality for gone after 2 s without an answer, instead of
# HPX's 60 s. The started localities get as many threads as the others, as HPX
# refuses more than the machine has processing units.
set(started_localities
    --hpx:expect-connecting-localities --start-localities=3 --detect-ms=2000
    --locality-threads=${ACCRETIX_TEST_THREADS}
)

# The tests of the demonstrator: on localities of hpxrun.py, with agents that
# are moved, parked or lost, and on localities that the program starts, which
# leave or are killed. Once as they are, and once with the kernels of the tools
# on simulated Tensix cores.
function(add_demo_tests)
  add_demo_test(one_locality 1)
  add_demo_test(two_localities 2)
  add_demo_test(four_localities 4)
  add_demo_test(one_agent 4 --agents=1)
  add_demo_test(move 4 --move-every=1)
  add_demo_test(park_one_locality 1 --park-every=1)
  add_demo_test(park 4 --park-every=1)
  add_demo_test(lose 4 --lose-every=2)
  add_demo_test(all 4 --park-every=2 --move-every=3 --lose-every=5 --agents=30)
  add_demo_test(started 1 ${started_localities})
  add_demo_test(
    started_move_park_lose 1 ${started_localities} --move-every=2
    --park-every=3 --lose-every=5
  )
  add_demo_test(kill 1 ${started_localities} --kill-every=10)
  add_demo_test(leave 1 ${started_localities} --leave-every=10)
  add_demo_test(
    leave_replace 1 ${started_localities} --leave-every=10 --replace-gone
  )
  add_demo_test(
    kill_replace 1 ${started_localities} --kill-every=15 --replace-gone
  )
  add_demo_test(
    come_and_go
    1
    ${started_localities}
    --leave-every=10
    --kill-every=7
    --replace-gone
    --move-every=2
    --park-every=3
    --lose-every=5
  )

  # The model and the hub on a locality of their own, which is killed in the
  # second test: a new one answers the questions that have no answer yet
  add_demo_test(hub_locality 1 ${started_localities} --hub-locality)
  add_demo_test(
    hub_locality_killed 1 ${started_localities} --hub-locality
    --kill-hub-after=10
  )

  # The model on a locality of its own, which is killed in the second test:
  # locality 0 creates a new model on a new locality, which answers the rest. In
  # the third, the hub's locality is killed instead, and the model outlives it.
  add_demo_test(model_locality 1 ${started_localities} --model-locality)
  add_demo_test(
    model_locality_killed 1 ${started_localities} --model-locality
    --kill-model-after=10
  )
  add_demo_test(
    model_locality_hub_killed 1 ${started_localities} --model-locality
    --hub-locality --kill-hub-after=10
  )

  # The conversation store on the state locality (#20). The hub's locality is
  # killed: the new hub continues questions from their stored steps, and the
  # program fails if it continues none. The state locality is killed: the hub
  # writes its open questions into the new store. Both: first the hub's
  # locality, then the state locality, whose next store the new hub writes to.
  add_demo_test(
    hub_locality_killed_stored 1 ${started_localities} --hub-locality
    --state-locality --kill-hub-after=10
  )
  add_demo_test(
    state_locality_killed 1 ${started_localities} --hub-locality
    --state-locality --kill-state-after=10
  )
  add_demo_test(
    state_and_hub_killed
    1
    ${started_localities}
    --hub-locality
    --state-locality
    --kill-hub-after=10
    --kill-state-after=20
  )
endfunction()

add_demo_tests()

# --print-steps prints every call of a tool after each answer; with the scripted
# model each conversation about the rod starts with run_simulation. The regular
# expression replaces the check of the exit code, which demo.one_locality makes
# for the same run.
add_demo_test(print_steps 1 --print-steps)
set_tests_properties(
  demo.print_steps PROPERTIES PASS_REGULAR_EXPRESSION
                              "    step run_simulation\\([0-9]"
)

# Tests with a real language model, a small one (ACCRETIX_TEST_MODEL, the CI
# takes Qwen3-0.6B). Such a model often answers wrongly, so they check what
# happens around it (--require-right=0): the exit code still says whether the
# program ended normally and a killed locality was replaced, and a store that
# got no part fails the test. Three questions one after the other, so that two
# come after a kill, few steps, one compute thread.
set(ACCRETIX_TEST_MODEL
    ""
    CACHE FILEPATH "A small GGUF model for the tests that need a real one"
)

if(ACCRETIX_WITH_LLAMA AND ACCRETIX_TEST_MODEL)
  function(add_model_test name)
    set(demo_questions "${PROJECT_SOURCE_DIR}/questions/three.txt")
    set(demo_kind rod)
    set(demo_prefix model.)
    set(demo_options --model-file=${ACCRETIX_TEST_MODEL} --model-threads=1
                     --places=1 --agents=1 --max-steps=6 --require-right=0
    )
    add_demo_test(${name} 1 ${ARGN})
    set_tests_properties(
      demo.model.${name} PROPERTIES TIMEOUT 900 FAIL_REGULAR_EXPRESSION
                                    ", 0 parts added"
    )
  endfunction()

  # the KV store on locality 0
  add_model_test(kv_store --model-kv-store=1)

  # The KV store on the state locality, killed after the first answer: locality
  # 0 creates a new store on a new locality, and the model sends its parts there
  add_model_test(
    state_locality_killed ${started_localities} --model-locality
    --model-kv-store=1 --state-locality --kill-state-after=1
  )
endif()

# The agents for the plate
set(demo_kind plate)
set(demo_questions "${PROJECT_SOURCE_DIR}/questions/plate.txt")
add_demo_test(plate 1)
add_demo_test(
  plate_move_park_lose 4 --move-every=2 --park-every=3 --lose-every=5
)

# Both kinds of agents at the same time: the model decides for each question. An
# agent that is lost comes back as the same kind.
set(demo_kind auto)
set(demo_questions "${PROJECT_SOURCE_DIR}/questions/mixed.txt")
add_demo_test(routing 1)
add_demo_test(
  routing_move_park_lose 4 --move-every=2 --park-every=3 --lose-every=2
)

# Questions about a rod and a plate: the coordinator asks agents of both kinds
# through the hub. With one place it works only if coordinators take none. A
# coordinator that is lost asks its questions again, and gets the same answers.
set(demo_questions "${PROJECT_SOURCE_DIR}/questions/both.txt")
add_demo_test(coordinator 1)
add_demo_test(coordinator_one_place 1 --agents=1)
add_demo_test(
  coordinator_move_park_lose 4 --move-every=2 --park-every=3 --lose-every=2
)
set(demo_questions)

# The tools on Tensix cores (stage 4)
if(ACCRETIX_WITH_TENSIX)
  add_subdirectory(tensix)
endif()

# The demonstrator with the kernels of the tools on simulated Tensix cores: each
# locality simulates a card of its own. The answers have to be right wherever
# the kernels run, and some of the calls have to run on Tensix cores
# (--expect-tensix). An agent that moves, is parked or is lost gives its core
# back; a killed locality takes its cores with it, and its replacement takes
# cores of its own.
if(ACCRETIX_WITH_TENSIX AND HPX_TENSIX_TTSIM_LIBRARY)
  set(ttsim --tensix=ttsim=${HPX_TENSIX_TTSIM_LIBRARY})

  set(demo_prefix tensix.)
  set(demo_options ${ttsim} --expect-tensix=calls)
  add_demo_tests()

  # every call on the Tensix side, except those that find no core free
  set(demo_options)
  add_demo_test(always 4 ${ttsim},always --expect-tensix=all)
  add_demo_test(
    always_move_park_lose
    4
    ${ttsim},always
    --expect-tensix=all
    --move-every=2
    --park-every=3
    --lose-every=5
  )

  # the share of another node than the first
  add_demo_test(share_of_node 1 ${ttsim} --tensix-node=3 --expect-tensix=calls)

  # more agents than cores: 16 agents share 2 cores, the others use the CPUs
  add_demo_test(
    more_agents_than_cores 1 ${ttsim},always --tensix-cores=2
    --expect-tensix=no-core
  )

  # The agents for the plate, each simulation on the Tensix side. Only the small
  # plates, as ttsim takes too long for the others.
  set(demo_kind plate)
  set(demo_questions "${CMAKE_CURRENT_BINARY_DIR}/small_plates.txt")
  file(STRINGS "${PROJECT_SOURCE_DIR}/questions/plate.txt" small_plates
       REGEX "has 16 x 16 points"
  )
  list(JOIN small_plates "\n" small_plates)
  file(WRITE "${demo_questions}" "${small_plates}\n")
  add_demo_test(plate 1 ${ttsim},always --expect-tensix=all)
  add_demo_test(
    plate_move_park_lose
    4
    ${ttsim},always
    --expect-tensix=all
    --move-every=2
    --park-every=3
    --lose-every=5
  )

  # both kinds of agents share the Tensix cores
  set(demo_kind auto)
  set(demo_questions "${CMAKE_CURRENT_BINARY_DIR}/small_mixed.txt")
  file(STRINGS "${PROJECT_SOURCE_DIR}/questions/mixed.txt" small_mixed
       REGEX "has 16 x 16 points|[|] rod$"
  )
  list(JOIN small_mixed "\n" small_mixed)
  file(WRITE "${demo_questions}" "${small_mixed}\n")
  add_demo_test(routing 4 ${ttsim},always --expect-tensix=calls)
  set(demo_questions)
endif()
