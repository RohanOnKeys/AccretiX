<!-- Copyright (c) 2026 TheHPXProject

     SPDX-License-Identifier: BSL-1.0
     Distributed under the Boost Software License, Version 1.0. (See accompanying
     file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt) -->

# The heated rod on the Tensix cores

How the tools of the rod run their kernels on the Tensix cores of the card, and why it is built this way. It was the first step of stage 4a. The plate's simulations (`src/tensix/run_simulation.hpp`) use the same pool, hint and counts, but take a core for each simulation only.

## What and why

The tools `read_value` and `find_step` simulate the rod again for each call. An agent on a node of the card can run that simulation on a Tensix core of the card, decided for each call. HPX on the node starts the kernel through `tensix_executor`; the host isn't involved. Localities elsewhere, the host included, simulate on their own CPU as before.

The rod is too small to gain anything: its 2000 steps take 0.23 ms on an X280 core and 0.78 ms on a Tensix core ([README](../README.md#on-tensix-cores)). With a tool that can be checked exactly, it shows what the later steps need:

- an agent gets a Tensix core of the node it runs on, and gives it back when it moves, is parked or ends, also when its locality is killed;
- another agent, on the same or a new locality of the node, can then take the core over;
- without a Tensix core, the work runs on the CPU, with the same results;
- how much the Tensix cores are used can be measured: where the kernel of each step ran, and what the pool of each locality did.

The matrix products of llama.cpp, with the replay of command lists ([PLAN.md 5.6](../PLAN.md#56-the-models-matrix-products-on-the-tensix-cores)), need the same four things.

## What the HPX module provides

The HPX module `async_tensix` ([hpx-blackhole-modules](https://github.com/TheHPXProject/hpx-blackhole-modules)) has all that is needed to run a kernel:

- `tensix_core` runs a small program on one processor of a Tensix core. The program runs commands from a mailbox. The constructor clears the mailbox, holds the processors in reset, loads the program and starts it, so the constructor also resets the core.
- `card_memory` reaches a Tensix core from a node of the card through 2 MB windows of the L2CPU: a fixed one for the memory of each Tensix core (17 to 136), and one for the registers of all (16), which is pointed at a core for each access, under a lock for all processes of the node.
- `ttsim_memory` runs the same program in ttsim, without a card.
- `tensix_core::cycles()` gives the time a core spent in kernels.
- A lock for each Tensix core: `card_memory` and `ttsim_memory` take it with `flock` in `/run`; a core in use by another process gives `hpx::error::lock_error`.
- Kernels written as function objects (`call_kernel`, `call_program`): the members are the arguments, the call operator's result is the result. `tensix_executor` runs them on a Tensix core and gives a future for the result, HPX's `parallel_executor` runs them on the CPUs, from the same source. `is_call_kernel_v<F>` says whether a type can be one.
- `core_pool`, the Tensix cores of a locality (`get_local_pool()`, `set_local_pool()`). `acquire(program, cores, min_cores)` hands out `leased_targets`, which go straight into `tensix_executor`; the cores go back to the pool, with their program loaded, when the executor and its copies are gone. `retire()` takes failed cores out. A `program` is the image and a number that tells programs apart; a core with the same program keeps it.
- `add_hpx_tensix_program(<name> HEADER kernels.hpp CALL ... TARGET <target>)` compiles the kernels of a header a second time, for the Tensix cores, and builds the program into the target: the generated `<name>.hpp` declares `<name>()`, which returns it. So the host supplies the program, and the nodes need no files.

The module's example `1d_stencil_4_tensix` runs HPX's 1D stencil this way on up to four Tensix cores of a node. It gives the same values as the CPU.

## The computation

**One kernel computes the steps up to the one that the tool needs, and returns only that value.** There are two kernels:

- `value_at(rod, point, step)` gives one temperature, for `read_value`;
- `first_step(rod, point, temperature)` gives the first step at which the point reaches the temperature, for `find_step`.

The steps are computed one after the other in the memory of the Tensix core, which keeps two of them at a time. They aren't read back: 2001 x 21 values would be 164 KiB through a window, for one number.

**The rod is computed in `float`, on the Tensix core and on the CPU.** The Tensix cores have no double precision. The CPU computes the same operations in the same order, built with `-ffp-contract=off`. So both give the same bits, and an agent gets the same answer wherever it runs. One source, `src/tools/simulation.hpp`, has the rod and the kernels for both sides. `tests/tensix/rod_kernels_test.cpp` checks the bits in ttsim, for 45 rods with several points and steps each. With `-ffast-math` on the CPU side the bits differ by 1 or 2 ulp and the test fails. Fused multiply-add alone changes nothing here, as `k = 0.25` makes `k * x` exact; the flag stays for other kernels.

**`float` is accurate enough for the questions.** The largest difference from `double` is 0.00066 degrees, over all steps and points of 605 rods: ends from 0 to 100 in steps of 10, starting temperatures from 0 to 100 in steps of 25. The questions accept 0.01. All ten *when* questions give the same step in `float` as in `double`. They accept no difference.

The tools on the host compute in `float` too, so the scripted model gives the same answers on every locality. All 30 questions of `questions/heat.txt` are answered right; the answers differ from those in `double` by at most 0.00001 degrees.

## Where a kernel runs

Depending on the kernel and its arguments, it can be faster on the X280 cores of the node or on a Tensix core. So this is decided for each call, not once.

**A kernel runs on both sides.** It is a function object in plain C++, compiled for the X280 cores and for the Tensix cores from the same source, as the operators of the module's stencil example are. Both compute the same bits (see above). So the decision changes only the time, never the answer.

**An executor chooses for each call.** `choosing_executor` in AccretiX is made of the module's two executors: a `tensix_executor` on the cores it takes from the locality's pool, and HPX's `parallel_executor`, which runs a call as a task on any X280 core of the node. To run on one side only, the agent uses that executor itself. A hint decides for each call where it runs, from the times measured so far for this kernel and size of work (`tools_hint`: `measured_hint`, or always the Tensix side with `,always`). This is how HPX's `guided_pool_executor` chooses a thread pool with `pool_numa_hint`. What the hint uses:

- **what the kernel says about itself:** an estimate of its work, if it gives one, as a member `std::uint64_t work() const` (the function object holds its arguments). Calls within a factor of 2 of work are measured together (`kernel_key::size`). The plate's simulations give one (`run_simulation.hpp`); the rod's kernels don't, so all calls of each are measured together;
- **what was measured:** for each kernel and side, a running mean of the time per call, including starting the kernel and waiting for it on the Tensix side (`measured_hint`). Each side is tried first, and every 16th call runs on the side that seems slower, so that the measurement stays current;
- **what is free:** whether the agent has a Tensix core, or can get one from the pool.

The agent's core stays its own while it is on the locality, also while its calls run on the X280. It takes a core at its first call, whichever side the hint chooses.

**For the rod, the hint chooses the X280.** On an X280 core the whole rod takes 0.23 ms; on a Tensix core 0.78 ms, and starting the kernel adds some microseconds. That shows the decision working, but no kernel on the Tensix cores. So:

- `--tensix=card,always` (or `ttsim=...,always`) runs every call on the Tensix side, to test the cores, their reset and the counts;
- the program has the kernel of `value_at` for larger rods too (`basic_value_at` with 64, 256 and 512 points, `tools/simulation.hpp`), which `tests/tensix/rod_crossover.cpp` runs on both sides to find the crossover. The questions keep 21 points and 2000 steps.

The counts show how often each side was chosen, and the time per call on each.

## Tensix cores belong to agents

Several agents run on a locality at the same time, and they move between localities. So a Tensix core is given to an agent, not to a locality. While the agent is on a node of the card, it has a Tensix core of that node to itself; its kernels don't wait for those of other agents.

**An agent takes a core at its first call on a locality, and keeps it while it stays there.** The agent holds the core in a member that isn't serialized. When the agent moves or is parked, HPX serializes it and destroys it on the old locality. The destructor gives the core back. On the new locality the member is empty, and the next call takes a core there. Nothing has to hook into the migration. This is `kernel_runner` (`tools/tools.hpp`), the member `kernels` of the agent's `services` (`agents/services.hpp`): it makes a `choosing_executor` with one core at the first call. Without a free core, or after its core failed, it makes a new one at the next call. Making one without a core costs nothing, but counts a refusal in the pool.

**The locality keeps the pool of its node's cores**, the module's `core_pool`, set up at the start of the locality. It hands a core to an agent that asks, and takes it back when the agent's executor is destroyed. It creates the core's `tensix_core`, which resets the core, the first time it hands the core out, or with another program. It keeps the core started while no agent has it, for the next agent.

**Each node has a fixed share of the Tensix cores.** Its pool takes cores only from that share: of the 120 Tensix cores, 30 per node, by columns. Then no node takes a core of another, and nothing has to be arranged across the card.

**An agent of a node can have any free core of the node's share.** `card_memory` has a window of the L2CPU to each Tensix core, so all 30 can be in use at the same time; `--tensix-cores` sets a smaller limit, 4 by default. Agents that get no core use the CPU until one is free.

**A lock file for each Tensix core, in `/run/hpx-tensix-core-<x>-<y>`.** `card_memory` takes the lock with `flock` before it uses the core, and the lock covers the window to the core too. This keeps the pools of two localities on the same node apart, for instance a killed one whose process hasn't ended yet and its replacement. Linux releases the lock when the process ends, however it ends. Within a locality, the pool alone hands out the cores. A lock of the window wouldn't do: it doesn't say which core the window reaches.

**Taking a core resets it.** The `tensix_core` constructor does that already. The program of the last owner may still be running, or stopped in a command. The reset ends it, and the new mailbox is empty.

The cases:

| what happens | the core |
|---|---|
| an agent moves, is parked or ends | its destructor gives the core back to the pool; the next agent on this locality gets it without a reset |
| a locality leaves | its agents have moved away; it destroys the `tensix_core`s of its pool, which stop their programs and release the locks |
| a locality is killed (`agents_crash_action`), or its node restarts it | the process ends with its agents, Linux releases the locks; a new locality on the node takes the cores and resets them |
| supervision only suspects the locality of being lost, and the process still runs | it keeps its locks; a new locality on the node takes other cores of the share, or its agents use the CPU. A core never has two owners |
| a kernel doesn't end (`tensix_core` times out) or fails | the call is computed on the CPU; the pool doesn't hand out this core again, and the agent takes another one at its next call |

An agent that was waiting for a kernel of a killed locality is lost with it. The hub creates it again from its conversation, as in stage 3. On its new locality it takes a new core.

## Falling back to the CPU

An agent uses the CPU instead of a Tensix core when:

- it doesn't run on a node of the card (`card_memory` throws), or `/dev/mem` can't be opened;
- no core of the node's share is free: other agents have them, or the pool has reached `--tensix-cores`;
- a kernel fails or times out, for this one call.

Because both compute the same bits, the answers don't depend on this.

## Measuring how much the Tensix cores are used

Each step records where its kernel ran and why (measured, trying, no core free, failed, forced). The pool of each locality counts how long its cores were handed out and the cycles they spent in kernels. At the end the hub prints both with the results, for instance (ttsim, four localities):

```
kernels: 31 calls on Tensix cores, 109 on the CPUs (measured 94, trying 31, no core free 15, failed 0, forced 0)
locality 1 (ttsim): 4 Tensix cores taken, 7 handed out, 4 loads, 9 refused, 0 retired, 0.213 s handed out in all over 0.108 s, 1340745 kernel cycles
```

The steps record it in `step::kernel` and `step::why`. The hub counts them from the conversations it has, so they move with the agents and survive a lost agent, whose steps a new one continues. The pool counts come from each locality through an action; a locality that doesn't answer within a second is left out.

## Options and build

The options `--tensix`, `--tensix-cores` and `--tensix-node` are described in the [README](../README.md#on-tensix-cores). The localities that the host starts get the same options.

Every locality sets up its pool in a startup function, from its command line: also those of `hpxrun.py`, in which `hpx_main` doesn't run. It releases the pool in a shutdown function, before HPX ends. `card` is the default only on the card's nodes (`__riscv`): elsewhere `card_memory` would open `/dev/mem` of a machine without a card, and the module refuses it there.

`-DACCRETIX_WITH_TENSIX=ON` builds the library `accretix_tensix`: the setup of the pools with their options, the counts, and the kernels with `add_hpx_tensix_program(accretix_kernels HEADER tools/simulation.hpp NAMESPACE agents TARGET accretix_tensix)`, which makes the program of the kernel list of namespace `agents` (`HPX_TENSIX_KERNELS` in `tools/simulation.hpp`) and builds it into the library. AccretiX and the tests of `tests/tensix` link it and get the program as `accretix_kernels()` from the generated `accretix_kernels.hpp`. This needs HPX with the module and Tenstorrent's compiler `sfpi` on the host. The build for the nodes uses the kernels compiled on the host (`HPX_TENSIX_PROGRAM_DIR`); nothing is compiled on the card. The HPX to build with, and what else is needed, is in *Reproducing* of the [README](../README.md#reproducing).

## Tests

With ttsim (`HPX_TENSIX_TTSIM_LIBRARY`), each locality simulates a card of its own:

- `tensix.rod_kernels`, `tensix.rod_sizes` and `tensix.plate`: the kernels give the same bits on a Tensix core as on the CPU, for the rod of the questions, the larger rods and the plate;
- `tensix.choosing_executor`: the choice of the side, and the fallback to the CPU;
- `tensix.plate_tools`: the plate's tools answer the questions about it;
- `tensix.agent_stop`: a stopped agent gives back its Tensix core;
- `demo.tensix.*`: the demonstrator's tests again, with agents moved, parked, lost and killed with their locality, each with `--expect-tensix`, which fails a run whose kernels didn't run where it asks; and runs that ask for the Tensix side for every call (`--expect-tensix=all`: calls run on the CPUs only if no core was free or a Tensix call failed, and at least one ran on a Tensix core), with the share of another node, with 16 agents on 2 cores, with the 16 x 16 plates and with both kinds of agents.

The tests use ttsim only. In ttsim each locality simulates a card of its own, so the tests check that a core is reset, and not the lock between two programs of a node; that was checked on the card. CI builds with the Tensix cores in a job of its own, and runs all tests there. On the card the demonstrator has been run by hand on the nodes with `--tensix=card` ([README](../README.md#on-tensix-cores)); started from the host it is still open ([step 7f](https://github.com/TheHPXProject/AccretiX/issues/19)). `rod_crossover --card` measures the crossover.

## Not covered here

- The replay of command lists and the matrix products of llama.cpp. They need more on top of the lock and reset. The handover state of the command queue stays in the replaying process. If the process is killed in the middle of a command list, the next one can't continue from the last saved handover. It has to reset the cores and the command queue, and start from a known state. That belongs in the design of the matrix products.
- Using Tensix cores of another node's share.

## Decisions

- The pool, the program and the executors are in the HPX module: it has two executors, `tensix_executor` and HPX's `parallel_executor` for the CPUs, and the pool hands out the targets that `tensix_executor` needs. AccretiX keeps only the executor that chooses, and the counts.
- Kernels are compiled twice from one source, as CUDA's device and host code is.
- An executor runs on one side only; two behaviours make two executor types, not an option of one.
- A fixed share of cores per node: 30 each, all 120. The model's share will come out of these ([PLAN.md 5.6](../PLAN.md#56-the-models-matrix-products-on-the-tensix-cores)).
- Up to 30 cores per node, 4 by default.
- The tools on the host compute in `float` too.
- The hint uses both the kernel's estimate and the measured times.

## Open question

Should `--tensix-cores` be more than 4 by default? More cores give more agents a core, but didn't make the runs on the card faster.
