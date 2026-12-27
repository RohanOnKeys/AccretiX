//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// What the tools of the agents need to run their kernels. An agent runs its
// tools on the locality it lives on, so the work is done where the agent is.
// The tools themselves are in the definitions of the agents, see
// agents/definition.hpp.

#pragma once

#include "agents/conversation.hpp"
#include "agents/export_definitions.hpp"
#include "tools/simulation.hpp"

#include <memory>

namespace agents {

    // the simulations of the plate, see plate.hpp
    struct plate_value_at;
    struct plate_first_step;

    // Runs the kernels of the rod (simulation.hpp) and the simulations of the
    // plate (plate.hpp), and records in the step where each one ran.
    //
    // Built with Tensix cores (ACCRETIX_HAVE_TENSIX), each one runs on a Tensix
    // core of this locality or on its CPUs, as tools_hint chooses. The cores
    // come from the pool of the locality:
    // - The rod's kernels run through a choosing_executor. It takes a core at
    //   the first call, and keeps it until the kernel_runner is destroyed: an
    //   agent holds that in a member that isn't serialized, so the core goes
    //   back to the pool when the agent moves. Without a free core it tries
    //   again at the next call; a core that failed is given up, and the next
    //   call takes another one.
    // - A simulation of the plate has a core for itself, from its first to its
    //   last step (tensix::run_simulation).
    //
    // Without Tensix cores, all of them run here.
    class ACCRETIX_EXPORT kernel_runner
    {
    public:
        kernel_runner();
        ~kernel_runner();

        // Can't be copied: cores aren't shared between agents
        kernel_runner(kernel_runner&&) noexcept;
        kernel_runner& operator=(kernel_runner&&) noexcept;

        float run(value_at const& k, step& s);
        found_step run(first_step const& k, step& s);

        float run(plate_value_at const& simulation, step& s);
        found_step run(plate_first_step const& simulation, step& s);

    private:
        template <typename Kernel>
        auto run_kernel(Kernel const& k, step& s);

        struct executor;    // the choosing_executor, if it has been made
        std::unique_ptr<executor> executor_;
    };
}    // namespace agents
