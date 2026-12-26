//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Where the kernels of the agents' tools run, and how a step records it. The
// rod's kernels (kernel_runner, tools/tools.cpp) and the plate's simulations
// (agents/plate.cpp) run in different ways, one call or a whole simulation,
// but choose the side by the same rule and record it the same way. Only with
// ACCRETIX_WITH_TENSIX.

#pragma once

#include "agents/conversation.hpp"
#include "tensix/choosing_executor.hpp"
#include "tensix/kernel_statistics.hpp"
#include "tensix/setup.hpp"

#include <cstdint>

namespace agents::tensix {

    // Where a kernel of the tools runs: always on the Tensix side if the
    // options ask for it (--tensix=...,always, see force_tensix()), otherwise
    // on the side measured_hint chooses
    struct tools_hint
    {
        bool force = false;    // force_tensix(), when the hint is made
        measured_hint measured;

        choice operator()(kernel_statistics::times const& t) const
        {
            if (force)
                return {side::tensix, reason::forced};
            return measured(t);
        }
    };

    // Records in the step where its kernel ran, and why (step::kernel,
    // step::why), so that the hub can count the calls on each side
    inline void record(step& s, choice const& where)
    {
        s.kernel = where.where == side::tensix ? kernel_side::tensix :
                                                 kernel_side::cpus;
        s.why = static_cast<std::uint8_t>(where.why);
    }
}    // namespace agents::tensix
