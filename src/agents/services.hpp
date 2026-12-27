//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// What the tools of an agent can use, besides the conversation. An agent has
// one of these for its whole life on a locality. It isn't sent when the agent
// moves.

#pragma once

#include "agents/conversation.hpp"
#include "tools/tools.hpp"

#include <hpx/modules/functional.hpp>
#include <hpx/modules/futures.hpp>

#include <optional>
#include <string>

namespace agents {

    struct services
    {
        // runs the simulations
        kernel_runner kernels;

        // Asks an agent of the given kind, and returns its answer, or nothing
        // if it had none. Throws if the hub has refused the question (see
        // is_refused_question in hub.hpp), or if it can't answer it, for
        // instance because it can't be reached. Empty if there are no other
        // agents to ask.
        hpx::function<hpx::future<std::optional<double>>(
            std::string const& question, agent_kind const& kind)>
            ask;
    };
}    // namespace agents
