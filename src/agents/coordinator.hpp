//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The agent for questions that need several others: it splits the question,
// asks an agent of the right kind for each part, and makes one answer of
// theirs. It has a tool for each kind of agents, like the router (router.hpp).

#pragma once

#include "agents/agent_factory.hpp"
#include "agents/definition.hpp"

#include <memory>
#include <vector>

namespace agents {

    // The name of this kind, which no other one may have
    inline constexpr char const coordinator_name[] = "coordinator";

    // The factory of the kind "coordinator", which can ask agents of the given
    // kinds, with a tool ask_<name>_agent for each. Those that ask others
    // themselves are left out, so that no agents wait for each other in a
    // circle.
    //
    // It isn't a plugin like the other kinds, as it has to know all of them:
    // all_definitions() makes it once it has found them.
    std::shared_ptr<agent_factory_base> make_coordinator(
        std::vector<definition const*> const& kinds);
}    // namespace agents
