//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The kinds of agents of the plugin library accretix_heat: the heated rod and
// the heated plate. The program finds them through the plugins
// (agent_factory.hpp, heat_agents.cpp); only the library itself and tests that
// call them directly use these functions.

#pragma once

#include "agents/definition.hpp"

namespace agents {

    // The agent for the heated rod, see rod.cpp
    definition const& rod_definition();

    // The agent for the heated plate, see plate.cpp
    definition const& plate_definition();
}    // namespace agents
