//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// What the tests of the agents and of the hub share: a rod with questions
// about it, and the scripted model and agents as the program creates them.

#pragma once

#include <hpx/modules/distribution_policies.hpp>
#include <hpx/modules/runtime_components.hpp>
#include <hpx/modules/runtime_distributed.hpp>

#include "agents/agent.hpp"
#include "agents/conversation.hpp"
#include "agents/heat_agents.hpp"
#include "model/model.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

namespace agents::test {

    // Two questions about the same rod. The script of the model answers this
    // one in 3 steps: the simulation, one value, and the answer.
    inline std::string const point_question =
        "The left end has 50 degrees, the right end 0, and the rest starts at "
        "0. What is the temperature of point 10 after 200 steps?";

    // its right answer, to within 0.01 (see questions/heat.txt)
    inline constexpr double point_answer = 15.7614;

    // For this one the script searches, which takes more than 10 steps
    inline std::string const search_question =
        "The left end has 50 degrees, the right end 0, and the rest starts at "
        "0. After how many steps does the middle reach 20 degrees?";

    // The scripted model, here, with 4 places. It thinks this long about each
    // request.
    inline model new_model(std::int64_t const think_us = 0)
    {
        return hpx::new_<model>(
            hpx::named_target(hpx::find_here(), hpx::find_root_locality()),
            std::size_t(4), think_us);
    }

    // An agent for the rod, here
    inline agent new_rod_agent(model const& m, std::string question)
    {
        return hpx::new_<agent>(
            hpx::named_target(hpx::find_here(), hpx::find_root_locality()),
            conversation{rod_definition().kind(), std::move(question), {}},
            m.get_id());
    }
}    // namespace agents::test
