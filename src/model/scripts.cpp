//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "model/scripts.hpp"

#include "agents/conversation.hpp"
#include "agents/router.hpp"

#include <string>

namespace agents {

    tool_call choose_next_call(conversation const& c)
    {
        // which kind of agent a question is for
        if (c.kind.name == router_name)
        {
            auto const is_about = [&c](char const* what) {
                return c.question.find(what) != std::string::npos;
            };
            if (is_about("rod") && is_about("plate"))
                return {"ask_coordinator_agent", {}};
            return {
                is_about("plate") ? "ask_plate_agent" : "ask_rod_agent", {}};
        }

        // each kind of agent has a script of its own, the rod by default
        if (c.kind.name == "coordinator")
            return choose_next_coordinator_call(c);
        if (c.kind.name == "plate")
            return choose_next_plate_call(c);
        return choose_next_rod_call(c);
    }
}    // namespace agents
