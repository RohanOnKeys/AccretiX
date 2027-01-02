//  Copyright (c) 2026-2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "model/scripts.hpp"

#include "agents/conversation.hpp"
#include "agents/router.hpp"

#include <algorithm>
#include <string>
#include <vector>

namespace agents {

    namespace {

        bool has_failed(step const& s)
        {
            return !s.error.empty();
        }
    }    // namespace

    std::vector<tool_call> choose_next_calls(conversation const& c)
    {
        if (c.kind.name == "coordinator")
            return choose_next_coordinator_calls(c);
        return {choose_next_call(c)};
    }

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

        // The scripts count the calls and take their results. Calls that have
        // failed gave none, so without them a script chooses the same call
        // again, until the agent has used up its steps.
        if (std::ranges::any_of(c.steps, has_failed))
        {
            conversation valid = c;
            std::erase_if(valid.steps, has_failed);
            return choose_next_call(valid);
        }

        // each kind of agent has a script of its own, the rod by default
        if (c.kind.name == "plate")
            return choose_next_plate_call(c);
        return choose_next_rod_call(c);
    }
}    // namespace agents
