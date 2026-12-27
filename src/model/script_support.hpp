//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// What the scripts (scripts.hpp) have in common

#pragma once

#include "agents/conversation.hpp"

#include <cstddef>

namespace agents::detail {

    // the call of the tool that ends the conversation with this answer
    inline tool_call answer(double const value)
    {
        return {"answer", {value}};
    }

    // what a script answers to a question it doesn't know
    inline tool_call give_up()
    {
        return answer(0);
    }

    // The calls after the first step, which runs the simulation (a script
    // runs one only, number 0). Only for a conversation with steps.
    inline std::size_t calls_after_simulation(conversation const& c)
    {
        return c.steps.size() - 1;
    }
}    // namespace agents::detail
