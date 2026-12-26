//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// What the tools of the simulations (rod.cpp, plate.cpp) share: checking the
// arguments a model gives, finding the simulated objects in the conversation,
// and turning the result of find_step into the result of the step. Written
// once, so that all kinds of agents check their calls by the same rules.

#pragma once

#include "agents/conversation.hpp"
#include "tools/simulation.hpp"

#include <cmath>
#include <cstddef>
#include <type_traits>
#include <vector>

namespace agents {

    // Models give all arguments as numbers. Is this one a valid index of
    // something with the given size?
    inline bool is_index(double const value, std::size_t const size)
    {
        return value >= 0 && value < static_cast<double>(size) &&
            value == std::floor(value);
    }

    // What an agent has simulated, in the order of the numbers of the
    // results: make(arguments) for each valid call of run_simulation. They
    // are found in the conversation, so that the agent needs no other state,
    // and can continue on another locality.
    template <typename Make>
    auto simulated(conversation const& c, Make const& make)
    {
        using object = std::decay_t<decltype(make(std::vector<double>{}))>;
        std::vector<object> objects;
        for (step const& s : c.steps)
        {
            if (s.call.name == "run_simulation" && s.error.empty())
                objects.push_back(make(s.call.arguments));
        }
        return objects;
    }

    // The result of the tool find_step: the step that was found, or the error
    // that the point doesn't reach the temperature
    inline void set_found_step(step& s, found_step const& r)
    {
        if (r.found)
            s.result = static_cast<double>(r.step);
        else
            s.error = "the point doesn't reach this temperature";
    }
}    // namespace agents
