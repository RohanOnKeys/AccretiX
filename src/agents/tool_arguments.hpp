//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// What the tools of the simulations (rod.cpp, plate.cpp) share: the texts that
// are the same for both, checking the arguments a model gives, finding the
// simulations in the conversation, and turning the result of find_step into the
// result of the step.

#pragma once

#include "agents/conversation.hpp"
#include "agents/definition.hpp"
#include "tools/simulation.hpp"

#include <cmath>
#include <cstddef>
#include <iterator>
#include <ranges>
#include <vector>

namespace agents {

    // The texts of the tools that the model sees
    inline constexpr char const read_value_text[] =
        "Reads the temperature of one point at one time step from a result.";
    inline constexpr char const find_step_text[] =
        "Finds the first time step at which one point of a result reaches a "
        "temperature.";

    inline constexpr parameter initial_parameter = {
        "initial", "number", "temperature of all other points at step 0"};
    inline constexpr parameter result_parameter = {
        "result", "integer", "id of the result"};
    inline constexpr parameter temperature_parameter = {
        "temperature", "number", "the temperature to reach"};

    // Models give all arguments as numbers. Is this one a valid index of
    // something with the given size?
    inline bool is_index(double const value, std::size_t const size)
    {
        return value >= 0 && value < static_cast<double>(size) &&
            value == std::floor(value);
    }

    // Whether an argument is a valid index, as above. If not, sets the error
    // of the step.
    inline bool check_index(step& s, double const value, std::size_t const size,
        char const* const error)
    {
        if (is_index(value, size))
            return true;
        s.error = error;
        return false;
    }

    // One coordinate of a point, of the given number of points
    inline bool check_point(
        step& s, double const value, std::size_t const points)
    {
        return check_index(s, value, points, "there is no such point");
    }

    // A time step of a simulation, from 0 to the last one
    inline bool check_step(step& s, double const value, std::size_t const last)
    {
        return check_index(s, value, last + 1, "there is no such step");
    }

    // The valid calls of run_simulation so far. The number of a result is its
    // place among them. They are found in the conversation, so that the agent
    // needs no other state, and can continue on another locality.
    inline auto simulations(conversation const& c)
    {
        return c.steps | std::views::filter([](step const& s) {
            return s.call.name == "run_simulation" && s.error.empty();
        });
    }

    // The number that the next simulation gets
    inline double next_result(conversation const& c)
    {
        return static_cast<double>(std::ranges::distance(simulations(c)));
    }

    // The arguments of the simulation that a call of read_value or find_step is
    // about, whose number is the call's first argument. If there is none,
    // returns nullptr and sets the error of the step.
    inline std::vector<double> const* find_simulation(
        conversation const& c, step& s)
    {
        auto all = simulations(c);
        double const number = s.call.arguments[0];
        auto const size = static_cast<std::size_t>(std::ranges::distance(all));
        if (!check_index(s, number, size, "there is no such result"))
            return nullptr;

        auto const it =
            std::ranges::next(all.begin(), static_cast<std::ptrdiff_t>(number));
        return &it->call.arguments;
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
