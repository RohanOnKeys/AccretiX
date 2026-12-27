//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "model/scripts.hpp"

#include "agents/conversation.hpp"
#include "model/find_numbers.hpp"
#include "model/script_support.hpp"
#include "tools/simulation.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <ranges>
#include <string>

namespace agents {

    namespace {

        // the temperature of a point at a step, of simulation 0
        tool_call read(double const point, double const step)
        {
            return {"read_value", {0, point, step}};
        }

        // Finds the first step at which the middle has reached a temperature.
        // The middle gets warmer all the time, so each value that is read rules
        // out half of the remaining steps. What is known so far is in the
        // conversation.
        tool_call search(conversation const& c, double const temperature)
        {
            double too_early = -1;    // the last step known to be colder
            double late_enough = rod_steps;    // the first one known to be warm
            for (step const& s :
                c.steps | std::views::filter([](step const& taken) {
                    return taken.call.name == "read_value";
                }))
            {
                double const n = s.call.arguments[2];
                if (s.result >= temperature)
                    late_enough = (std::min) (late_enough, n);
                else
                    too_early = (std::max) (too_early, n);
            }
            if (late_enough - too_early <= 1)
                return detail::answer(late_enough);
            return read(
                rod_points / 2, std::floor((too_early + late_enough) / 2));
        }
    }    // namespace

    tool_call choose_next_rod_call(conversation const& c)
    {
        // The first step is the same for all questions: simulate the rod.
        std::string const& q = c.question;
        if (c.steps.empty())
        {
            auto const ends =
                find_numbers(q, "left end has # degrees, the right end #");
            auto const initial = find_numbers(q, "rest starts at #");
            if (ends.size() == 2 && initial.size() == 1)
                return {"run_simulation", {ends[0], ends[1], initial[0]}};
            return detail::give_up();
        }

        // The rest depends on the kind of the question. There are three.
        std::size_t const reads = detail::calls_after_simulation(c);

        // "What is the temperature of point 10 after 200 steps?"
        if (auto const v = find_numbers(q, "temperature of point # after #");
            v.size() == 2)
        {
            if (reads == 0)
                return read(v[0], v[1]);
            return detail::answer(c.steps[1].result);
        }

        // "After 200 steps, how many degrees warmer is point 3 than point 11?"
        // The step and the two points are found apart, so that any words may
        // stand between them ("how much warmer is ...").
        if (auto const after = find_numbers(q, "After # steps");
            after.size() == 1)
        {
            if (auto const points = find_numbers(q, "point # than point #");
                points.size() == 2)
            {
                if (reads < 2)
                    return read(points[reads], after[0]);
                return detail::answer(c.steps[1].result - c.steps[2].result);
            }
        }

        // "After how many steps does the middle reach 20 degrees?"
        if (auto const v = find_numbers(q, "middle reach #"); v.size() == 1)
            return search(c, v[0]);

        return detail::give_up();
    }
}    // namespace agents
