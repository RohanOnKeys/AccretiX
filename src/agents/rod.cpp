//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The agent that answers questions about a heated rod. Its simulation, and the
// kernels that run on the CPUs or on a Tensix core, are in simulation.hpp.

#include "agents/definition.hpp"
#include "agents/heat_agents.hpp"
#include "agents/tool_arguments.hpp"

#include "tools/simulation.hpp"

#include <cstdint>
#include <vector>

namespace agents {

    namespace {

        // The texts of the tools below have these numbers
        static_assert(rod_points == 21 && rod_steps == 2000);

        // The rod of a call of run_simulation. The simulation computes in
        // float, see simulation.hpp.
        rod make_rod(std::vector<double> const& a)
        {
            return {static_cast<float>(a[0]), static_cast<float>(a[1]),
                static_cast<float>(a[2])};
        }

        // Nothing is calculated yet, the rod only gets a number. The same rod
        // always gives the same temperatures, so read_value can calculate them
        // when they are needed.
        void run_simulation(conversation const& c, step& s, services&)
        {
            s.result = next_result(c);
        }

        void read_value(conversation const& c, step& s, services& available)
        {
            auto const& a = s.call.arguments;
            auto const* const simulation = find_simulation(c, s);
            if (simulation != nullptr && check_point(s, a[1], rod_points) &&
                check_step(s, a[2], rod_steps))
            {
                value_at const kernel{make_rod(*simulation),
                    static_cast<std::uint32_t>(a[1]),
                    static_cast<std::uint32_t>(a[2])};
                s.result = available.kernels.run(kernel, s);
            }
        }

        // The first step at which the point has reached the temperature, from
        // below or from above. A model can't search for it well by reading
        // values one by one.
        void find_step(conversation const& c, step& s, services& available)
        {
            auto const& a = s.call.arguments;
            auto const* const simulation = find_simulation(c, s);
            if (simulation != nullptr && check_point(s, a[1], rod_points))
            {
                first_step const kernel{make_rod(*simulation),
                    static_cast<std::uint32_t>(a[1]), static_cast<float>(a[2])};
                set_found_step(s, available.kernels.run(kernel, s));
            }
        }
    }    // namespace

    // The texts stay the same from one model to the next, so that the results
    // of different models can be compared.
    definition const& rod_definition()
    {
        static definition const rod = {
            .name = "rod",
            .version = 1,
            .description =
                "Answers questions about the temperatures along something "
                "long and thin, such as a rod, whose two ends, left and "
                "right, keep their temperature. A point has one number. How "
                "warm a point is after some steps, and when it reaches a "
                "temperature.",
            .instructions =
                "You answer questions about a heated rod. Use one tool at a "
                "time. First run a simulation, then read values from its "
                "result, then call answer. Never guess a temperature.",
            .tools = {{"run_simulation",
                          "Simulates a heated rod with points 0 to 20. The two "
                          "ends keep their temperature. Returns the id of the "
                          "result.",
                          {{"left", "number", "temperature of point 0"},
                              {"right", "number", "temperature of point 20"},
                              initial_parameter},
                          "result", -1, &run_simulation},
                {"read_value", read_value_text,
                    {result_parameter,
                        {"point", "integer", "0 to 20, the middle is 10"},
                        {"step", "integer", "time step, 0 to 2000"}},
                    "temperature", 2, &read_value},
                {"find_step", find_step_text,
                    {result_parameter,
                        {"point", "integer", "0 to 20, the middle is 10"},
                        temperature_parameter},
                    "step", -1, &find_step},
                answer_tool()},
            .question =
                "a complete question: the temperatures of the left end, the "
                "right end and the rest at the start, the point, and the step "
                "or the temperature",
        };
        return rod;
    }
}    // namespace agents
