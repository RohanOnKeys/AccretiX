//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The agent that answers questions about a heated plate. Its simulation is in
// tools/plate.hpp, and runs on the CPUs or on a Tensix core as a whole.

#include "agents/definition.hpp"
#include "agents/heat_agents.hpp"
#include "agents/tool_arguments.hpp"

#include "tools/plate.hpp"

#include <cstdint>
#include <optional>
#include <vector>

namespace agents {

    namespace {

        // The texts of the tools below have these numbers
        static_assert(min_plate_points == 8 && max_plate_points == 128 &&
            plate_steps == 10000);

        // The plate of a call of run_simulation. The simulation computes in
        // float, see tools/plate.hpp.
        plate make_plate(std::vector<double> const& a)
        {
            return {static_cast<float>(a[0]), static_cast<float>(a[1]),
                static_cast<float>(a[2]), static_cast<float>(a[3]),
                static_cast<float>(a[4]), static_cast<std::uint32_t>(a[5])};
        }

        // The plate that a call of read_value or find_step is about. The call
        // has its number, a row and a column. If one of them is wrong, returns
        // nothing and sets the error of the step.
        std::optional<plate> find_plate(conversation const& c, step& s)
        {
            auto const* const simulation = find_simulation(c, s);
            if (simulation == nullptr)
                return std::nullopt;

            auto const& a = s.call.arguments;
            plate const p = make_plate(*simulation);
            if (!check_point(s, a[1], p.points) ||
                !check_point(s, a[2], p.points))
                return std::nullopt;
            return p;
        }

        // Nothing is calculated yet, the plate only gets a number
        void run_simulation(conversation const& c, step& s, services&)
        {
            double const points = s.call.arguments[5];
            if (!is_index(points, max_plate_points + 1) ||
                points < min_plate_points)
                s.error = "a plate has 8 to 128 points along each edge";
            else
                s.result = next_result(c);
        }

        void read_value(conversation const& c, step& s, services& available)
        {
            auto const& a = s.call.arguments;
            auto const p = find_plate(c, s);
            if (p && check_step(s, a[3], plate_steps))
            {
                plate_value_at const simulation{*p,
                    static_cast<std::uint32_t>(a[1]),
                    static_cast<std::uint32_t>(a[2]),
                    static_cast<std::uint32_t>(a[3])};
                s.result = available.kernels.run(simulation, s);
            }
        }

        void find_step(conversation const& c, step& s, services& available)
        {
            auto const& a = s.call.arguments;
            if (auto const p = find_plate(c, s))
            {
                plate_first_step const simulation{*p,
                    static_cast<std::uint32_t>(a[1]),
                    static_cast<std::uint32_t>(a[2]), static_cast<float>(a[3])};
                set_found_step(s, available.kernels.run(simulation, s));
            }
        }
    }    // namespace

    // As for the rod, the texts stay the same from one model to the next.
    definition const& plate_definition()
    {
        static constexpr parameter row_parameter = {
            "row", "integer", "from 0, the upper edge"};
        static constexpr parameter column_parameter = {
            "column", "integer", "from 0, the left edge"};

        static definition const plate = {
            .name = "plate",
            .version = 1,
            .description =
                "Answers questions about the temperatures on something flat "
                "and square, such as a plate, whose four edges, upper, "
                "lower, left and right, keep their temperature. A point has "
                "a row and a column. How warm a point is after some steps, "
                "and when it reaches a temperature.",
            .instructions =
                "You answer questions about a heated square plate. Use one "
                "tool at a time. First run a simulation, then read values "
                "from its result, then call answer. Never guess a "
                "temperature.",
            .tools =
                {{"run_simulation",
                     "Simulates a heated square plate. The four edges keep "
                     "their temperature. Returns the id of the result.",
                     {{"upper", "number",
                          "temperature of the upper edge, row 0"},
                         {"lower", "number",
                             "temperature of the lower edge, the last row"},
                         {"left", "number",
                             "temperature of the left edge, column 0"},
                         {"right", "number",
                             "temperature of the right edge, the last column"},
                         initial_parameter,
                         {"points", "integer",
                             "number of rows, and of columns, 8 to 128"}},
                     "result", -1, &run_simulation},
                    {"read_value", read_value_text,
                        {result_parameter, row_parameter, column_parameter,
                            {"step", "integer", "time step, 0 to 10000"}},
                        "temperature", 2, &read_value},
                    {"find_step", find_step_text,
                        {result_parameter, row_parameter, column_parameter,
                            temperature_parameter},
                        "step", -1, &find_step},
                    answer_tool()},
            .question =
                "a complete question: the number of points, the temperatures "
                "of the upper, lower, left and right edge and the rest at the "
                "start, the row and the column, and the step or the "
                "temperature",
        };
        return plate;
    }
}    // namespace agents
