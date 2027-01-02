//  Copyright (c) 2026-2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "model/scripts.hpp"

#include <hpx/modules/format.hpp>

#include "agents/conversation.hpp"
#include "model/find_numbers.hpp"
#include "model/script_support.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace agents {

    namespace {

        // The questions for the other agents, in the words their scripts
        // know. The numbers of the questions are all whole.
        std::string rod_reads(double const point, double const step)
        {
            return hpx::util::format(
                "What is the temperature of point {} after {} steps?",
                std::lround(point), std::lround(step));
        }

        std::string plate_reads(
            double const row, double const column, double const step)
        {
            return hpx::util::format(
                "What is the temperature at row {}, column {} after {} steps?",
                std::lround(row), std::lround(column), std::lround(step));
        }

        std::string rod_reaches(double const temperature)
        {
            return hpx::util::format(
                "After how many steps does the middle reach {} degrees?",
                std::lround(temperature));
        }

        std::string plate_reaches(
            double const row, double const column, double const temperature)
        {
            return hpx::util::format(
                "After how many steps does row {}, column {} reach {} degrees?",
                std::lround(row), std::lround(column),
                std::lround(temperature));
        }
    }    // namespace

    std::vector<tool_call> choose_next_coordinator_calls(conversation const& c)
    {
        // "A rod has ... starts at 0. A plate has ... starts at 20. <question>"
        std::string_view const q = c.question;
        std::size_t const plate = q.find("A plate has");
        std::size_t const last = q.rfind("the rest starts at ");
        if (plate == std::string_view::npos || last == std::string_view::npos)
            return {detail::give_up()};
        std::size_t const end = q.find(". ", last);
        if (end == std::string_view::npos)
            return {detail::give_up()};
        std::size_t const question = end + 2;

        std::string ask_rod(q.substr(0, plate));
        std::string ask_plate(q.substr(plate, question - plate));

        // "After 200 steps, how many degrees warmer is point 5 of the rod than
        // row 5, column 10 of the plate?"
        if (auto const v = find_numbers(q,
                "After # steps, how many degrees warmer is point # of the rod "
                "than row #, column # of the plate");
            v.size() == 4)
        {
            ask_rod += rod_reads(v[1], v[0]);
            ask_plate += plate_reads(v[2], v[3], v[0]);
        }
        // "How many degrees warmer is point 5 of the rod after 200 steps than
        // row 5, column 10 of the plate after 100 steps?"
        else if (auto const w = find_numbers(q,
                     "warmer is point # of the rod after # steps than row #, "
                     "column # of the plate after # steps");
            w.size() == 5)
        {
            ask_rod += rod_reads(w[0], w[1]);
            ask_plate += plate_reads(w[2], w[3], w[4]);
        }
        // "How many steps later does the middle of the rod reach 20 degrees
        // than row 5, column 10 of the plate?"
        else if (auto const t = find_numbers(q,
                     "later does the middle of the rod reach # degrees than "
                     "row #, column # of the plate");
            t.size() == 3)
        {
            ask_rod += rod_reaches(t[0]);
            ask_plate += plate_reaches(t[1], t[2], t[0]);
        }
        else
        {
            return {detail::give_up()};
        }

        // The results there are, in any order: one of the two may have failed
        auto const result_of = [&c](char const* tool) {
            return std::ranges::find_if(c.steps, [tool](step const& s) {
                return s.error.empty() && s.call.name == tool;
            });
        };
        auto const rod = result_of("ask_rod_agent");
        auto const of_plate = result_of("ask_plate_agent");

        std::vector<tool_call> calls;
        if (rod == c.steps.end())
            calls.push_back({"ask_rod_agent", {}, {ask_rod}});
        if (of_plate == c.steps.end())
            calls.push_back({"ask_plate_agent", {}, {ask_plate}});
        if (calls.empty())
            calls.push_back(detail::answer(rod->result - of_plate->result));
        return calls;
    }
}    // namespace agents
