//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The script of the rod (model/rod_script.cpp) with the wordings of the
// difference question it accepts: the one of questions/heat.txt, and others
// with other words between the step and the points. The script reads the two
// temperatures and answers with their difference.

#include <hpx/modules/testing.hpp>

#include "agents/conversation.hpp"
#include "model/scripts.hpp"

#include <cstddef>
#include <string>

namespace {

    // The step of a call with its result
    agents::step done(agents::tool_call const& call, double const result)
    {
        agents::step s;
        s.call = call;
        s.result = result;
        return s;
    }

    // The calls of the script for a difference question, from the
    // simulation to the answer, with the temperatures 30 and 12 read
    void test_difference(std::string const& question)
    {
        using agents::tool_call;

        agents::conversation c;
        c.question = "The left end has 100 degrees, the right end 0, and the "
                     "rest starts at 20 degrees. " +
            question;

        // the simulation first
        tool_call const simulate = agents::choose_next_rod_call(c);
        HPX_TEST_EQ(simulate.name, std::string("run_simulation"));
        c.steps.push_back(done(simulate, 0));

        // then the temperature of each point after 200 steps
        tool_call const first = agents::choose_next_rod_call(c);
        HPX_TEST_EQ(first.name, std::string("read_value"));
        HPX_TEST_EQ(first.arguments.size(), std::size_t(3));
        HPX_TEST_EQ(first.arguments[1], 3.0);
        HPX_TEST_EQ(first.arguments[2], 200.0);
        c.steps.push_back(done(first, 30));

        tool_call const second = agents::choose_next_rod_call(c);
        HPX_TEST_EQ(second.name, std::string("read_value"));
        HPX_TEST_EQ(second.arguments.size(), std::size_t(3));
        HPX_TEST_EQ(second.arguments[1], 11.0);
        HPX_TEST_EQ(second.arguments[2], 200.0);
        c.steps.push_back(done(second, 12));

        // and the difference
        tool_call const answer = agents::choose_next_rod_call(c);
        HPX_TEST_EQ(answer.name, std::string("answer"));
        HPX_TEST_EQ(answer.arguments.size(), std::size_t(1));
        HPX_TEST_EQ(answer.arguments[0], 18.0);
    }

    // A call that has failed is chosen again, and its result isn't used
    void test_failed_calls()
    {
        using agents::choose_next_call;

        agents::conversation c;
        c.kind.name = "rod";
        c.question = "The left end has 100 degrees, the right end 0, and the "
                     "rest starts at 20 degrees. What is the temperature of "
                     "point 10 after 200 steps?";

        for (double const result : {0.0, 42.0})
        {
            agents::tool_call const call = choose_next_call(c);
            agents::step failed = done(call, 7);
            failed.error = "the tool has failed";
            c.steps.push_back(failed);

            agents::tool_call const again = choose_next_call(c);
            HPX_TEST_EQ(again.name, call.name);
            HPX_TEST(again.arguments == call.arguments);
            c.steps.push_back(done(again, result));
        }

        agents::tool_call const answer = choose_next_call(c);
        HPX_TEST_EQ(answer.name, std::string("answer"));
        HPX_TEST_EQ(answer.arguments.size(), std::size_t(1));
        HPX_TEST_EQ(answer.arguments[0], 42.0);
    }
}    // namespace

int main()
{
    // the wording of questions/heat.txt
    test_difference(
        "After 200 steps, how many degrees warmer is point 3 than point 11?");

    // other words between the step and the points
    test_difference(
        "After 200 steps, how much warmer is point 3 than point 11?");

    test_failed_calls();

    return hpx::util::report_errors();
}
