//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// An agent takes a Tensix core at its first call of a kernel, and gives it back
// when it is stopped: another agent can have the core then. In ttsim, with a
// pool of one core and the scripted model.

#include <hpx/hpx.hpp>
#include <hpx/modules/testing.hpp>

#include "agents/agent.hpp"
#include "agents/agent_base.hpp"
#include "agents/conversation.hpp"
#include "model/model.hpp"
#include "tensix/setup.hpp"
#include "test_helpers.hpp"
#include "ttsim.hpp"

#include <cstddef>
#include <string>

using agents::test::new_model;
using agents::test::ttsim_pool;

namespace {

    // the script reads one value for this question, so the second step runs a
    // kernel
    agents::agent new_agent(agents::model const& m)
    {
        return agents::test::new_rod_agent(m, agents::test::point_question);
    }

    // Simulates the rod and reads a value. Returns where the kernel ran.
    agents::kernel_side read_value(agents::agent const& a)
    {
        a.do_step().get();
        agents::conversation const c = a.do_step().get();
        HPX_TEST_EQ(c.steps.size(), std::size_t(2));
        HPX_TEST(c.steps.back().error.empty());
        return c.steps.back().kernel;
    }

    void test_stop(std::string const& ttsim)
    {
        // every kernel runs on the Tensix core, if the agent has one
        agents::tensix::set_force_tensix(true);
        ttsim_pool const pool(ttsim, {{1, 2}});

        agents::model const m = new_model();

        agents::agent const first = new_agent(m);
        HPX_TEST(read_value(first) == agents::kernel_side::tensix);

        // the first agent has the only core
        agents::agent const second = new_agent(m);
        HPX_TEST(read_value(second) == agents::kernel_side::cpus);

        // The first agent still exists, but has given back the core
        agents::agent_base(first.get_id()).stop().get();
        agents::agent const third = new_agent(m);
        HPX_TEST(read_value(third) == agents::kernel_side::tensix);

        // and has nothing left to give back
        agents::agent_base(first.get_id()).stop().get();
        HPX_TEST_EQ(pool->counts().leases, std::size_t(2));
        HPX_TEST_EQ(pool->counts().retired, std::size_t(0));

        agents::agent_base(third.get_id()).stop().get();
    }
}    // namespace

int main(int argc, char* argv[])
{
    return agents::test::run_ttsim_test(
        argc, argv, [](hpx::program_options::variables_map const& vm) {
            test_stop(vm["ttsim"].as<std::string>());
        });
}
