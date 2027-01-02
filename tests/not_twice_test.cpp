//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// A tool that must not run twice doesn't, whenever its agent, its hub or the
// conversation store is lost, unless the model calls it again. The tool is that
// of python/not_twice.py, whose result is how often it has run for a point. The
// scripted model calls a tool again if there was an error, and answers with the
// result.

#include <hpx/hpx.hpp>
#include <hpx/hpx_main.hpp>
#include <hpx/modules/format.hpp>
#include <hpx/modules/testing.hpp>

#include "agents/conversation.hpp"
#include "agents/conversation_store.hpp"
#include "agents/definition.hpp"
#include "agents/hub.hpp"
#include "test_helpers.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

using agents::test::new_model;

namespace {

    agents::agent_kind kind()
    {
        return agents::find_definition("not_twice")->kind();
    }

    // Each test has a point of its own
    std::string question(int const point, int const seconds = 0)
    {
        return hpx::util::format(
            "The left end has 50 degrees, the right end 0, and the rest starts "
            "at 0. What is the temperature of point {} after {} steps?",
            point, seconds);
    }

    bool has_error(agents::step const& s, char const* const text)
    {
        return s.call.name == "read_value" && s.result == 0 &&
            s.error.find(text) != std::string::npos;
    }

    // Lost after every step, also between the announcement of the call and the
    // call: it hasn't run then, so the next agent makes it
    void test_lost_before()
    {
        agents::hub_options options;
        options.lose_every = 1;
        agents::hub const hub = agents::create_hub(new_model(), options);
        agents::outcome const o = hub.ask(question(1), kind()).get();
        HPX_TEST(o.history.is_done());
        HPX_TEST_EQ(o.history.steps.size(), std::size_t(3));
        HPX_TEST_EQ(o.history.answer(), 1.0);
        HPX_TEST_LT(std::size_t(2), o.restored);
        hub.finish().get();
    }

    // The hub gives the agent up while the tool runs, after twice the timeout.
    // The first run is the first agent's, the second one what the model has
    // asked for.
    void test_lost_meanwhile()
    {
        agents::hub_options options;
        options.step_timeout = std::chrono::seconds(2);
        agents::hub const hub = agents::create_hub(new_model(), options);
        agents::outcome const o = hub.ask(question(2, 7), kind()).get();
        HPX_TEST(o.history.is_done());
        HPX_TEST(o.failure.empty());
        HPX_TEST_EQ(o.restored, std::size_t(1));
        HPX_TEST_EQ(o.history.steps.size(), std::size_t(4));
        if (o.history.steps.size() == 4)
        {
            HPX_TEST(has_error(o.history.steps[1], "isn't known"));
            HPX_TEST_EQ(o.history.answer(), 2.0);
        }
        hub.finish().get();
    }

    // A hub finds the call that a lost one had announced
    void test_lost_hub()
    {
        agents::hub_options options;
        options.numbered = 1;
        options.conversations.store =
            agents::create_conversation_store(hpx::find_here());
        agents::conversation_store const store(options.conversations.store);

        agents::conversation c{kind(), question(3), {}};
        c.number = 1;
        agents::step simulation;
        simulation.call = {"run_simulation", {50, 0, 0}};
        c.add(std::move(simulation));
        c.announced = {"read_value", {0, 3, 0}};
        store.write(c, store.claim().get()).get();
        HPX_TEST(store.read(1).get().has_announced());

        agents::hub const hub = agents::create_hub(new_model(), options);
        agents::outcome const o = hub.ask(question(3), kind(), {}, 1).get();
        HPX_TEST_EQ(o.continued, std::size_t(1));
        HPX_TEST(o.history.is_done());
        HPX_TEST_EQ(o.history.steps.size(), std::size_t(4));
        if (o.history.steps.size() == 4)
        {
            HPX_TEST(has_error(o.history.steps[1], "isn't known"));
            HPX_TEST_EQ(o.history.answer(), 1.0);
        }
        hub.finish().get();
    }

    // The store belongs to another hub, which couldn't know of the call: the
    // tool doesn't run
    void test_not_saved()
    {
        agents::hub_options options;
        options.numbered = 1;
        options.max_steps = 2;
        options.step_timeout = std::chrono::seconds(2);
        options.conversations.store =
            agents::create_conversation_store(hpx::find_here());
        agents::hub const hub = agents::create_hub(new_model(), options);
        hub.get_id();    // waits until the hub is there, and has the store
        std::uint64_t const other =
            agents::conversation_store(options.conversations.store)
                .claim()
                .get();
        HPX_TEST_EQ(other, std::uint64_t(2));

        agents::outcome const o = hub.ask(question(4), kind(), {}, 1).get();
        HPX_TEST(!o.history.is_done());
        HPX_TEST_EQ(o.history.steps.size(), std::size_t(2));
        if (o.history.steps.size() == 2)
            HPX_TEST(has_error(o.history.steps[1], "wasn't run"));
        hub.finish().get();

        // the first run is this one
        agents::hub const next =
            agents::create_hub(new_model(), agents::hub_options{});
        HPX_TEST_EQ(next.ask(question(4), kind()).get().history.answer(), 1.0);
        next.finish().get();
    }
}    // namespace

int main()
{
    test_lost_before();
    test_lost_meanwhile();
    test_lost_hub();
    test_not_saved();
    return hpx::util::report_errors();
}
