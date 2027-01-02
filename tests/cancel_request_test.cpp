//  Copyright (c) 2026-2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Cancels requests to a language model with a KV store, while it reads the
// prompt and while it writes the reply: the place is free before the request
// would have ended, others go on, and the same request gets the right reply
// when it is asked again, with the conversation's cache from the store.
//
//    cancel_request_test --model-file=<file>

#include <hpx/hpx.hpp>
#include <hpx/hpx_init.hpp>
#include <hpx/modules/program_options.hpp>
#include <hpx/modules/testing.hpp>

#include "agents/conversation.hpp"
#include "model/kv_store_stats.hpp"
#include "model/language_model_options.hpp"
#include "model/model.hpp"
#include "model/request_queue.hpp"
#include "test_helpers.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

namespace {

    using phase = agents::request_state::phase;
    using std::chrono::steady_clock;

    agents::conversation question(std::uint64_t const number)
    {
        agents::conversation c{
            agents::rod_definition().kind(), agents::test::point_question, {}};
        c.number = number;
        return c;
    }

    // Waits until the model says this about the request, at most 5 minutes
    bool wait_for(
        agents::model const& m, agents::requester const& who, phase const p)
    {
        auto const until = steady_clock::now() + std::chrono::minutes(5);
        while (m.look(who).get().now != p)
        {
            if (steady_clock::now() > until)
                return false;
            hpx::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return true;
    }

    double ms(steady_clock::duration const d)
    {
        return std::chrono::duration<double, std::milli>(d).count();
    }

    agents::model new_language_model(
        std::string const& file, std::size_t const places)
    {
        agents::language_model_options options;
        options.path = file;
        options.places = places;
        options.threads = 1;
        options.kv_store = agents::create_kv_store_id(hpx::find_here());
        // not computed again, even if that is faster: the test looks for it
        options.restore = agents::kv_restore::from_store;
        return hpx::new_<agents::model>(hpx::find_here(), options);
    }

    // A conversation after its first step, for its second request
    agents::conversation second_step(
        agents::model const& m, std::uint64_t const number)
    {
        agents::conversation c = question(number);
        agents::tool_call const call = m.ask(c).get().front();
        c.add({.call = call, .result = 1, .error = {}});
        return c;
    }

    void test_one_place(std::string const& file)
    {
        agents::model const m = new_language_model(file, 1);
        std::uint64_t number = 1;

        // The second request, without cancelling: the shortest time of three
        std::string reply;
        steady_clock::duration whole = std::chrono::hours(1);
        for (int i = 0; i != 3; ++i)
        {
            agents::conversation const c = second_step(m, number++);
            auto const start = steady_clock::now();
            reply = m.ask(c).get().front().reply;
            whole = (std::min) (whole, steady_clock::now() - start);
        }
        HPX_TEST(!reply.empty());
        std::printf("one place, not cancelled: %s\n", reply.c_str());

        for (int const percent : {0, 50})
        {
            agents::conversation const c = second_step(m, number++);
            agents::conversation const other = question(number++);
            agents::requester const agent(number);
            agents::requester const other_agent(number + 1);
            hpx::future<std::vector<agents::tool_call>> cancelled =
                m.ask(c, agent);
            HPX_TEST(wait_for(m, agent, phase::working));
            auto const start = steady_clock::now();
            hpx::future<std::vector<agents::tool_call>> waits =
                m.ask(other, other_agent);
            HPX_TEST(wait_for(m, other_agent, phase::waiting));

            hpx::this_thread::sleep_until(start + whole * percent / 100);
            HPX_TEST(m.cancel(agent).get());
            HPX_TEST_THROW(cancelled.get(), std::exception);
            auto const ended = steady_clock::now() - start;
            std::printf("cancelled after %d %% of %.0f ms: ended after "
                        "%.0f ms\n",
                percent, ms(whole), ms(ended));

            // before it would have ended by itself
            HPX_TEST_LT(ms(ended), 0.9 * ms(whole));
            HPX_TEST(!waits.get().front().name.empty());

            // The engine has freed the cache of the conversation. The store has
            // its first step, so most of the prompt isn't computed again.
            std::int64_t const before =
                m.get_counts(0).get().counts.prompt_tokens;
            HPX_TEST_EQ(m.ask(c).get().front().reply, reply);
            std::int64_t const computed =
                m.get_counts(0).get().counts.prompt_tokens - before;
            std::printf("asked again: %lld tokens of the prompt computed\n",
                static_cast<long long>(computed));
            HPX_TEST_LT(computed, std::int64_t(300));
        }
        m.stop().get();
    }

    // The next request of the conversation starts while the cancelled one
    // still ends
    void test_two_places(std::string const& file)
    {
        agents::model const m = new_language_model(file, 2);
        agents::conversation const c = second_step(m, 1);
        agents::requester const agent(1);
        for (int const wait_ms : {0, 200})
        {
            hpx::future<std::vector<agents::tool_call>> cancelled =
                m.ask(c, agent);
            HPX_TEST(wait_for(m, agent, phase::working));
            hpx::this_thread::sleep_for(std::chrono::milliseconds(wait_ms));
            HPX_TEST(m.cancel(agent).get());
            hpx::future<std::vector<agents::tool_call>> again = m.ask(c);
            HPX_TEST_THROW(cancelled.get(), std::exception);

            // Not always the same one: the prompt may be computed in one or in
            // two pieces
            agents::tool_call const call = again.get().front();
            HPX_TEST(!call.name.empty() || !call.reply.empty());
        }
        m.stop().get();
    }
}    // namespace

int hpx_main(hpx::program_options::variables_map& vm)
{
    std::string const file = vm["model-file"].as<std::string>();
    test_one_place(file);
    test_two_places(file);
    return hpx::finalize();
}

int main(int argc, char* argv[])
{
    hpx::program_options::options_description options;
    options.add_options()("model-file",
        hpx::program_options::value<std::string>()->required(), "the model");
    hpx::init_params params;
    params.desc_cmdline = options;
    HPX_TEST_EQ(hpx::init(argc, argv, params), 0);
    return hpx::util::report_errors();
}
