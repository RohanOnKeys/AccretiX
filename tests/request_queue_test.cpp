//  Copyright (c) 2026-2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The queue of the requests to a model (model/request_queue.hpp): the order in
// which they get a place, what it knows about them, and cancelling them. Then
// the same with the scripted model, which nobody has to wait for after that.

#include <hpx/hpx.hpp>
#include <hpx/hpx_init.hpp>
#include <hpx/modules/testing.hpp>

#include "agents/conversation.hpp"
#include "model/model.hpp"
#include "model/request_queue.hpp"
#include "test_helpers.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <vector>

namespace {

    using agents::request_queue;
    using agents::requester;
    using phase = agents::request_state::phase;
    using namespace std::chrono_literals;

    // Waits until the condition holds, at most 20 s
    template <typename F>
    bool soon(F const& condition)
    {
        auto const until = std::chrono::steady_clock::now() + 20s;
        while (!condition())
        {
            if (std::chrono::steady_clock::now() > until)
                return false;
            hpx::this_thread::sleep_for(1ms);
        }
        return true;
    }

    void test_order()
    {
        request_queue queue(1);
        std::vector<int> order;    // one place: nobody else writes to it
        std::vector<hpx::future<void>> done;
        requester const first(100);
        std::int64_t unchanged_us = 0;
        {
            request_queue::place const a = queue.enter(first);
            HPX_TEST(queue.look(first).now == phase::working);
            for (int i = 0; i != 5; ++i)
            {
                done.push_back(hpx::async([&, i] {
                    request_queue::place const p =
                        queue.enter(requester(i + 1));
                    order.push_back(i);
                }));
                HPX_TEST(soon([&] {
                    return queue.waiting() == static_cast<std::size_t>(i) + 1;
                }));
                HPX_TEST(queue.look(requester(i + 1)).now == phase::waiting);
            }
            HPX_TEST(queue.look(requester(50)).now == phase::unknown);

            // The time since it has its place, and since anything has changed
            hpx::this_thread::sleep_for(200ms);
            HPX_TEST_LTE(std::int64_t(200000), queue.look(first).working_us);
            unchanged_us = queue.look(requester(1)).unchanged_us;
            HPX_TEST_LTE(std::int64_t(200000), unchanged_us);

            // The third one leaves, and never gets a place
            HPX_TEST(queue.cancel(requester(3)));
            HPX_TEST(queue.look(requester(3)).now == phase::unknown);
            HPX_TEST_THROW(done[2].get(), agents::request_cancelled);
            HPX_TEST(!queue.cancel(requester(3)));
        }
        for (hpx::future<void>& f : done)
        {
            if (f.valid())
                f.get();
        }
        HPX_TEST(order == std::vector<int>({0, 1, 3, 4}));
        HPX_TEST(queue.look(requester(1)).now == phase::unknown);

        // the place is free again
        request_queue::place const a = queue.enter(first);
        HPX_TEST_EQ(queue.waiting(), std::size_t(0));
        HPX_TEST_LT(queue.look(first).unchanged_us, unchanged_us);
    }

    // It keeps its place until it has ended, and the next agent waits for that
    void test_cancel_working()
    {
        request_queue queue(1);
        requester const old(1);
        requester const next(2);
        hpx::future<void> done;
        {
            request_queue::place const a = queue.enter(old);
            HPX_TEST(queue.cancel(old));
            HPX_TEST(a.get_stop_token().stop_requested());
            HPX_TEST(queue.look(old).now == phase::unknown);
            HPX_TEST(!queue.cancel(old));

            done = hpx::async([&] {
                request_queue::place const p = queue.enter(next);
                HPX_TEST(!p.get_stop_token().stop_requested());
            });
            HPX_TEST(soon([&] { return queue.waiting() == 1; }));
            HPX_TEST(!queue.cancel(old));
            HPX_TEST(queue.look(next).now == phase::waiting);
        }
        done.get();
    }

    // Nobody can ask about a request without a requester, or cancel it
    void test_nobody()
    {
        request_queue queue(1);
        request_queue::place const a = queue.enter(requester());
        HPX_TEST(queue.look(requester()).now == phase::unknown);
        HPX_TEST(!queue.cancel(requester()));
        HPX_TEST(!a.get_stop_token().stop_requested());
    }

    void test_model()
    {
        // it would think for a minute
        agents::model const m = hpx::new_<agents::model>(
            hpx::find_here(), std::size_t(1), std::int64_t(60000000));
        agents::conversation const c{
            agents::rod_definition().kind(), agents::test::point_question, {}};
        requester const first(1);
        requester const second(2);

        auto const start = std::chrono::steady_clock::now();
        hpx::future<std::vector<agents::tool_call>> a = m.ask(c, first);
        HPX_TEST(
            soon([&] { return m.look(first).get().now == phase::working; }));
        hpx::future<std::vector<agents::tool_call>> b = m.ask(c, second);
        HPX_TEST(
            soon([&] { return m.look(second).get().now == phase::waiting; }));

        HPX_TEST(m.cancel(second).get());
        HPX_TEST_THROW(b.get(), std::exception);
        HPX_TEST(m.cancel(first).get());
        HPX_TEST_THROW(a.get(), std::exception);

        // The model has never worked on the second one
        HPX_TEST_EQ(m.get_requests(), std::size_t(1));
        HPX_TEST(std::chrono::steady_clock::now() - start < 50s);
    }
}    // namespace

int hpx_main(int, char**)
{
    test_order();
    test_cancel_working();
    test_nobody();
    test_model();
    return hpx::finalize();
}

int main(int argc, char* argv[])
{
    HPX_TEST_EQ(hpx::init(argc, argv), 0);
    return hpx::util::report_errors();
}
