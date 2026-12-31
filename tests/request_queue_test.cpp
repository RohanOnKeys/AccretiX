//  Copyright (c) 2026 TheHPXProject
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
#include <mutex>
#include <string>
#include <vector>

namespace {

    using agents::request_queue;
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
        request_queue queue(2);
        hpx::mutex mtx;
        std::vector<int> order;
        std::vector<hpx::future<void>> done;
        {
            request_queue::place const a = queue.enter("a");
            request_queue::place const b = queue.enter("b");
            HPX_TEST(queue.look("a").now == phase::working);

            for (int i = 0; i != 5; ++i)
            {
                done.push_back(hpx::async([&, i] {
                    request_queue::place const p =
                        queue.enter(std::to_string(i));
                    std::lock_guard<hpx::mutex> lock(mtx);
                    order.push_back(i);
                }));
                HPX_TEST(soon([&] {
                    return queue.waiting() == static_cast<std::size_t>(i) + 1;
                }));
                HPX_TEST(queue.look(std::to_string(i)).now == phase::waiting);
            }
            HPX_TEST(order.empty());
            HPX_TEST(queue.look("c").now == phase::unknown);

            // the time since it has its place, not since it was asked
            hpx::this_thread::sleep_for(20ms);
            HPX_TEST_LTE(std::int64_t(20000), queue.look("a").working_us);

            // The third one leaves, and never gets a place
            HPX_TEST_EQ(queue.cancel("2"), std::size_t(1));
            HPX_TEST(queue.look("2").now == phase::unknown);
            HPX_TEST_THROW(done[2].get(), agents::request_cancelled);
            HPX_TEST_EQ(queue.cancel("2"), std::size_t(0));
        }
        for (hpx::future<void>& f : done)
        {
            if (f.valid())
                f.get();
        }
        HPX_TEST_EQ(order.size(), std::size_t(4));
        HPX_TEST(queue.look("0").now == phase::unknown);

        // both places are free again
        request_queue::place const a = queue.enter("a");
        request_queue::place const b = queue.enter("b");
        HPX_TEST_EQ(queue.waiting(), std::size_t(0));
    }

    void test_one_after_the_other()
    {
        request_queue queue(1);
        std::vector<int> order;    // one place: nobody else writes to it
        std::vector<hpx::future<void>> done;
        {
            request_queue::place const a = queue.enter("a");
            for (int i = 0; i != 5; ++i)
            {
                done.push_back(hpx::async([&, i] {
                    request_queue::place const p = queue.enter("next");
                    order.push_back(i);
                }));
                HPX_TEST(soon([&] {
                    return queue.waiting() == static_cast<std::size_t>(i) + 1;
                }));
            }
        }
        hpx::wait_all(done);
        HPX_TEST(order == std::vector<int>({0, 1, 2, 3, 4}));
    }

    // It keeps its place until it has ended
    void test_cancel_working()
    {
        request_queue queue(1);
        hpx::future<void> next;
        {
            request_queue::place const a = queue.enter("a");
            next = hpx::async(
                [&] { request_queue::place const p = queue.enter("a"); });
            HPX_TEST(soon([&] { return queue.waiting() == 1; }));

            // both are requests of this conversation
            HPX_TEST_EQ(queue.cancel("a"), std::size_t(2));
            HPX_TEST(a.get_stop_token().stop_requested());
            HPX_TEST_THROW(next.get(), agents::request_cancelled);

            // The next agent asks again, before the old request has ended
            HPX_TEST(queue.look("a").now == phase::unknown);
            next = hpx::async([&] {
                request_queue::place const p = queue.enter("a");
                HPX_TEST(!p.get_stop_token().stop_requested());
            });
            HPX_TEST(soon([&] { return queue.waiting() == 1; }));
            HPX_TEST(queue.look("a").now == phase::waiting);
        }
        next.get();
    }

    void test_model()
    {
        // it would think for a minute
        agents::model const m = hpx::new_<agents::model>(
            hpx::find_here(), std::size_t(1), std::int64_t(60000000));
        agents::conversation first{
            agents::rod_definition().kind(), agents::test::point_question, {}};
        first.number = 1;
        agents::conversation second = first;
        second.number = 2;
        std::string const key1 = conversation_key(first);
        std::string const key2 = conversation_key(second);

        auto const start = std::chrono::steady_clock::now();
        hpx::future<agents::tool_call> a = m.ask(first);
        HPX_TEST(
            soon([&] { return m.look(key1).get().now == phase::working; }));
        hpx::future<agents::tool_call> b = m.ask(second);
        HPX_TEST(
            soon([&] { return m.look(key2).get().now == phase::waiting; }));

        HPX_TEST_EQ(m.cancel(key2).get(), std::size_t(1));
        HPX_TEST_THROW(b.get(), std::exception);
        HPX_TEST_EQ(m.cancel(key1).get(), std::size_t(1));
        HPX_TEST_THROW(a.get(), std::exception);

        // The model has never worked on the second one
        HPX_TEST_EQ(m.get_requests(), std::size_t(1));
        HPX_TEST(std::chrono::steady_clock::now() - start < 50s);
    }
}    // namespace

int hpx_main(int, char**)
{
    test_order();
    test_one_after_the_other();
    test_cancel_working();
    test_model();
    return hpx::finalize();
}

int main(int argc, char* argv[])
{
    HPX_TEST_EQ(hpx::init(argc, argv), 0);
    return hpx::util::report_errors();
}
