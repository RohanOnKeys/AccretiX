//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The performance counters of the model (model/model_counters.hpp), with
// scripted models, which only count their requests: the numbers of a model that
// is replaced stay, and those of the last one are there after its end. What
// they do with the times of single requests, with made-up answers.
// model_counters_test.py has the counters of a language model.

#include <hpx/hpx.hpp>
#include <hpx/hpx_init.hpp>
#include <hpx/include/performance_counters.hpp>
#include <hpx/modules/testing.hpp>

#include "agents/conversation.hpp"
#include "model/model.hpp"
#include "model/model_counters.hpp"
#include "model/model_counts.hpp"
#include "model/model_totals.hpp"
#include "test_helpers.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

    using hpx::performance_counters::performance_counter;

    std::int64_t read(performance_counter const& counter, bool reset = false)
    {
        return counter.get_counter_value(hpx::launch::sync, reset)
            .get_value<std::int64_t>();
    }

    void ask(agents::model const& m, int const times)
    {
        agents::conversation const c{
            agents::rod_definition().kind(), agents::test::point_question, {}};
        for (int i = 0; i != times; ++i)
            m.ask(c).get();
    }

    void test_requests()
    {
        performance_counter const requests("/accretix/requests/completed");
        performance_counter const others("/accretix/requests/completed");
        HPX_TEST_EQ(read(requests), 0);    // there is no model yet

        agents::model first = agents::test::new_model();
        first.wait();
        agents::count_model(first);
        ask(first, 3);
        HPX_TEST_EQ(read(requests), 3);

        // the next model goes on from the last known number of the first one
        agents::model second = agents::test::new_model();
        second.wait();
        agents::count_model(second);
        HPX_TEST_EQ(read(requests), 3);
        ask(first, 1);    // nobody follows it any more
        ask(second, 2);
        HPX_TEST_EQ(read(requests), 5);

        // from a reset on, the counter starts again
        HPX_TEST_EQ(read(requests, true), 5);
        HPX_TEST_EQ(read(requests), 0);
        ask(second, 4);
        HPX_TEST_EQ(read(requests), 4);

        // the end, with the number that nobody has read before
        ask(second, 1);
        agents::finish_model_counts();
        ask(second, 1);
        HPX_TEST_EQ(read(requests), 5);
        HPX_TEST_EQ(read(others), read(requests));
    }

    // a model that can't be created has no numbers, and does no harm
    void test_no_model()
    {
        performance_counter const requests("/accretix/requests/completed");
        std::int64_t const before = read(requests);
        agents::count_model(
            agents::model(hpx::make_exceptional_future<hpx::id_type>(
                std::runtime_error("no model"))));
        HPX_TEST_EQ(read(requests), before);
        agents::finish_model_counts();
    }

    // Without a first token or any time, the averages and percentiles are 0
    void test_averages()
    {
        for (std::string const name : {"tokens/rate", "time/first-token",
                 "time/first-token-median", "time/first-token-99",
                 "time/waiting", "time/prompt", "time/next-token"})
        {
            HPX_TEST_EQ(read(performance_counter("/accretix/" + name)), 0);
        }
    }

    // What a model answers that has had requests with these times to the first
    // token, without the first known ones
    agents::model_report answer(
        std::vector<std::int64_t> const& times, std::int64_t const known)
    {
        auto const n = static_cast<std::int64_t>(times.size());
        return {.counts = {.revision = n,
                    .requests = n,
                    .active = 1,
                    .first_tokens = n},
            .first_token_us = {times.begin() + known, times.end()}};
    }

    std::vector<std::int64_t> all_times(agents::model_totals const& totals)
    {
        return totals.first_token_us(0, totals.sum().first_tokens);
    }

    // The times of single requests: each is there once, in whatever order the
    // answers of the models arrive
    void test_totals()
    {
        using times = std::vector<std::int64_t>;

        agents::model_totals totals;
        HPX_TEST(all_times(totals).empty());

        auto asked = totals.ask();
        HPX_TEST_EQ(asked.known, 0);
        totals.add_answer(asked, answer({30, 10}, asked.known));
        HPX_TEST(all_times(totals) == times({30, 10}));

        // only what is new
        asked = totals.ask();
        HPX_TEST_EQ(asked.known, 2);
        totals.add_answer(asked, answer({30, 10, 20}, asked.known));
        HPX_TEST(all_times(totals) == times({30, 10, 20}));

        // two answers to the same question: the later one is the second ...
        asked = totals.ask();
        totals.add_answer(asked, answer({30, 10, 20, 5}, asked.known));
        totals.add_answer(asked, answer({30, 10, 20, 5, 7}, asked.known));
        HPX_TEST(all_times(totals) == times({30, 10, 20, 5, 7}));

        // ... or the first, or both are the same
        asked = totals.ask();
        totals.add_answer(asked, answer({30, 10, 20, 5, 7, 8, 9}, asked.known));
        totals.add_answer(asked, answer({30, 10, 20, 5, 7, 8}, asked.known));
        totals.add_answer(asked, answer({30, 10, 20, 5, 7, 8, 9}, asked.known));
        HPX_TEST(all_times(totals) == times({30, 10, 20, 5, 7, 8, 9}));
        HPX_TEST_EQ(totals.sum().active, 1);

        // The next model starts from the beginning, and an answer of the one
        // before comes too late
        asked = totals.ask();
        totals.next_model();
        totals.add_answer(
            asked, answer({30, 10, 20, 5, 7, 8, 9, 4}, asked.known));
        HPX_TEST_EQ(totals.sum().first_tokens, 7);
        HPX_TEST_EQ(totals.sum().active, 0);

        asked = totals.ask();
        HPX_TEST_EQ(asked.known, 0);
        totals.add_answer(asked, answer({1, 2}, asked.known));
        HPX_TEST(all_times(totals) == times({30, 10, 20, 5, 7, 8, 9, 1, 2}));
        HPX_TEST_EQ(totals.sum().requests, 9);

        // the numbers of the device go on as well
        asked = totals.ask();
        agents::model_report with_device = answer({1, 2}, asked.known);
        with_device.counts.device = {.waiting_ns = 5, .on_host = 1};
        totals.add_answer(asked, with_device);
        totals.next_model();
        asked = totals.ask();
        with_device = answer({}, 0);
        with_device.counts.device = {.sending_ns = 2, .waiting_ns = 7};
        totals.add_answer(asked, with_device);
        HPX_TEST_EQ(totals.sum().device.sending_ns, 2);
        HPX_TEST_EQ(totals.sum().device.waiting_ns, 12);
        HPX_TEST_EQ(totals.sum().device.on_host, 1);

        // since a reset
        HPX_TEST(totals.first_token_us(6, 2) == times({9, 1}));
        HPX_TEST(totals.first_token_us(9, 0).empty());
    }

    void test_percentile()
    {
        using agents::percentile;

        HPX_TEST_EQ(percentile({}, 50), 0);
        HPX_TEST_EQ(percentile({7}, 50), 7);
        HPX_TEST_EQ(percentile({7}, 99), 7);
        HPX_TEST_EQ(percentile({9, 7}, 50), 7);
        HPX_TEST_EQ(percentile({9, 7}, 99), 9);
        HPX_TEST_EQ(percentile({9, 7, 8}, 50), 8);

        // from the largest to the smallest one
        std::vector<std::int64_t> values;
        for (std::int64_t i = 200; i != 0; --i)
            values.push_back(i);
        HPX_TEST_EQ(percentile(values, 50), 100);
        HPX_TEST_EQ(percentile(values, 99), 198);
        values.push_back(201);
        HPX_TEST_EQ(percentile(values, 50), 101);
        HPX_TEST_EQ(percentile(values, 99), 199);
    }
}    // namespace

int hpx_main()
{
    test_totals();
    test_percentile();
    test_requests();
    test_no_model();
    test_averages();
    return hpx::finalize();
}

int main(int argc, char** argv)
{
    hpx::register_pre_startup_function(&agents::install_model_counters);
    HPX_TEST_EQ(hpx::init(argc, argv), 0);
    return hpx::util::report_errors();
}
