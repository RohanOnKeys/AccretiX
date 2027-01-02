//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The agents whose tools are written in Python, from the files that the
// configuration names: what the model reads about them, and their calls, right
// ones, wrong ones, failing ones, and many at the same time, and the data that
// they keep. With refused=TEXT, the files can't be used, and the error has this
// text.

#include <hpx/hpx.hpp>
#include <hpx/hpx_init.hpp>
#include <hpx/modules/testing.hpp>

#include "agents/agent_base.hpp"
#include "agents/conversation.hpp"
#include "agents/definition.hpp"
#include "agents/services.hpp"

#include <chrono>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

    agents::step call(char const* kind, char const* name,
        std::vector<double> numbers = {}, std::vector<std::string> texts = {})
    {
        agents::definition const* const d = agents::find_definition(kind);
        agents::services none;
        agents::conversation const c{d->kind(), "", {}};
        return agents::run_tool(
            *d, c, {name, std::move(numbers), std::move(texts)}, none);
    }

    void test_result(agents::step const& s, double const expected)
    {
        HPX_TEST_EQ(s.error, std::string());
        HPX_TEST_EQ(s.result, expected);
    }

    void test_error(agents::step const& s, std::string const& text)
    {
        std::cout << s.call.name << ": " << s.error << '\n';
        HPX_TEST(s.error.find(text) != std::string::npos);
        HPX_TEST_EQ(s.result, 0.0);
    }

    void test_definitions()
    {
        agents::definition const* const basic =
            agents::find_definition("basic_tool");
        HPX_TEST(basic != nullptr);
        HPX_TEST_EQ(std::string(basic->description),
            std::string("Add two numbers together."));
        HPX_TEST_LT(0u, basic->version);
        HPX_TEST(basic->find_tool("answer") != nullptr);

        agents::tool const* const sum = basic->find_tool("sum");
        HPX_TEST(sum != nullptr);
        HPX_TEST_EQ(sum->parameters.size(), std::size_t(2));
        HPX_TEST_EQ(
            std::string(sum->parameters[1].type), std::string("integer"));

        agents::definition const* const checks =
            agents::find_definition("checks");
        HPX_TEST(checks != nullptr);
        HPX_TEST(checks->version != basic->version);
        HPX_TEST(std::string(checks->description)
                     .find(R"(example: How often is "a" in "banana"?)") !=
            std::string::npos);
        auto const& p = checks->find_tool("count")->parameters;
        HPX_TEST_EQ(p.size(), std::size_t(4));
        HPX_TEST(p[0].is_text() && !p[1].is_text() && p[2].is_text());
        HPX_TEST_EQ(
            std::string(p[0].description), std::string("the text to look at"));
        HPX_TEST_EQ(std::string(p[1].description),
            std::string("how often it is repeated"));
        HPX_TEST_EQ(std::string(p[3].type), std::string("number"));

        HPX_TEST(checks->find_tool("count")->may_run_twice);
        HPX_TEST(!checks->find_tool("in_time")->may_run_twice);
        HPX_TEST(agents::must_announce(*checks, {"in_time", {1}}));
        HPX_TEST(!agents::must_announce(*checks, {"count", {}}));
        HPX_TEST(!agents::must_announce(*checks, {"no_such_tool", {}}));

        // multiply, which has two names in the file, and answer
        agents::definition const* const helper =
            agents::find_definition("uses_helper");
        HPX_TEST(helper != nullptr);
        HPX_TEST_EQ(helper->tools.size(), std::size_t(2));

        // The coordinator can ask them, and its model reads what a question
        // for them has to say
        agents::definition const* const coordinator =
            agents::find_definition("coordinator");
        HPX_TEST(coordinator != nullptr);
        agents::tool const* const ask =
            coordinator->find_tool("ask_checks_agent");
        HPX_TEST(ask != nullptr);
        HPX_TEST(std::string(ask->parameters.front().description)
                     .find("how often it is repeated") != std::string::npos);
        HPX_TEST(coordinator->find_tool("ask_basic_tool_agent") != nullptr);
    }

    void test_calls()
    {
        test_result(call("basic_tool", "sum", {1234, 4321}), 5555);
        test_result(call("checks", "count", {2, 0.5}, {"banana ", "an"}), 2.0);
        test_result(call("checks", "cached", {1}), 2);

        test_error(call("basic_tool", "sum", {1.5, 1}),
            "ValueError: a has to be a whole number");
        test_error(call("basic_tool", "sum", {1}), "number of arguments");
        test_error(call("checks", "fails"),
            "the tool has failed: ValueError: no such value");
        test_error(call("checks", "leaves"), "SystemExit: 3");
        test_error(call("checks", "infinite"), "isn't a number");
        test_error(call("checks", "deeper", {0}), "RecursionError");
        test_error(call("checks", "deeper_in_c", {0}), "RecursionError");

        // tools that use modules next to their files, with the same name
        test_result(call("uses_helper", "multiply", {3}), 3);
        test_result(call("uses_other_helper", "multiply", {3}), 6);

        // and Python goes on
        test_result(call("basic_tool", "sum", {1, 2}), 3);
    }

    // An agent whose tools are the methods of a class
    void test_data()
    {
        agents::definition const* const d =
            agents::find_definition("keeps_data");
        HPX_TEST(d != nullptr);

        // made of its tools: the class has no docstring of its own, only one
        // that Python makes
        HPX_TEST_EQ(std::string(d->description).find("The sum so far."), 0u);

        // a method without @tool isn't a tool, also if that of its base is one
        HPX_TEST(d->find_tool("total") != nullptr);
        HPX_TEST(d->find_tool("not_offered") == nullptr);
        HPX_TEST_EQ(d->find_tool("total")->parameters.size(), std::size_t(0));
        HPX_TEST_EQ(d->find_tool("add")->parameters.size(), std::size_t(1));

        agents::services none;
        agents::conversation c{d->kind(), "", {}};
        auto const next = [&](char const* name,
                              std::vector<double> numbers = {}) {
            c.add(agents::run_tool(*d, c, {name, std::move(numbers)}, none));
            HPX_TEST(c.steps.back().tool_data.empty());
            return c.steps.back();
        };

        test_result(next("add", {3}), 3);
        agents::conversation const early = c;
        test_result(next("add", {4}), 7);

        // a call that fails changes nothing
        test_error(next("add_and_fail", {10}), "ValueError: after the change");
        test_error(next("add_without_result", {10}), "isn't a number");
        test_error(next("keep_bytes", {65536}), "more than 65536");
        test_error(next("keep_lock"), "the agent's data can't be saved");
        test_error(next("keep_unreadable"), "the agent's data can't be saved");
        test_result(next("total"), 7);

        // almost as much as is allowed
        test_result(next("keep_bytes", {65000}), 65000);
        HPX_TEST_LT(std::size_t(65000), c.tool_data.size());
        HPX_TEST_LTE(c.tool_data.size(), std::size_t(65536));
        test_result(next("total"), 8);

        // the class of a module next to the file
        test_result(next("keep_pair", {1.5, 4}), 0);
        test_result(next("pair"), 6);

        // the data goes along with the conversation
        c = agents::from_saved_state<agents::conversation>(
            agents::to_saved_state(c.kind, c));
        test_result(next("pair"), 6);
        test_result(next("add", {1}), 9);

        // an earlier conversation goes on from its own data, and a new one
        // from the start
        c = early;
        test_result(next("total"), 3);
        c = {d->kind(), "", {}};
        test_result(next("total"), 0);

        // the first call changes a copy: neither one that fails nor another
        // agent changes what a new agent starts with
        c = {d->kind(), "", {}};
        test_error(next("extend", {1}), "ValueError: after the change");
        test_result(next("extend", {0}), 2);
        test_result(next("extend", {0}), 3);
        c = {d->kind(), "", {}};
        test_result(next("extend", {0}), 2);

        // an agent that is done needs no data
        HPX_TEST(!c.tool_data.empty());
        test_result(next("answer", {5}), 5);
        HPX_TEST(c.is_done() && c.tool_data.empty());
        c = {d->kind(), "", {}};

        // what keeping data costs
        for (double const size : {0., 60000.})
        {
            next("keep_bytes", {size});
            hpx::chrono::high_resolution_timer const timer;
            for (int i = 0; i != 1000; ++i)
                agents::run_tool(*d, c, {"total", {}}, none);
            std::cout << "a call with " << c.tool_data.size()
                      << " bytes of data: " << timer.elapsed() * 1e3 << " us\n";
        }
        hpx::chrono::high_resolution_timer const timer;
        for (int i = 0; i != 1000; ++i)
            call("basic_tool", "sum", {1, 2});
        std::cout << "a call without: " << timer.elapsed() * 1e3 << " us\n";
    }

    // Many agents at the same time, each with a sum of its own
    void test_data_at_the_same_time()
    {
        agents::definition const* const d =
            agents::find_definition("keeps_data");
        std::vector<hpx::future<double>> sums;
        for (int i = 0; i != 200; ++i)
        {
            sums.push_back(hpx::async([d, i] {
                agents::services none;
                agents::conversation c{d->kind(), "", {}};
                for (int n = 0; n != 10; ++n)
                {
                    c.add(agents::run_tool(
                        *d, c, {"add", {static_cast<double>(i)}}, none));
                }
                return c.steps.back().result;
            }));
        }
        for (int i = 0; i != 200; ++i)
            HPX_TEST_EQ(sums[static_cast<std::size_t>(i)].get(), 10.0 * i);
    }

    void test_at_the_same_time()
    {
        std::vector<hpx::future<agents::step>> calls;
        for (int i = 0; i != 2000; ++i)
        {
            calls.push_back(hpx::async([i] {
                return i % 10 == 0 ?
                    call("checks", "fails") :
                    call("basic_tool", "sum", {static_cast<double>(i), 1});
            }));
        }
        for (int i = 0; i != 2000; ++i)
        {
            agents::step const s = calls[static_cast<std::size_t>(i)].get();
            HPX_TEST_EQ(s.error.empty(), i % 10 != 0);
            HPX_TEST_EQ(s.result, i % 10 == 0 ? 0.0 : i + 1.0);
        }

        // how much of it really runs at the same time
        for (std::size_t const n :
            {std::size_t(1), hpx::get_num_worker_threads()})
        {
            hpx::chrono::high_resolution_timer const timer;
            std::vector<hpx::future<agents::step>> busy;
            for (std::size_t i = 0; i != n; ++i)
            {
                busy.push_back(hpx::async(
                    [] { return call("checks", "work", {1000000}); }));
            }
            for (hpx::future<agents::step>& s : busy)
                HPX_TEST(s.get().error.empty());
            std::cout << n << " calls at the same time: " << timer.elapsed()
                      << " s\n";
        }
    }

    // The last test: the late call keeps a worker thread until it ends
    void test_time_limit()
    {
        test_result(call("checks", "in_time", {1}), 2);
        test_error(call("checks", "too_slow"), "it took longer than 0.2 s");

        // the data of a late call doesn't reach the conversation, neither at
        // once nor when the call ends
        agents::definition const* const d =
            agents::find_definition("keeps_data");
        agents::services none;
        agents::conversation c{d->kind(), "", {}};
        c.add(agents::run_tool(*d, c, {"add", {3}}, none));
        c.add(agents::run_tool(*d, c, {"add_too_late", {10}}, none));
        test_error(c.steps.back(), "it took longer than 0.2 s");
        c.add(agents::run_tool(*d, c, {"add", {1}}, none));
        test_result(c.steps.back(), 4);
        hpx::this_thread::sleep_for(std::chrono::milliseconds(1500));
        c.add(agents::run_tool(*d, c, {"total", {}}, none));
        test_result(c.steps.back(), 4);
    }
}    // namespace

int hpx_main(hpx::program_options::variables_map& vm)
{
    std::string const refused = vm["refused"].as<std::string>();
    if (refused.empty())
    {
        test_definitions();
        test_calls();
        test_data();
        test_data_at_the_same_time();
        test_at_the_same_time();
        test_time_limit();
    }
    else
    {
        std::string error;
        try
        {
            agents::all_definitions();
        }
        catch (std::runtime_error const& e)
        {
            error = e.what();
        }
        std::cout << "refused: " << error << '\n';
        HPX_TEST(error.find(refused) != std::string::npos);
    }
    return hpx::finalize();
}

int main(int argc, char* argv[])
{
    hpx::program_options::options_description desc;
    desc.add_options()("refused",
        hpx::program_options::value<std::string>()->default_value(""),
        "the text of the error");
    hpx::init_params params;
    params.desc_cmdline = desc;
    HPX_TEST_EQ(hpx::init(argc, argv, params), 0);
    return hpx::util::report_errors();
}
