//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The agent that asks others: with the scripted model it divides all questions
// of both.txt right, its agents give the right partial answers, and it makes the
// right answer of them. The hub is replaced by a function that runs the other
// agents here.
//
//   coordinator_test --questions=<both.txt>

#include <hpx/hpx.hpp>
#include <hpx/hpx_init.hpp>
#include <hpx/modules/format.hpp>
#include <hpx/modules/testing.hpp>

#include "agents/coordinator.hpp"
#include "agents/definition.hpp"
#include "agents/heat_agents.hpp"
#include "agents/questions.hpp"
#include "agents/router.hpp"
#include "agents/services.hpp"
#include "model/scripts.hpp"

#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace agents;

namespace {

    // the one that the program makes, for all kinds of agents it has found
    definition const& coordinator_definition()
    {
        return *find_definition("coordinator");
    }

    // what an agent does, with the scripted model
    conversation run(definition const& d, std::string const& question,
        services& available, std::size_t const max_steps = 30)
    {
        conversation c{d.kind(), question, {}};
        while (!c.is_done() && c.steps.size() != max_steps)
            c.steps.push_back(run_tool(d, c, choose_next_call(c), available));
        return c;
    }

    // what the hub does with a question of an agent
    hpx::future<std::optional<double>> ask(
        std::string const& question, agent_kind const& kind)
    {
        return hpx::async([question, kind]() -> std::optional<double> {
            services available;
            conversation const c =
                run(get_definition(kind), question, available);
            if (c.is_done())
                return c.answer();
            return std::nullopt;
        });
    }

    void test_questions(std::vector<known_question> const& tasks)
    {
        HPX_TEST_EQ(tasks.size(), std::size_t(12));
        for (known_question const& t : tasks)
        {
            HPX_TEST_EQ(t.kind, std::string(coordinator_definition().name));
            HPX_TEST_EQ(t.parts.size(), std::size_t(2));
            if (t.parts.size() != 2)
                continue;

            // the model gives it to the coordinator
            conversation const routing = route(t.question, &choose_next_call);
            HPX_TEST(get_decision(routing) == &coordinator_definition());

            services available;
            available.ask = &ask;
            conversation const c =
                run(coordinator_definition(), t.question, available);
            HPX_TEST(c.is_done());
            if (!c.is_done())
                continue;
            HPX_TEST_LTE(std::abs(c.answer() - t.right), t.error);

            // both agents were asked once, first the one for the rod
            HPX_TEST_EQ(c.steps.size(), std::size_t(3));
            HPX_TEST_EQ(c.steps[0].call.name, std::string("ask_rod_agent"));
            HPX_TEST_EQ(c.steps[1].call.name, std::string("ask_plate_agent"));
            HPX_TEST_LTE(std::abs(c.steps[0].result - t.parts[0]), 0.01);
            HPX_TEST_LTE(std::abs(c.steps[1].result - t.parts[1]), 0.01);
        }
    }

    void test_errors()
    {
        definition const& d = coordinator_definition();
        HPX_TEST(d.coordinates);
        HPX_TEST(!rod_definition().coordinates);

        conversation const c{d.kind(), "", {}};
        tool_call const call{"ask_rod_agent", {}, {"How warm is it?"}};

        // no hub
        services available;
        HPX_TEST(!run_tool(d, c, call, available).error.empty());

        // the other agent finds no answer: the model sees that
        available.ask = [](std::string const&, agent_kind const&) {
            return hpx::make_ready_future(std::optional<double>());
        };
        HPX_TEST(!run_tool(d, c, call, available).error.empty());

        // it was asked, but without a question
        HPX_TEST(!run_tool(d, c, {"ask_rod_agent", {}, {""}}, available)
                .error.empty());

        // the hub refuses the question, as it has no agents of that kind: the
        // model sees that, too
        available.ask = [](std::string const&, agent_kind const&) {
            return hpx::make_exceptional_future<std::optional<double>>(
                hpx::exception(hpx::error::version_unknown, "no such agents"));
        };
        HPX_TEST(run_tool(d, c, call, available).error.find("no such agents") !=
            std::string::npos);

        // the hub is lost: that isn't an error of the model
        available.ask = [](std::string const&, agent_kind const&) {
            return hpx::make_exceptional_future<std::optional<double>>(
                std::runtime_error("lost"));
        };
        HPX_TEST_THROW(run_tool(d, c, call, available), std::runtime_error);

        // it can't ask itself, but all others
        HPX_TEST(d.find_tool("ask_coordinator_agent") == nullptr);
        HPX_TEST_EQ(d.tools.size(), all_definitions().size());
        for (definition const* const other : all_definitions())
        {
            HPX_TEST(other == &d ||
                d.find_tool(hpx::util::format("ask_{}_agent", other->name)) !=
                    nullptr);
        }

        // a question the script doesn't know, which ends after the plate's
        // start: it gives up
        conversation const cut{d.kind(),
            "A rod has its ends at 0 and 100, the rest starts at 0. A plate "
            "has its edges at 100, the rest starts at 20",
            {}};
        tool_call const gives_up = choose_next_call(cut);
        HPX_TEST_EQ(gives_up.name, std::string("answer"));
        HPX_TEST(gives_up.arguments == std::vector<double>{0.0});
    }

    // The coordinator of any kinds: here of one that the program doesn't have,
    // and of another one that asks others itself
    void test_other_kinds()
    {
        definition const tide = {"tide", 7, "Knows the tides.", "", {}, false,
            "the harbor and the hour"};
        definition const quiet = {"quiet", 1, "Says little.", "", {}};
        definition const asks = {"asks", 1, "Asks.", "", {}, true};

        auto const made = make_coordinator({&tide, &quiet, &asks});
        definition const& d = *made->get_definitions().front();
        HPX_TEST(d.coordinates);
        HPX_TEST_EQ(d.tools.size(), std::size_t(3));    // with answer
        HPX_TEST(d.find_tool("ask_asks_agent") == nullptr);

        // the model reads what the agent is for, and what it has to be told
        tool const* const t = d.find_tool("ask_tide_agent");
        HPX_TEST(t != nullptr);
        if (t == nullptr)
            return;
        HPX_TEST(std::string(t->description).find("Knows the tides.") !=
            std::string::npos);
        HPX_TEST_EQ(std::string(t->parameters.front().description),
            std::string("the harbor and the hour"));

        // the answer isn't rounded for the model: it may be a small number
        HPX_TEST_LT(t->decimals, 0);

        // a kind that doesn't say what it has to be told
        tool const* const plain = d.find_tool("ask_quiet_agent");
        HPX_TEST(plain != nullptr &&
            std::string(plain->parameters.front().description)
                .starts_with("a complete question"));

        // it asks that kind, in that version
        services available;
        available.ask = [](std::string const& question, agent_kind const& k) {
            HPX_TEST_EQ(question, std::string("When is high tide?"));
            HPX_TEST_EQ(k.name, std::string("tide"));
            HPX_TEST_EQ(k.version, 7u);
            return hpx::make_ready_future(std::optional<double>(12.5));
        };
        step const s = run_tool(d, {d.kind(), "", {}},
            {"ask_tide_agent", {}, {"When is high tide?"}}, available);
        HPX_TEST(s.error.empty());
        HPX_TEST_EQ(s.result, 12.5);

        // The same kind can be asked about several things in one
        // conversation: each question reaches an agent, with its own answer
        available.ask = [](std::string const& question, agent_kind const& k) {
            HPX_TEST_EQ(k.name, std::string("tide"));
            return hpx::make_ready_future(std::optional<double>(
                question == "When is high tide in Brest?" ? 4.0 : 11.0));
        };
        conversation c{d.kind(), "How much later is it in Hamburg?", {}};
        for (char const* const question :
            {"When is high tide in Brest?", "When is high tide in Hamburg?"})
        {
            c.steps.push_back(
                run_tool(d, c, {"ask_tide_agent", {}, {question}}, available));
            HPX_TEST(c.steps.back().error.empty());
        }
        HPX_TEST_EQ(c.steps[0].result, 4.0);
        HPX_TEST_EQ(c.steps[1].result, 11.0);

        // Conversations only go on with the same agents to ask: the version
        // depends on them, and on nothing else
        auto const version = [](std::vector<definition const*> const& kinds) {
            return make_coordinator(kinds)->get_definitions().front()->version;
        };
        definition newer = tide;
        newer.version = 8;
        HPX_TEST_EQ(version({&tide, &quiet}), d.version);
        HPX_TEST_EQ(version({&quiet, &asks, &tide}), d.version);
        HPX_TEST_NEQ(version({&newer, &quiet}), d.version);
        HPX_TEST_NEQ(version({&tide}), d.version);
    }
}    // namespace

int hpx_main(hpx::program_options::variables_map& vm)
{
    test_questions(read_questions(vm["questions"].as<std::string>()));
    test_errors();
    test_other_kinds();
    return hpx::finalize();
}

int main(int argc, char* argv[])
{
    hpx::program_options::options_description desc("coordinator_test");
    desc.add_options()("questions",
        hpx::program_options::value<std::string>()->required(),
        "the file with the questions");

    hpx::init_params params;
    params.desc_cmdline = desc;
    HPX_TEST_EQ(hpx::init(argc, argv, params), 0);
    return hpx::util::report_errors();
}
