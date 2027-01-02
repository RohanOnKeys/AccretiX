//  Copyright (c) 2026-2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// A hub that stays: questions come one by one, from several clients at the same
// time, and it ends in an orderly way. With the scripted model.

#include <hpx/hpx.hpp>
#include <hpx/hpx_main.hpp>
#include <hpx/modules/testing.hpp>

#include "agents/conversation_store.hpp"
#include "agents/definition.hpp"
#include "agents/heat_agents.hpp"
#include "agents/hub.hpp"
#include "model/model.hpp"
#include "test_helpers.hpp"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using agents::test::new_model;
using agents::test::point_question;
using agents::test::search_question;

namespace {

    bool is_right(agents::outcome const& o)
    {
        return o.history.is_done() &&
            std::abs(o.history.answer() - agents::test::point_answer) <= 0.01;
    }

    // Runs on another locality, and stands for an agent that asks the hub
    bool ask_from_here(hpx::id_type const& hub)
    {
        return is_right(agents::hub(hub).ask(point_question).get());
    }
}    // namespace

HPX_PLAIN_ACTION(ask_from_here, ask_from_here_action)

namespace {

    // Each client asks its next question once it has the last answer. There are
    // more clients than agents.
    void test_clients()
    {
        agents::hub_options options;
        options.agents = 3;
        options.move_every = 2;
        agents::hub const hub = agents::create_hub(new_model(100), options);
        agents::agent_kind const kind = agents::rod_definition().kind();

        std::vector<hpx::future<std::size_t>> clients;
        for (std::size_t i = 0; i != 8; ++i)
        {
            clients.push_back(hpx::async([hub, kind]() {
                std::size_t n = 0;
                for (std::size_t q = 0; q != 5; ++q)
                    n += is_right(hub.ask(point_question, kind).get()) ? 1 : 0;
                return n;
            }));
        }
        for (auto& c : clients)
            HPX_TEST_EQ(c.get(), std::size_t(5));
        hub.finish().get();
    }

    // The kind of the agent comes with the question, or the model decides
    void test_kinds()
    {
        agents::hub const hub =
            agents::create_hub(new_model(), agents::hub_options{});

        agents::agent_kind const rod_kind = agents::rod_definition().kind();
        agents::outcome const chosen = hub.ask(point_question, rod_kind).get();
        HPX_TEST(is_right(chosen));
        HPX_TEST(chosen.routing.steps.empty());

        agents::outcome const decided = hub.ask(point_question).get();
        HPX_TEST(is_right(decided));
        HPX_TEST(!decided.routing.steps.empty());
        HPX_TEST_EQ(decided.history.kind.name, rod_kind.name);

        // A question that nobody understands doesn't harm the next one
        agents::outcome const unknown = hub.ask("Hello?", rod_kind).get();
        HPX_TEST(!is_right(unknown));
        HPX_TEST(is_right(hub.ask(point_question).get()));
        hub.finish().get();
    }

    // finish() waits for the answers, but not for whoever holds the futures,
    // and no question is taken after it.
    void test_finish()
    {
        agents::hub_options options;
        options.agents = 2;
        agents::model const m = new_model(1000);
        agents::hub const hub = agents::create_hub(m, options);
        agents::agent_kind const kind = agents::rod_definition().kind();

        std::vector<hpx::future<agents::outcome>> held;
        for (std::size_t i = 0; i != 4; ++i)
        {
            held.push_back(hub.ask(point_question, kind));
            // nobody waits for this one
            hub.ask(point_question, kind);
        }

        // The questions may still be on their way to the hub, which takes none
        // after finish(). So wait until each has made all its requests to the
        // model: the simulation, the value, and the answer.
        while (m.get_requests() != 8 * 3)
            hpx::this_thread::yield();
        hub.finish().get();

        for (auto& f : held)
            HPX_TEST(is_right(f.get()));

        HPX_TEST_THROW(hub.ask(point_question, kind).get(), hpx::exception);
        hub.finish().get();    // does nothing more
    }

    // A question of a coordinator is asked only once while the coordinator's
    // own question is open
    void test_keys()
    {
        agents::model const m = new_model(20000);    // 20 ms for each request
        agents::hub const hub = agents::create_hub(m, agents::hub_options{});
        agents::agent_kind const kind = agents::rod_definition().kind();

        // Stands for the coordinator's question: a search with many steps
        hpx::future<agents::outcome> owner = hub.ask(search_question, kind);

        // The hub numbers the questions from 1, in the order they reach it.
        // The asks are actions, which may overtake each other, so wait until
        // the owner has its number: it has one once its agent has asked the
        // model.
        while (m.get_requests() == 0)
            hpx::this_thread::sleep_for(std::chrono::milliseconds(1));
        agents::question_key const key{1, "ask_rod_agent: point 10"};
        hpx::future<agents::outcome> first = hub.ask(point_question, kind, key);
        hpx::future<agents::outcome> again = hub.ask(point_question, kind, key);
        agents::outcome const a = first.get();
        agents::outcome const b = again.get();
        HPX_TEST(is_right(a) && is_right(b));
        HPX_TEST_EQ(a.history.number, b.history.number);

        // Asked once: the owner is still open
        HPX_TEST(!owner.is_ready());
        HPX_TEST_EQ(hub.ask(point_question, kind, key).get().history.number,
            a.history.number);

        // Once the owner has its answer, the key is forgotten
        agents::outcome const o = owner.get();
        HPX_TEST_EQ(o.history.number, std::uint64_t(1));
        HPX_TEST(o.history.is_done());
        HPX_TEST_NEQ(hub.ask(point_question, kind, key).get().history.number,
            a.history.number);

        // A key of an owner that isn't open is ignored
        agents::question_key const unknown{1000, "anything"};
        HPX_TEST_NEQ(
            hub.ask(point_question, kind, unknown).get().history.number,
            hub.ask(point_question, kind, unknown).get().history.number);

        hub.finish().get();
    }

    // Questions numbered by whoever asks keep their numbers; the hub numbers
    // the others after them
    void test_numbered()
    {
        agents::hub_options options;
        options.numbered = 3;
        agents::model const m = new_model(20000);    // 20 ms for each request
        agents::hub const hub = agents::create_hub(m, options);
        agents::agent_kind const kind = agents::rod_definition().kind();

        // A search with many steps, open once its agent has asked the model
        // (as the owner in test_keys)
        hpx::future<agents::outcome> third =
            hub.ask(search_question, kind, {}, 3);
        while (m.get_requests() == 0)
            hpx::this_thread::sleep_for(std::chrono::milliseconds(1));

        // The number of an open question, or not one of the numbered ones
        HPX_TEST_THROW(
            hub.ask(point_question, kind, {}, 3).get(), hpx::exception);
        HPX_TEST_THROW(
            hub.ask(point_question, kind, {}, 4).get(), hpx::exception);

        agents::outcome const unnumbered = hub.ask(point_question, kind).get();
        HPX_TEST(is_right(unnumbered));
        HPX_TEST_EQ(unnumbered.history.number, std::uint64_t(4));

        agents::outcome const t = third.get();
        HPX_TEST(t.history.is_done());
        HPX_TEST_EQ(t.history.number, std::uint64_t(3));

        // A numbered conversation is asked once on each hub, also once it
        // has ended
        HPX_TEST_THROW(
            hub.ask(point_question, kind, {}, 3).get(), hpx::exception);
        HPX_TEST_EQ(hub.ask(point_question, kind, {}, 1).get().history.number,
            std::uint64_t(1));

        hub.finish().get();

        // All numbers are numbered ones: none is left for the hub
        agents::hub_options all;
        all.numbered = std::numeric_limits<std::uint64_t>::max();
        agents::hub const full = agents::create_hub(m, all);
        try
        {
            full.ask(point_question, kind).get();
            HPX_TEST(false);
        }
        catch (hpx::exception const& e)
        {
            HPX_TEST(agents::is_refused_question(e));
        }
        full.finish().get();
    }

    // The next conversation store may come from a checkpoint: the hub erases
    // the questions answered since, and writes the open ones there
    void test_next_store()
    {
        agents::hub_options options;
        options.numbered = 3;
        options.conversations.store =
            agents::create_conversation_store(hpx::find_here());
        agents::hub const hub = agents::create_hub(new_model(20000), options);
        agents::agent_kind const kind = agents::rod_definition().kind();
        hpx::future<agents::outcome> open =
            hub.ask(search_question, kind, {}, 3);
        HPX_TEST(is_right(hub.ask(point_question, kind, {}, 1).get()));

        agents::conversation_store const next(
            agents::create_conversation_store(hpx::find_here()));
        std::uint64_t const owner = next.claim().get();
        for (std::uint64_t const number : {1, 2, 3})
        {
            agents::conversation c;
            c.number = number;
            next.write(std::move(c), owner).get();
        }
        hub.replace_conversation_store(next.get_id(), 1).get();

        auto const has = [&next](std::uint64_t const number) {
            return next.read(number).get().number == number;
        };
        while (has(1))    // the test's time limit ends it
            hpx::this_thread::sleep_for(std::chrono::milliseconds(1));
        HPX_TEST(has(2));    // this hub wasn't asked it
        while (has(3) && next.read(3).get().steps.empty())
            hpx::this_thread::sleep_for(std::chrono::milliseconds(1));

        HPX_TEST(open.get().history.is_done());
        hub.finish().get();
        while (has(3))
            hpx::this_thread::sleep_for(std::chrono::milliseconds(1));
        HPX_TEST_EQ(next.stats().get().conversations, std::size_t(1));
    }

    // A kind that the hub doesn't know is an error of the one who asks
    void test_wrong_kind()
    {
        agents::hub const hub =
            agents::create_hub(new_model(), agents::hub_options{});
        HPX_TEST_THROW(
            hub.ask(point_question, agents::agent_kind{"pipe", 1}).get(),
            hpx::exception);
        agents::agent_kind other_version = agents::rod_definition().kind();
        ++other_version.version;
        HPX_TEST_THROW(
            hub.ask(point_question, other_version).get(), hpx::exception);
        HPX_TEST(is_right(hub.ask(point_question).get()));
        hub.finish().get();
    }

    // The future can live longer than the hub
    void test_destroyed()
    {
        agents::hub hub =
            agents::create_hub(new_model(1000), agents::hub_options{});
        hpx::future<agents::outcome> f =
            hub.ask(point_question, agents::rod_definition().kind());
        hub = agents::hub();
        HPX_TEST(is_right(f.get()));
    }

    // Asks the hub from another locality
    void test_remote()
    {
        agents::hub const hub =
            agents::create_hub(new_model(), agents::hub_options{});
        for (hpx::id_type const& where : hpx::find_remote_localities())
        {
            hpx::future<bool> f =
                hpx::async(ask_from_here_action(), where, hub.get_id());
            HPX_TEST(f.get());
        }
        hub.finish().get();
    }

    // Whether the question ended with the given error
    bool failed_with(hpx::future<agents::outcome> f, std::string const& why)
    {
        try
        {
            f.get();
            return false;
        }
        catch (std::exception const& e)
        {
            return std::string(e.what()).find(why) != std::string::npos;
        }
    }

    // The model is lost: the questions wait for the next one. If the hub
    // learns that there is none, they end with an error instead of waiting
    // forever, and so do later ones. A model that comes after all is an older
    // one, whose call was overtaken: it changes nothing.
    void test_no_next_model()
    {
        agents::hub const hub =
            agents::create_hub(new_model(), agents::hub_options{});
        agents::agent_kind const kind = agents::rod_definition().kind();
        agents::outcome const before = hub.ask(point_question, kind).get();
        HPX_TEST(is_right(before));

        hub.replace_model(agents::model(), hpx::invalid_id).get();
        // one that needs the model for its agent, one for its kind
        hpx::future<agents::outcome> with_kind = hub.ask(point_question, kind);
        hpx::future<agents::outcome> without = hub.ask(point_question);
        HPX_TEST(with_kind.wait_for(std::chrono::milliseconds(200)) ==
            hpx::future_status::timeout);
        HPX_TEST(!without.is_ready());

        hub.fail_model("no room for it").get();
        HPX_TEST(failed_with(std::move(with_kind), "no room for it"));
        HPX_TEST(failed_with(std::move(without), "no room for it"));
        HPX_TEST(failed_with(hub.ask(point_question, kind), "no room for it"));

        hub.replace_model(new_model(), hpx::invalid_id).get();
        HPX_TEST(failed_with(hub.ask(point_question, kind), "no room for it"));
        hub.finish().get();
    }

    // The model works longer on every request than the hub allows, as if it
    // hung, although all localities are there. The hub doesn't try it forever:
    // the question ends without an answer, but with the reason. The model has
    // one place, which the next agent gets only as the hub has cancelled the
    // request before.
    void test_hanging_step()
    {
        agents::hub_options options;
        options.step_timeout = std::chrono::seconds(1);
        agents::model const m = hpx::new_<agents::model>(
            hpx::find_here(), std::size_t(1), std::int64_t(60000000));
        agents::hub const hub = agents::create_hub(m, options);

        agents::outcome const o =
            hub.ask(point_question, agents::rod_definition().kind()).get();
        HPX_TEST(!o.history.is_done());
        HPX_TEST(o.history.steps.empty());
        HPX_TEST(o.failure.find("failed 3 times") != std::string::npos);
        HPX_TEST_EQ(o.reasons.size(), std::size_t(3));
        for (std::string const& reason : o.reasons)
            HPX_TEST(
                reason.find("the model takes longer") != std::string::npos);
        HPX_TEST_EQ(o.restored, std::size_t(2));
        HPX_TEST_EQ(m.get_requests(), std::size_t(3));
        hub.finish().get();
    }

    // A request that never ends has the only place of the model. The others
    // don't wait for it forever.
    void test_hanging_model()
    {
        agents::hub_options options;
        options.step_timeout = std::chrono::seconds(1);
        agents::model const m = hpx::new_<agents::model>(
            hpx::find_here(), std::size_t(1), std::int64_t(600000000));
        agents::hub const hub = agents::create_hub(m, options);
        agents::requester const other(1);
        hpx::future<std::vector<agents::tool_call>> const hangs =
            m.ask({agents::rod_definition().kind(), point_question, {}}, other);
        while (m.look(other).get().now == agents::request_state::phase::unknown)
            hpx::this_thread::sleep_for(std::chrono::milliseconds(1));

        agents::outcome const o =
            hub.ask(point_question, agents::rod_definition().kind()).get();
        HPX_TEST(o.failure.find("the model hangs") != std::string::npos);
        hub.finish().get();
        HPX_TEST(m.cancel(other).get());
        hangs.wait();
    }

    // Many more questions than the model has places: each step waits about 4 s,
    // which is longer than the hub allows for a step. As nothing hangs, no
    // agent is given up, and the model gets each request once.
    void test_overload()
    {
        agents::hub_options options;
        options.step_timeout = std::chrono::seconds(1);
        agents::model const m = hpx::new_<agents::model>(
            hpx::find_here(), std::size_t(2), std::int64_t(500000));
        agents::hub const hub = agents::create_hub(m, options);

        std::vector<hpx::future<agents::outcome>> answers;
        for (int i = 0; i != 16; ++i)
        {
            answers.push_back(
                hub.ask(point_question, agents::rod_definition().kind()));
        }
        for (hpx::future<agents::outcome>& f : answers)
        {
            agents::outcome const o = f.get();
            HPX_TEST(is_right(o));
            HPX_TEST_EQ(o.restored, std::size_t(0));
        }
        HPX_TEST_EQ(m.get_requests(), std::size_t(48));
        hub.finish().get();
    }

    // The tool of a coordinator waits for other agents, which takes three
    // requests of theirs. That is longer than any other tool may take, which is
    // at most twice the timeout. No agent is given up, as each request ends in
    // time.
    void test_coordinator()
    {
        agents::hub_options options;
        options.step_timeout = std::chrono::seconds(2);
        agents::model const m = hpx::new_<agents::model>(
            hpx::find_here(), std::size_t(2), std::int64_t(1500000));
        agents::hub const hub = agents::create_hub(m, options);

        // The first question of questions/both.txt
        agents::outcome const o =
            hub.ask(
                   "A rod has points 0 to 20. The left end has 80 degrees, the "
                   "right end 50, and the rest starts at 0. A plate has 16 x "
                   "16 "
                   "points, in rows and columns from 0 to 15. The upper edge "
                   "has"
                   " 0 degrees, the lower edge 40, the left edge 100 and the "
                   "right edge 30, and the rest starts at 0. After 180 steps, "
                   "how many degrees warmer is point 18 of the rod than row 5, "
                   "column 6 of the plate?",
                   agents::find_definition("coordinator")->kind())
                .get();
        HPX_TEST(o.history.is_done());
        HPX_TEST_LTE(std::abs(o.history.answer() - 5.17231), 0.01);
        HPX_TEST_EQ(o.restored, std::size_t(0));
        hub.finish().get();
    }
}    // namespace

int main()
{
    test_clients();
    test_kinds();
    test_finish();
    test_keys();
    test_numbered();
    test_next_store();
    test_wrong_kind();
    test_destroyed();
    test_remote();
    test_no_next_model();
    test_hanging_step();
    test_hanging_model();
    test_overload();
    test_coordinator();

    // Every hub releases its agents: no name of one is left
    HPX_TEST_EQ(agents::count_agent_names(), std::size_t(0));
    return hpx::util::report_errors();
}
