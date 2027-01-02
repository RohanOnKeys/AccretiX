//  Copyright (c) 2026-2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/modules/distribution_policies.hpp>
#include <hpx/modules/errors.hpp>
#include <hpx/modules/format.hpp>
#include <hpx/modules/futures.hpp>
#include <hpx/modules/naming_base.hpp>
#include <hpx/modules/runtime_components.hpp>

#include "agents/coordinator.hpp"

#include "agents/agent.hpp"
#include "agents/conversation.hpp"
#include "agents/hub.hpp"
#include "agents/services.hpp"

#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace agents {

    namespace {

        // Asks an agent of another kind
        void ask(agent_kind const& kind, step& s, services& available)
        {
            if (!available.ask)
            {
                s.error = "there are no other agents to ask";
                return;
            }

            // This thread is suspended until the other agent is done.
            std::optional<double> answer;
            try
            {
                answer = available.ask(s.call.texts[0], kind).get();
            }
            catch (hpx::exception const& e)
            {
                // The hub refuses the question if it has no agents of the
                // other kind. That is the model's to know. Any other error is
                // a failure, after which the hub does this step again.
                if (!is_refused_question(e))
                    throw;
                s.error = e.what();
                return;
            }
            if (answer)
                s.result = *answer;
            else
                s.error = "the agent has found no answer to this question";
        }

        // Increased with every change of the coordinator itself that an older
        // conversation can't go on with, see definition::version
        constexpr std::uint32_t own_version = 2;

        // Goes on with a hash (FNV-1a). Not std::hash: the versions made of it
        // are saved, and compared between localities on different processors.
        std::uint32_t add_to_hash(
            std::uint32_t hash, std::string_view const text)
        {
            for (char const c : text)
                hash = (hash ^ static_cast<unsigned char>(c)) * 16777619u;
            return hash;
        }

        struct coordinator_factory : agent_factory_base
        {
            explicit coordinator_factory(
                std::vector<definition const*> const& kinds)
            {
                d_.name = coordinator_name;
                d_.description =
                    "Answers questions about two or more different things, by "
                    "asking the other agents about each of them. Not for a "
                    "question about only one thing, also not if it asks for "
                    "the difference between two values of that thing: the "
                    "agent for it answers that alone.";
                d_.instructions =
                    "You answer a question with the help of other agents. "
                    "Split the question into parts, and ask the right agent "
                    "for each part. Ask for all parts at once, with several "
                    "calls in the same reply: the agents then work at the "
                    "same time. Only a part that needs the answer to another "
                    "one is asked after it. Each agent sees only the question "
                    "that you give it: describe the thing it is about "
                    "completely, with all its numbers, then ask for one "
                    "value. Two parts that are compared ask the same about "
                    "two things. Example: \"How much later does A reach 5 "
                    "than B?\" has the parts \"When does A reach 5?\" and "
                    "\"When does B reach 5?\". Once you have all answers, "
                    "call answer, alone. How much more, warmer or larger A is "
                    "than B is the value of A minus the value of B. How much "
                    "less, colder or smaller A is than B is the value of B "
                    "minus the value of A. Either may be negative. Never "
                    "guess.";
                d_.coordinates = true;

                // sorted: the order of the kinds doesn't matter to a
                // conversation
                std::set<std::string> asked;
                for (definition const* const other : kinds)
                {
                    if (other->coordinates)
                        continue;
                    d_.tools.push_back(ask_tool(*other));
                    asked.insert(hpx::util::format(
                        "{} {}\n", other->name, other->version));
                }
                d_.tools.push_back(answer_tool());

                // A conversation only goes on with the same coordinator, and
                // the same agents to ask, in the same versions
                std::uint32_t version = add_to_hash(
                    2166136261u, hpx::util::format("{}\n", own_version));
                for (std::string const& kind : asked)
                    version = add_to_hash(version, kind);
                d_.version = version != 0 ? version : 1;    // 0 isn't one
            }

            std::vector<definition const*> get_definitions() const override
            {
                return {&d_};
            }

            hpx::future<hpx::id_type> create(
                hpx::named_target_distribution_policy const& where,
                conversation c, hpx::id_type const& model,
                hpx::id_type const& hub) const override
            {
                return hpx::new_<server::agent>(
                    where, std::move(c), model, hub);
            }

        private:
            tool ask_tool(definition const& other)
            {
                std::string const& name = texts_.emplace_back(
                    hpx::util::format("ask_{}_agent", other.name));
                std::string const& description =
                    texts_.emplace_back(hpx::util::format(
                        "Asks this agent one question, and returns its answer, "
                        "a number. {}",
                        other.description));
                char const* const question = other.question != nullptr ?
                    other.question :
                    "a complete question, with everything that the agent has "
                    "to know";

                // Not rounded: only the other kind knows how many decimals its
                // answers need
                return {name.c_str(), description.c_str(),
                    {{"question", "string", question}}, "answer", -1,
                    [kind = other.kind()](conversation const&, step& s,
                        services& available) { ask(kind, s, available); }};
            }

            std::deque<std::string> texts_;    // the definition points to them
            definition d_ = {};
        };
    }    // namespace

    std::shared_ptr<agent_factory_base> make_coordinator(
        std::vector<definition const*> const& kinds)
    {
        return std::make_shared<coordinator_factory>(kinds);
    }
}    // namespace agents
