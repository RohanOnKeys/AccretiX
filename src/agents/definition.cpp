//  Copyright (c) 2026-2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/modules/assertion.hpp>
#include <hpx/modules/async_combinators.hpp>
#include <hpx/modules/async_local.hpp>
#include <hpx/modules/errors.hpp>
#include <hpx/modules/format.hpp>
#include <hpx/modules/futures.hpp>
#include <hpx/modules/ini.hpp>
#include <hpx/modules/runtime_distributed.hpp>
#include <hpx/modules/runtime_local.hpp>
#include <hpx/modules/synchronization.hpp>
#include <hpx/modules/threading_base.hpp>

#include "agents/agent_factory.hpp"
#include "agents/coordinator.hpp"
#include "agents/definition.hpp"
#include "agents/router.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace agents {

    tool const* definition::find_tool(std::string_view const name) const
    {
        auto const it = std::ranges::find(tools, name, &tool::name);
        return it == tools.end() ? nullptr : &*it;
    }

    tool answer_tool()
    {
        return {"answer", "Gives the final answer to the question.",
            {{"value", "number", "the answer"}}, "value", -1,
            [](conversation const&, step& s, services&) {
                s.result = s.call.arguments[0];
            }};
    }

    namespace {

        // All kinds of agents: the plugins the runtime has loaded whose names
        // have agent_plugin_prefix (agent_factory.hpp), and the coordinator.
        struct loaded_kinds
        {
            // The sections are sorted by their names, so the order is the
            // same on all localities that have the same plugins (the router
            // lists them in this order). The coordinator comes first.
            std::vector<definition const*> definitions;

            // by the names of the kinds
            std::map<std::string, std::shared_ptr<agent_factory_base>,
                std::less<>>
                factories;
        };

        loaded_kinds load_kinds()
        {
            loaded_kinds kinds;

            // Without any plugin, the configuration has no section
            // hpx.plugins, and get_section throws instead of returning
            // nullptr.
            hpx::util::section const& config = hpx::get_runtime().get_config();
            if (!config.has_section("hpx.plugins"))
                return kinds;
            hpx::util::section const* plugins =
                config.get_section("hpx.plugins");

            std::string_view const prefix = agent_plugin_prefix;
            for (auto const& [name, section] : plugins->get_sections())
            {
                if (!name.starts_with(prefix))
                    continue;

                // A disabled plugin has no factory: its kind isn't there. The
                // runtime loaded all plugins when it started; this only looks
                // at those with the prefix.
                hpx::error_code ec(hpx::throwmode::lightweight);
                if (!hpx::get_plugin_factory(name, ec))
                    continue;

                // A plugin with the prefix that isn't a kind of agents is an
                // error of whoever built it: this throws bad_plugin_type.
                auto factory =
                    hpx::get_plugin_factory<agent_factory_base>(name);

                for (definition const* d : factory->get_definitions())
                {
                    // The router's name is taken: the hub and the model would
                    // take such an agent's conversation for the router's.
                    if (std::string_view(d->name) == router_name)
                    {
                        throw std::runtime_error(hpx::util::format(
                            "the plugin '{}' has the agent '{}', a name the "
                            "routing has (router.hpp)",
                            name, d->name));
                    }
                    // The coordinator's as well, also if there is none: a file
                    // with Python tools would stop working as soon as there is
                    // a second kind.
                    if (std::string_view(d->name) == coordinator_name)
                    {
                        throw std::runtime_error(hpx::util::format(
                            "the plugin '{}' has the agent '{}', the name of "
                            "AccretiX's own agent that asks the others "
                            "(coordinator.hpp)",
                            name, d->name));
                    }
                    if (!kinds.factories.emplace(d->name, factory).second)
                    {
                        throw std::runtime_error(hpx::util::format(
                            "the plugin '{}' has the agent '{}', which another "
                            "one has already",
                            name, d->name));
                    }
                    kinds.definitions.push_back(d);
                }
            }

            // The coordinator can ask all others that don't coordinate
            // themselves, so it is made last. With only one of them there is
            // nothing to split.
            if (std::ranges::count(
                    kinds.definitions, false, &definition::coordinates) < 2)
            {
                return kinds;
            }
            auto coordinator = make_coordinator(kinds.definitions);
            definition const* const d = coordinator->get_definitions().front();
            kinds.factories.emplace(d->name, std::move(coordinator));

            // first, before those that it asks
            kinds.definitions.insert(kinds.definitions.begin(), d);
            return kinds;
        }

        // Once, when it is first needed: the runtime loads the plugins when
        // it starts, and doesn't load others later.
        //
        // Not as the initializer of a static variable: the runtime's lookup of
        // a plugin takes a lock that can suspend this HPX thread, and another
        // HPX thread on the same worker that waited for the initialization of
        // the static would block the worker's OS thread. hpx::call_once
        // suspends the HPX threads that wait instead.
        loaded_kinds const& all_kinds()
        {
            static hpx::once_flag loaded;
            static std::optional<loaded_kinds> kinds;
            hpx::call_once(loaded, [] { kinds = load_kinds(); });
            return *kinds;
        }
    }    // namespace

    std::vector<definition const*> const& all_definitions()
    {
        return all_kinds().definitions;
    }

    agent_factory_base const& get_agent_factory(agent_kind const& kind)
    {
        // checks the name and the version
        get_definition(kind);

        // The router has a definition, but isn't a plugin. No agent is
        // created for it: the hub runs it (see router.hpp).
        auto const& factories = all_kinds().factories;
        auto const it = factories.find(kind.name);
        if (it == factories.end())
        {
            throw std::runtime_error(hpx::util::format(
                "this program can't create agents '{}'", kind.name));
        }
        return *it->second;
    }

    definition const* find_definition(std::string_view const name)
    {
        auto const& all = all_definitions();
        auto const it = std::ranges::find(all, name, &definition::name);
        return it == all.end() ? nullptr : *it;
    }

    definition const& get_definition(agent_kind const& kind)
    {
        definition const* const d = kind.name == router_name ?
            &router_definition() :
            find_definition(kind.name);
        if (d == nullptr)
        {
            throw std::runtime_error(
                hpx::util::format("this program has no agent '{}'", kind.name));
        }
        if (d->version != kind.version)
        {
            throw std::runtime_error(hpx::util::format(
                "the agent '{}' has version {}, but this program has version "
                "{}",
                kind.name, kind.version, d->version));
        }
        return *d;
    }

    namespace {

        // Runs the tool on a thread of its own, and waits for it no longer than
        // its limit. Throws what the tool throws, or that it took too long.
        void run_with_limit(
            tool const& t, conversation const& c, step& s, services& available)
        {
            // All that the tool uses. It may still run when the agent has gone
            // on, has moved or is gone, so it shares nothing with it.
            struct tool_run
            {
                hpx::function<void(conversation const&, step&, services&)> run;
                conversation c;
                step s;
                services available;
            };
            auto const r = std::make_shared<tool_run>(
                tool_run{t.run, c, s, std::move(available)});
            available = services();

            hpx::future<void> done = hpx::async(hpx::annotated_function(
                [r] { r->run(r->c, r->s, r->available); }, "run tool"));
            if (done.wait_for(t.time_limit) == hpx::future_status::timeout)
            {
                throw std::runtime_error(
                    hpx::util::format("it took longer than {:g} s{}",
                        std::chrono::duration<double>(t.time_limit).count(),
                        t.may_run_twice ? "" :
                                          ", and may still be running: don't "
                                          "call it again if that could do "
                                          "harm"));
            }

            // the tool has ended, also if it has thrown
            available = std::move(r->available);
            done.get();
            s = std::move(r->s);
        }
    }    // namespace

    bool must_announce(definition const& d, tool_call const& call)
    {
        tool const* const t = d.find_tool(call.name);
        return t != nullptr && !t->may_run_twice && !d.coordinates;
    }

    step run_tool(definition const& d, conversation const& c, tool_call call,
        services& available)
    {
        step s;
        s.call = std::move(call);

        // not a number or infinite: no tool can use that
        if (!std::ranges::all_of(s.call.arguments,
                [](double const value) { return std::isfinite(value); }))
        {
            s.error = "an argument is not a number";
            return s;
        }

        // empty is what a model has left out
        if (std::ranges::any_of(s.call.texts,
                [](std::string const& text) { return text.empty(); }))
        {
            s.error = "a text is missing";
            return s;
        }

        // the right number of texts and of numbers
        auto const fits = [&s](tool const& t) {
            auto const texts = static_cast<std::size_t>(
                std::ranges::count_if(t.parameters, &parameter::is_text));
            return s.call.texts.size() == texts &&
                s.call.arguments.size() == t.parameters.size() - texts;
        };

        tool const* const t = d.find_tool(s.call.name);
        if (t == nullptr || !fits(*t))
        {
            s.error = hpx::util::format(
                "there is no tool {} with this number of arguments",
                s.call.name);
            return s;
        }

        try
        {
            if (t->time_limit.count() > 0 && !d.coordinates)
                run_with_limit(*t, c, s, available);
            else
                t->run(c, s, available);
        }
        catch (std::exception const& e)
        {
            // asking another agent has failed, not the tool
            if (d.coordinates)
                throw;

            // the tool may have set these before
            s.result = 0;
            s.tool_data.clear();
            s.error = hpx::util::format("the tool has failed: {}", e.what());
        }
        return s;
    }

    std::vector<step> run_tools(definition const& d, conversation const& c,
        std::vector<tool_call> calls, services& available)
    {
        std::vector<step> steps;
        steps.reserve(calls.size());
        if (calls.size() == 1)
        {
            steps.push_back(
                run_tool(d, c, std::move(calls.front()), available));
            return steps;
        }
        HPX_ASSERT(d.coordinates);

        // Each call on a thread of its own, which is suspended while the other
        // agent works. They only read what they share: the tools of such an
        // agent ask others, and have no time limit (see run_tool).
        std::vector<hpx::future<step>> running;
        running.reserve(calls.size());
        for (tool_call& call : calls)
        {
            if (call.name == "answer")
            {
                step refused;
                refused.call = std::move(call);
                refused.error =
                    "answer has to be called alone, once the results of the "
                    "other calls are known";
                running.push_back(hpx::make_ready_future(std::move(refused)));
                continue;
            }
            running.push_back(hpx::async(hpx::annotated_function(
                [&d, &c, &call, &available] {
                    return run_tool(d, c, std::move(call), available);
                },
                "ask agent")));
        }

        // All of them, also if one has failed: the others use the arguments of
        // this function
        hpx::wait_all_nothrow(running);

        for (hpx::future<step>& f : running)
        {
            steps.push_back(f.get());
            steps.back().same_reply = steps.size() != 1;
        }
        return steps;
    }
}    // namespace agents
