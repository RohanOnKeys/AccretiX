//  Copyright (c) 2026-2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// What makes one kind of agent different from another: its instructions, and
// the tools it has. All agents that ask the model are the same component (see
// agent.hpp), and each has one of these definitions. So a new kind of agent is
// a new definition, and needs no new component.
//
// Definitions come from the plugin libraries of the kinds (see
// agent_factory.hpp), from Python files, or are made of the others (see
// coordinator.hpp). All localities load the same ones. Only their names and
// versions are sent or saved, never the functions.

#pragma once

#include <hpx/modules/functional.hpp>

#include "agents/conversation.hpp"
#include "agents/export_definitions.hpp"
#include "agents/services.hpp"

#include <chrono>
#include <cstdint>
#include <string_view>
#include <vector>

namespace agents {

    // A parameter of a tool, as the model sees it. The type is one of JSON
    // schema: "number", "integer" or "string".
    struct parameter
    {
        char const* name;
        char const* type;
        char const* description;

        // whether it takes a text, otherwise it takes a number
        bool is_text() const
        {
            return std::string_view(type) == "string";
        }
    };

    // A tool: what the model reads about it, and the function that runs it.
    // The names, descriptions and types are what MCP (the Model Context
    // Protocol) needs to describe a tool, too.
    struct tool
    {
        char const* name;
        char const* description;

        // in the order of tool_call::arguments and tool_call::texts
        std::vector<parameter> parameters;

        // What the result is called when the model gets it, and to how many
        // decimals it is rounded then (negative: not at all). The agent keeps
        // the exact value.
        char const* result_name;
        int decimals;

        // Runs the tool, for a conversation, with its new step: sets the
        // result or the error of the step, whose call has the right number of
        // arguments, all of them finite, and of texts, none of them empty. The
        // conversation has the steps before this one, and the data that the
        // agent's tools have kept (tool_data). A tool that changes that data
        // sets it in the step.
        //
        // A wrong call must not throw: the model sees the error, and can try
        // again. What a tool throws means that it has failed (see run_tool).
        hpx::function<void(conversation const&, step&, services&)> run;

        // How long the agent waits for the tool, 0: without a limit. After
        // that the step has an error, and the agent goes on. The tool can't be
        // ended: it runs on, with data of its own, and its result is dropped.
        // So this is only for tools that may be called again although an
        // earlier call still runs. Not used for an agent that asks others
        // (definition::coordinates).
        //
        // The agent can only go on if a worker thread is free: a tool that
        // computes, or blocks its thread, keeps one until it ends. The limit
        // also counts the time until a worker thread starts the tool: on a busy
        // locality it can be too late before it has begun, and still runs then.
        std::chrono::milliseconds time_limit{0};

        // Whether the tool may run again for the same call, if its agent is
        // lost before the hub has the result. Not if it changes something that
        // a second run would spoil. Then the hub hears of the call before the
        // tool runs, which takes one more message to the agent, and after a
        // loss the model reads that nobody knows whether the tool has run. It
        // can decide to call it again, AccretiX doesn't. Not used for an agent
        // that asks others (definition::coordinates).
        bool may_run_twice = true;
    };

    // A kind of agent
    struct definition
    {
        // Identifies the definition, also in saved conversations
        char const* name;

        // From 1. Increased with every change that an agent with an older
        // conversation can't go on with, for instance if a tool gets other
        // parameters or its result another meaning. Every agent carries it
        // (agent_kind), and is only continued with the same version.
        std::uint32_t version;

        // What the agent can do. For others: whoever chooses an agent for a
        // question reads this. The agent's own model doesn't. It should say
        // how to recognize such a question by more than one word: with "a
        // heated rod" alone, a model gave questions about a bar to the plate.
        char const* description;

        // Tells the agent's own model what to do
        char const* instructions;

        std::vector<tool> tools;

        // Whether its tools ask other agents. Such an agent mostly waits for
        // them, so the hub doesn't count it among those that work at the same
        // time: it would take the places of the agents it waits for. Its model
        // may call several tools in one reply, which run at the same time (see
        // run_tools).
        bool coordinates = false;

        // What a question for such an agent has to say, for the model of an
        // agent that asks it (see coordinator.hpp): it sees nothing else.
        // nullptr: nothing in particular.
        char const* question = nullptr;

        // The name and the version, for the conversations of new agents
        agent_kind kind() const
        {
            return {name, version};
        }

        // The tool with this name, or nullptr
        ACCRETIX_EXPORT tool const* find_tool(std::string_view name) const;
    };

    // The tool that ends an agent. All agents need it, as conversation::is_done
    // looks for it.
    ACCRETIX_EXPORT tool answer_tool();

    // All kinds of agents that answer questions, and the one with this name, or
    // nullptr
    ACCRETIX_EXPORT std::vector<definition const*> const& all_definitions();
    ACCRETIX_EXPORT definition const* find_definition(std::string_view name);

    // The definition of an agent, or that of the routing (router.hpp). Throws
    // std::runtime_error if this program has none with this name, or has it in
    // another version. The hub refuses a question for such an agent (see
    // is_refused_question in hub.hpp).
    ACCRETIX_EXPORT definition const& get_definition(agent_kind const& kind);

    // Runs the tool that the model has asked for, and returns the step with its
    // result.
    //
    // A wrong call doesn't throw, as it isn't an error of the program. It gives
    // a step with an error text. The model sees that and can try again.
    //
    // The same goes for a tool that throws: the agent is fine, only its tool
    // has failed. Except for an agent that asks others
    // (definition::coordinates): its tools throw if the hub or the other agent
    // is lost, which is the hub's to handle, so this throws again.
    //
    // A tool that takes longer than its time_limit has failed, too. It keeps
    // what it uses of available, for instance a Tensix core, until it ends, and
    // available is a new one then.
    //
    // For a tool that must not run twice, the caller makes sure of that, see
    // must_announce.
    //
    // \param d          the definition of the agent, which has the tool
    // \param c          the conversation so far
    // \param available  what the tool can use
    ACCRETIX_EXPORT step run_tool(definition const& d, conversation const& c,
        tool_call call, services& available);

    // Runs the calls of one reply of the model, and returns their steps, in the
    // same order. Several calls are only for an agent that asks others
    // (definition::coordinates): they run at the same time, so that the agents
    // that are asked do. This returns when all of them have ended. An error of
    // one is in its own step, the others keep their results.
    //
    // An answer next to other calls is refused, in its step: the model can't
    // have known their results.
    //
    // Throws what run_tool throws, also only after all have ended.
    ACCRETIX_EXPORT std::vector<step> run_tools(definition const& d,
        conversation const& c, std::vector<tool_call> calls,
        services& available);

    // Whether the hub has to know of this call before the tool runs, as the
    // tool must not run twice
    ACCRETIX_EXPORT bool must_announce(
        definition const& d, tool_call const& call);
}    // namespace agents
