//  Copyright (c) 2026-2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// What agents, models and tools exchange.
//
// All of these types are sent between localities. HPX can serialize them
// without further code, as they are aggregates: no constructors, no base
// classes, no private members. Keep them that way.

#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace agents {

    // What kind of agent it is, and the version of that kind: the name and the
    // version of its definition (see definition.hpp). An agent keeps both for
    // its whole life. They are sent and saved with it, so that it is never
    // continued by a program that knows this kind in another version.
    struct agent_kind
    {
        std::string name;
        std::uint32_t version = 0;    // the first version is 1
    };

    // A call of a tool, as a model asks for it. Nothing is checked here, as a
    // real model can ask for anything. See run_tool in definition.hpp.
    struct tool_call
    {
        std::string name;    // see definition.hpp

        // The numbers and the texts, each in the order of the parameters of
        // the tool that take them
        std::vector<double> arguments;
        std::vector<std::string> texts = {};

        // The reply that the call was parsed from, as a language model wrote
        // it. The model gets it back with its next prompt, so that the prompt
        // continues the one before, also if another model goes on. Empty if
        // there is none, or if calls of it weren't taken. The calls of a reply
        // with several of them follow each other (step::same_reply): the first
        // one has the whole reply, the others have none.
        std::string reply = {};
    };

    // Where the kernel of a tool ran (see tools.hpp). none: the tool has no
    // kernel (only read_value and find_step do), or the call wasn't valid.
    enum class kernel_side : std::uint8_t
    {
        none,
        cpus,      // the CPUs of the locality
        tensix,    // a Tensix core of the locality
    };

    // One step of an agent: what it did, and what came out. The model sees the
    // call and the result (or the error) when it chooses the next step.
    //
    // Where its kernel ran is a part of the step, so that the hub can count
    // the calls on each side from the conversations it has. They survive the
    // agent's moves, and a lost agent's steps are continued from there.
    struct step
    {
        tool_call call;
        double result = 0;
        std::string error;             // empty if the call was valid
        std::uint32_t locality = 0;    // where the agent was
        kernel_side kernel = kernel_side::none;
        std::uint8_t why = 0;    // agents::tensix::reason, if kernel isn't none
                                 // and AccretiX is built with Tensix cores

        // What tool_data of the conversation is after the step. Empty: the tool
        // didn't change it. conversation::add takes it out of the step.
        std::string tool_data = {};

        // Whether the model asked for this call in the same reply as for the
        // one of the step before. Such calls ran at the same time, and none of
        // them knew the result of another. Only of an agent that asks others
        // (definition::coordinates).
        bool same_reply = false;
    };

    // The whole state of an agent: what kind it is, its question, and what it
    // has done so far.
    //
    // This is all that is needed to continue the work, on any locality and by a
    // new agent if the old one is lost. Data that can be calculated again, like
    // the results of simulations, isn't a part of it. This keeps it small.
    //
    // It can contain data of tools that runs code when it is read (tool_data).
    // So conversations may only come from AccretiX's own localities and stores.
    struct conversation
    {
        agent_kind kind;
        std::string question;
        std::vector<step> steps;

        // The hub numbers the questions it takes, from 1, in the order it gets
        // them. 0: not asked through a hub. A coordinator gives it with the
        // questions it asks itself (see question_key in hub.hpp).
        std::uint64_t number = 0;

        // The data that the tools of the agent keep from one call to the next,
        // as it was after the last step, in a form that only they know. Empty
        // for tools without data, before the first call, and when the agent is
        // done. The model gets it with the rest, but only looks at the steps.
        std::string tool_data = {};

        // The call that the agent makes next, of a tool that must not run twice
        // (tool::may_run_twice): the hub has to know of it before it runs. If
        // the agent is lost then, nobody knows whether it has run. No name:
        // there is none.
        tool_call announced = {};

        bool has_announced() const
        {
            return !announced.name.empty();
        }

        // Adds a step, whose tool data takes the place of the one before. If a
        // call was announced, this is its step.
        void add(step s)
        {
            announced = {};
            std::string data = std::exchange(s.tool_data, {});
            steps.push_back(std::move(s));
            if (is_done())
                tool_data = {};    // no tool needs it any more
            else if (!data.empty())
                tool_data = std::move(data);
        }

        // The last step of an agent is a valid call of the tool "answer".
        bool is_done() const
        {
            return !steps.empty() && steps.back().error.empty() &&
                steps.back().call.name == "answer";
        }
        // only if is_done()
        double answer() const
        {
            return steps.back().result;
        }
    };
}    // namespace agents
