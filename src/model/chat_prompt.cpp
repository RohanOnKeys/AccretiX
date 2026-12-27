//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "model/chat_prompt.hpp"

#include <hpx/modules/format.hpp>

#include "agents/conversation.hpp"
#include "agents/definition.hpp"

// llama.cpp's JSON (nlohmann::ordered_json) and chat templates
#include "chat.h"
#include "json.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

namespace agents::detail {

    namespace {

        // what the model is told after a reply that isn't a call of a tool
        char const* const reminder =
            "Continue with a tool. If you know the result, call answer.";
        char const* const router_reminder = "Call one of the tools.";

        // the tools as llama.cpp's chat templates take them: with a JSON
        // schema of their parameters
        std::vector<common_chat_tool> chat_tools(definition const& d)
        {
            std::vector<common_chat_tool> result;
            result.reserve(d.tools.size());
            std::ranges::transform(
                d.tools, std::back_inserter(result), [](tool const& t) {
                    common_json properties = common_json::object();
                    common_json required = common_json::array();
                    for (parameter const& p : t.parameters)
                    {
                        common_json property = common_json::object();
                        property["type"] = p.type;
                        property["description"] = p.description;
                        properties[p.name] = property;
                        required.push_back(p.name);
                    }

                    common_json schema = common_json::object();
                    schema["type"] = "object";
                    schema["properties"] = properties;
                    schema["required"] = required;

                    return common_chat_tool{
                        t.name, t.description, schema.dump()};
                });
            return result;
        }

        // The arguments of a call as JSON, with the names of the parameters
        std::string to_arguments(definition const& d, tool_call const& call)
        {
            common_json arguments = common_json::object();
            if (tool const* t = d.find_tool(call.name))
            {
                auto number = call.arguments.begin();
                auto text = call.texts.begin();
                for (parameter const& p : t->parameters)
                {
                    if (p.is_text())
                    {
                        if (text != call.texts.end())
                            arguments[p.name] = *text++;
                    }
                    else if (number != call.arguments.end())
                    {
                        arguments[p.name] = *number++;
                    }
                }
            }
            return arguments.dump();
        }

        // What a tool gave back, as the model sees it. The definition of the
        // tool has the name of the result, and how it is rounded.
        std::string to_result(definition const& d, step const& s)
        {
            common_json result = common_json::object();
            if (!s.error.empty())
            {
                result["error"] = s.error;
            }
            else if (tool const* t = d.find_tool(s.call.name))
            {
                if (t->decimals < 0)
                {
                    result[t->result_name] = s.result;
                }
                else
                {
                    double const scale = std::pow(10, t->decimals);
                    result[t->result_name] =
                        std::round(s.result * scale) / scale;
                }
            }
            return result.dump();
        }

        // An argument that isn't a number is NaN, in both calls alike (a
        // rejected answer, for instance).
        bool same_call(tool_call const& a, tool_call const& b)
        {
            return a.name == b.name && a.texts == b.texts &&
                std::ranges::equal(a.arguments, b.arguments,
                    [](double const x, double const y) {
                        return x == y || (std::isnan(x) && std::isnan(y));
                    });
        }

        common_chat_msg message(char const* role, std::string content)
        {
            common_chat_msg m;
            m.role = role;
            m.content = std::move(content);
            return m;
        }

        // The conversation as messages of a chat, see chat_inputs
        std::vector<common_chat_msg> to_messages(definition const& d,
            conversation const& c, std::vector<reply_text> const& replies)
        {
            std::vector<common_chat_msg> messages;
            messages.push_back(message("system", d.instructions));
            messages.push_back(message("user", c.question));

            // by index: a step's reply text and the id of its call
            for (std::size_t i = 0; i != c.steps.size(); ++i)
            {
                step const& s = c.steps[i];

                // The reply as the model wrote it, so that the prompt
                // continues the previous prompt and its reply (see
                // with_generation_prompts). The template writes the
                // arguments of a parsed call in its own way: 0.0 where the
                // model wrote 0, for instance.
                bool const has_text = i < replies.size() &&
                    !replies[i].text.empty() &&
                    same_call(replies[i].call, s.call);
                common_chat_msg assistant = message(
                    "assistant", has_text ? replies[i].text : std::string());

                // A reply that wasn't a call: the model is reminded of the
                // tools, of the answer if the agent has that tool
                if (s.call.name.empty())
                {
                    messages.push_back(std::move(assistant));
                    messages.push_back(message("user",
                        d.find_tool("answer") ? reminder : router_reminder));
                    continue;
                }

                std::string const id = hpx::util::format("call_{}", i);
                if (!has_text)
                {
                    assistant.tool_calls.push_back(
                        {s.call.name, to_arguments(d, s.call), id});
                }
                messages.push_back(std::move(assistant));

                common_chat_msg result = message("tool", to_result(d, s));
                result.tool_name = s.call.name;
                result.tool_call_id = id;
                messages.push_back(std::move(result));
            }
            return messages;
        }
    }    // namespace

    common_chat_templates_inputs chat_inputs(definition const& d,
        conversation const& c, std::vector<reply_text> const& replies)
    {
        common_chat_templates_inputs inputs;
        inputs.messages = to_messages(d, c, replies);
        inputs.tools = chat_tools(d);
        inputs.tool_choice = COMMON_CHAT_TOOL_CHOICE_REQUIRED;
        inputs.parallel_tool_calls = false;
        inputs.enable_thinking = false;
        inputs.add_generation_prompt = true;
        return inputs;
    }

    std::string conversation_key(conversation const& c)
    {
        return hpx::util::format("{}#{}#{}", c.kind.name, c.number, c.question);
    }
}    // namespace agents::detail
