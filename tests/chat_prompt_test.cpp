//  Copyright (c) 2026-2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The replies of the model in the prompts that follow them
// (model/chat_prompt.hpp): a conversation has them as the model wrote them, so
// any model that goes on with it gets the same prompts.

#include <hpx/hpx_main.hpp>
#include <hpx/modules/checkpoint.hpp>
#include <hpx/modules/testing.hpp>

#include "agents/conversation.hpp"
#include "agents/coordinator.hpp"
#include "agents/definition.hpp"
#include "agents/heat_agents.hpp"
#include "model/chat_prompt.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace {

    // The conversation after it was sent to another locality
    agents::conversation sent(agents::conversation const& c)
    {
        agents::conversation result;
        hpx::util::restore_checkpoint(
            hpx::util::save_checkpoint(hpx::launch::sync, c), result);
        return result;
    }

    common_chat_msg reply_in_prompt(
        agents::definition const& d, agents::tool_call const& call)
    {
        agents::conversation c;
        c.question = "a question";
        c.steps.push_back({.call = call, .result = 12.5, .error = {}});

        // the instructions, the question, the reply and the tool's result, or
        // the reminder after a reply without a call
        common_chat_templates_inputs const inputs =
            agents::detail::chat_inputs(d, sent(c));
        HPX_TEST_EQ(inputs.messages.size(), std::size_t(4));
        HPX_TEST_EQ(inputs.messages.at(2).role, std::string("assistant"));
        return inputs.messages.at(2);
    }

    // A reply with two calls of a coordinator, and the answer after it: one
    // message with both calls, then the two results in the same order
    void test_several_calls()
    {
        auto const made = agents::make_coordinator(
            {&agents::rod_definition(), &agents::plate_definition()});
        agents::definition const& d = *made->get_definitions().front();
        HPX_TEST(agents::detail::chat_inputs(d, {}).parallel_tool_calls);
        HPX_TEST(!agents::detail::chat_inputs(agents::rod_definition(), {})
                .parallel_tool_calls);

        std::string const text = "both calls, as the model wrote them";
        for (std::string const& reply : {text, std::string()})
        {
            agents::conversation c;
            c.question = "a question";
            c.add({.call = {"ask_rod_agent", {}, {"first"}, reply},
                .result = 1.5,
                .error = {}});
            c.add({.call = {"ask_plate_agent", {}, {"second"}},
                .error = "no answer",
                .same_reply = true});
            c.add({.call = {"ask_rod_agent", {}, {"third"}},
                .result = 3.5,
                .error = {}});

            std::vector<common_chat_msg> const m =
                agents::detail::chat_inputs(d, sent(c)).messages;
            HPX_TEST_EQ(m.size(), std::size_t(7));
            if (m.size() != 7)
                continue;

            HPX_TEST_EQ(m[2].role, std::string("assistant"));
            HPX_TEST_EQ(m[2].content, reply);
            HPX_TEST_EQ(
                m[2].tool_calls.size(), std::size_t(reply.empty() ? 2 : 0));
            if (m[2].tool_calls.size() == 2)
            {
                HPX_TEST_EQ(m[2].tool_calls[1].arguments,
                    std::string(R"({"question":"second"})"));
                HPX_TEST_EQ(m[2].tool_calls[0].id, m[3].tool_call_id);
                HPX_TEST_EQ(m[2].tool_calls[1].id, m[4].tool_call_id);
            }
            HPX_TEST_EQ(m[3].role, std::string("tool"));
            HPX_TEST_EQ(m[3].content, std::string(R"({"answer":1.5})"));
            HPX_TEST_EQ(m[4].role, std::string("tool"));
            HPX_TEST_EQ(m[4].content, std::string(R"({"error":"no answer"})"));

            // the next reply is one of its own
            HPX_TEST_EQ(m[5].role, std::string("assistant"));
            HPX_TEST_EQ(m[5].tool_calls.size(), std::size_t(1));
        }
    }
}    // namespace

int main()
{
    agents::definition const& d = agents::rod_definition();

    // word for word, with a number that the template would write as 200.0
    std::string const text =
        R"(<tool_call>
{"name": "read_value", "arguments": {"point": 3, "step": 200}}
</tool_call>)";
    common_chat_msg const known = reply_in_prompt(
        d, {.name = "read_value", .arguments = {3, 200}, .reply = text});
    HPX_TEST_EQ(known.content, text);
    HPX_TEST(known.tool_calls.empty());

    // written from the call if the text isn't known
    common_chat_msg const unknown =
        reply_in_prompt(d, {.name = "read_value", .arguments = {3, 200}});
    HPX_TEST(unknown.content.empty());
    HPX_TEST_EQ(unknown.tool_calls.size(), std::size_t(1));
    HPX_TEST_EQ(unknown.tool_calls.at(0).name, std::string("read_value"));

    // a reply that has no call
    common_chat_msg const no_call =
        reply_in_prompt(d, {.name = "", .arguments = {}, .reply = "12.5"});
    HPX_TEST_EQ(no_call.content, std::string("12.5"));
    HPX_TEST(no_call.tool_calls.empty());

    test_several_calls();

    return hpx::util::report_errors();
}
