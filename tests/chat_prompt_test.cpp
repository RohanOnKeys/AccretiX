//  Copyright (c) 2026 TheHPXProject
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
#include "agents/definition.hpp"
#include "agents/heat_agents.hpp"
#include "model/chat_prompt.hpp"

#include <cstddef>
#include <string>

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

    return hpx::util::report_errors();
}
