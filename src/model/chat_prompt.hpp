//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The chat that the language model (language_model.hpp) gets for a request:
// the conversation as messages, with the tools of the agent's definition.

#pragma once

#include "agents/conversation.hpp"
#include "agents/definition.hpp"

// llama.cpp's chat templates
#include "chat.h"

#include <string>
#include <vector>

namespace agents::detail {

    // A reply as the model wrote it, and the call that was parsed from it
    struct reply_text
    {
        std::string text;    // empty: not to be used
        tool_call call;
    };

    // The chat for the template of the model: the instructions, the
    // question, and for each step the call of the model and the result of
    // the tool, with the tools of the definition. It ends with the prompt
    // for the model's next reply, which has to be a call of a tool.
    //
    // \param replies  the model's own text of the replies, by step, as far
    //                 as it is known; a step whose text isn't known, or
    //                 whose text belongs to another call (from a step that
    //                 was given up and asked again), is written as the
    //                 call that was parsed from it
    common_chat_templates_inputs chat_inputs(definition const& d,
        conversation const& c, std::vector<reply_text> const& replies);

    // what tells the conversations apart, also in the engine's sessions and
    // in the KV store
    std::string conversation_key(conversation const& c);
}    // namespace agents::detail
