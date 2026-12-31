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

    // The chat for the template of the model: the instructions, the
    // question, and for each step the call of the model and the result of
    // the tool, with the tools of the definition. It ends with the prompt
    // for the model's next reply, which has to be a call of a tool.
    //
    // A reply is written as the model wrote it (tool_call::reply), or if that
    // isn't known, as the call that was parsed from it.
    common_chat_templates_inputs chat_inputs(
        definition const& d, conversation const& c);

    // what tells the conversations apart, also in the engine's sessions and
    // in the KV store
    std::string conversation_key(conversation const& c);
}    // namespace agents::detail
