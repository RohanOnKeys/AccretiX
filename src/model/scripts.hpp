//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The scripts that take the place of a language model (see model.hpp). A
// script knows no more than a real model does: the text of the question, and
// the earlier steps with their results. A question that a script doesn't know
// gets the answer 0.

#pragma once

#include "agents/conversation.hpp"

namespace agents {

    // What a model does: look at the conversation, and choose the next call of
    // a tool. The routing (router.hpp) gets the kind of agent whose words the
    // question has, each kind of agent the call of its script below, the rod
    // by default.
    // The scripts don't see calls that have failed.
    tool_call choose_next_call(conversation const& c);

    // The next call of a tool of agents/rod.cpp, for the questions about the
    // heated rod (questions/heat.txt)
    tool_call choose_next_rod_call(conversation const& c);

    // The next call of a tool of agents/plate.cpp, for the questions about
    // the plate (questions/plate.txt)
    tool_call choose_next_plate_call(conversation const& c);

    // The next call of a tool of agents/coordinator.cpp, for the questions
    // that need both agents (questions/both.txt). The questions that it
    // gives the other agents are those that their scripts know.
    tool_call choose_next_coordinator_call(conversation const& c);
}    // namespace agents
