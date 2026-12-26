//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Calls of tools that a model writes without the tags of its chat template.
//
// Small models (Qwen3-0.6B, Qwen3-1.7B) often leave out <tool_call> and
// </tool_call> around a call, or write only the arguments. The parser of the
// chat template then finds no call, and the agent reminds the model again and
// again, until its steps run out. This finds such calls in the text of a reply
// that the parser of the template found no call in.

#pragma once

#include "agents/definition.hpp"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace agents {

    // A call that a reply has without the tags of the template
    struct untagged_call
    {
        // the name of the tool; empty if the reply has no call
        std::string name;

        // the arguments as a JSON object, as the parser of the template gives
        // them for a tagged call
        std::string arguments;

        // the number of calls in the reply, of the form that was taken; as
        // for tagged calls, only the first runs
        std::size_t calls = 0;
    };

    // Returns the JSON objects of a text that are not inside another one, in
    // their order, from '{' to '}'. Braces in JSON strings don't count, nor
    // do escaped quotes. An object that isn't closed ends the search: what
    // follows is inside it.
    //
    // It only finds where the objects are: whether one is valid JSON is up
    // to the caller.
    //
    // This isn't an std::regex, see find_numbers.hpp.
    std::vector<std::string_view> find_json_objects(std::string_view text);

    // Finds a call of one of the tools of the definition in the text of a
    // reply, in one of these forms, in this order:
    //
    // 1. {"name": <tool>, "arguments": {...}}: the call as the template has
    //    the model write it between the tags. The first one counts. Its name
    //    needn't be a tool of the definition: the model learns that from the
    //    error of the call, as for a tagged call.
    // 2. Only the arguments: an object whose names are exactly the parameters
    //    of one tool, {"value": 152} for the answer.
    // 3. The tool's name with its value: {"answer": 152}, for a tool with one
    //    parameter.
    //
    // A form 2 or 3 is taken only if it fits exactly one tool, and only if
    // the reply has no call of the first form. An object with one name that
    // a tool's result has, {"temperature": 15.76}, isn't taken: the model may
    // repeat a result there (the answer's result is an exception, as the
    // model never sees it). Nothing else is a call: text like "answer: 152"
    // isn't, nor a call that isn't valid JSON.
    untagged_call find_untagged_call(
        std::string_view text, definition const& d);
}    // namespace agents
