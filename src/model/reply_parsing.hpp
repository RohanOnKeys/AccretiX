//  Copyright (c) 2026-2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The call of a tool in a reply of the language model (language_model.hpp):
// parse_reply reads a reply, also one without the tags of the template or
// with arithmetic in an argument.
//
// The parser of the chat template finds the calls that the model writes
// between the tags of the template. Small models (Qwen3-0.6B, Qwen3-1.7B)
// often leave out <tool_call> and </tool_call> around a call, or write only
// the arguments. The parser then finds no call, and the agent reminds the
// model again and again, until its steps run out. find_untagged_calls finds
// such calls in the text of a reply.

#pragma once

#include "agents/conversation.hpp"
#include "agents/definition.hpp"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

// llama.cpp's chat templates, see chat.h
class common_chat_session;
struct common_chat_input;

namespace agents {

    // A call that a reply has without the tags of the template
    struct untagged_call
    {
        // the name of the tool, which may be empty
        std::string name;

        // the arguments as a JSON object, as the parser of the template gives
        // them for a tagged call
        std::string arguments;
    };

    // Finds the calls of the tools of the definition in the text of a reply, in
    // one of these forms. If there are calls of form 1, those of the forms 2
    // and 3 aren't taken. Empty if there is none.
    //
    // 1. {"name": <tool>, "arguments": {...}}: the call as the template has
    //    the model write it between the tags. Its name needn't be a tool of
    //    the definition: the model learns that from the error of the call, as
    //    for a tagged call.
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
    //
    // llama.cpp's PEG parser finds the JSON objects in the text, with the
    // JSON grammar of its chat parsers. An object that the text ends in ends
    // the search; objects inside a valid one aren't taken by themselves.
    std::vector<untagged_call> find_untagged_calls(
        std::string_view text, definition const& d);

    // A reply, parsed
    struct parsed_reply
    {
        // The calls that run, at least one: the first of the reply, or all of
        // them if the agent asks others (definition::coordinates). One without
        // a name if the reply has no call.
        std::vector<tool_call> calls;

        // Whether these are all calls of the reply: those that the parser of
        // the template found in it, or else those without the tags. In a reply
        // that the parser can't read, each "name": "<x>" counts as one (see
        // detail::named_tools).
        bool complete = true;
    };

    // What runs of the calls that a reply has, see parsed_reply. For an agent
    // that asks others, two equal calls run once, and of several calls of
    // answer alone the first one counts.
    //
    // If such an agent's reply also has a call that can't be used, answer alone
    // isn't taken: the model has asked for something whose result it doesn't
    // know yet.
    //
    // \param all_read  whether found has all calls of the reply
    parsed_reply choose_calls(
        std::vector<untagged_call> found, bool all_read, definition const& d);

    // The call of a tool in a reply, parsed with the parser that belongs to
    // the template (the session's), or else taken from its text without the
    // tags. A reply that isn't valid JSON, because the model wrote
    // arithmetic where a number should be ({"value": 45.46 - 12.74}),
    // gives a call if the first "name": "<x>" in it names a tool: an
    // argument that is a number, or two numbers with one of + - * /
    // between them, is taken with its value; other arguments are not a
    // number, and texts are empty, which run_tool reports. If the agent asks
    // others, the calls of such a reply that are valid JSON run. A call with a
    // missing or wrong argument has something that isn't a number there, or an
    // empty text.
    parsed_reply parse_reply(definition const& d, common_chat_session& session,
        common_chat_input const& reply);

    namespace detail {

        // For a reply that isn't valid JSON (parse_reply): the value of the
        // number argument with this name, where the model wrote a number, or
        // two numbers with one of + - * / between them, at the first place
        // where one of these follows "<name>": ; or not a number, also
        // for a number that a double can't hold
        double evaluate(std::string_view text, std::string_view name);

        // For a reply that isn't valid JSON (parse_reply): each "name":
        // "<x>" with x of letters, digits and underscores, in their
        // order, not overlapping. The first one is the tool called.
        std::vector<std::string_view> named_tools(std::string_view text);

        // Whether each of named_tools(text) is the name of a call of its own in
        // found. If not, the text has a call that couldn't be read.
        bool has_all_named(
            std::string_view text, std::vector<untagged_call> const& found);
    }    // namespace detail
}    // namespace agents
