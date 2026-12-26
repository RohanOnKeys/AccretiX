//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "model/untagged_call.hpp"

#include "agents/definition.hpp"

// llama.cpp's JSON (nlohmann::ordered_json), and the PEG parser of its chat
// templates
#include "json.h"
#include "peg-parser.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace agents {

    namespace {

        // The JSON objects of a text that are not inside another valid one,
        // in their order, found by the JSON grammar of llama.cpp's PEG
        // parser, the one its chat parsers use for tagged calls. At each '{'
        // it tries an object: a valid one is taken, and the search goes on
        // after it; one that the text ends in (the parser needs more input)
        // ends the search, as what follows is inside it; at one that isn't
        // JSON, such as {"value": 1 - 2}, the search goes on at the next '{',
        // also inside it.
        std::vector<common_json> json_objects(std::string_view const text)
        {
            // built once: parsing doesn't change it
            static common_peg_arena const grammar = build_peg_parser(
                [](common_peg_parser_builder& p) { return p.json_object(); });

            std::string const input(text);
            std::vector<common_json> objects;
            for (std::size_t start = text.find('{');
                start != std::string_view::npos;)
            {
                // A context of its own for each try, as it collects what
                // the parser found. Lenient, as for a reply that is still
                // being generated: where the text ends inside an object,
                // the parser needs more input; otherwise it would fail
                // there, and the search would go on inside the object.
                common_peg_parse_context context(
                    input, COMMON_PEG_PARSE_FLAG_LENIENT);
                common_peg_parse_result const result =
                    grammar.parse(context, start);
                if (result.need_more_input())
                    break;
                if (result.fail())
                {
                    start = text.find('{', start + 1);
                    continue;
                }

                // the grammar's JSON is valid for common_json as well
                common_json object = common_json::parse_no_throw(
                    std::string(text.substr(start, result.end - start)));
                if (object.is_object())
                    objects.push_back(std::move(object));
                start = text.find('{', result.end);
            }
            return objects;
        }

        // the tool whose parameters are exactly the names of the object, if
        // it is the only one: {"value": 152} for the answer
        tool const* by_parameters(
            common_json const& object, definition const& d)
        {
            tool const* found = nullptr;
            for (tool const& t : d.tools)
            {
                if (t.parameters.size() != object.size())
                    continue;

                bool all = true;
                for (parameter const& p : t.parameters)
                    all = all && object.contains(p.name);
                if (!all)
                    continue;

                // two tools with the same parameters: it could be either
                if (found != nullptr)
                    return nullptr;
                found = &t;
            }
            return found;
        }

        // Whether the object could be the result of a tool that the model
        // repeats: one name, which is that of the results of a tool. The
        // answer's results are no such case: an answer that is taken ends
        // the agent, and the model sees only the error of another one.
        bool looks_like_result(common_json const& object, definition const& d)
        {
            if (object.size() != 1)
                return false;
            std::string const name = object.begin().key();
            for (tool const& t : d.tools)
            {
                if (std::string_view(t.name) != "answer" &&
                    name == t.result_name)
                {
                    return true;
                }
            }
            return false;
        }

        // The call of the forms 2 and 3 (see find_untagged_call) in the
        // object, or one with an empty name
        untagged_call loose_call(common_json const& object, definition const& d)
        {
            if (object.empty() || looks_like_result(object, d))
                return {};

            // form 2: the arguments alone
            tool const* const by_arguments = by_parameters(object, d);

            // form 3: the name of a tool with one parameter, and its value
            tool const* by_name = nullptr;
            common_json arguments = common_json::object();
            if (object.size() == 1)
            {
                std::string const name = object.begin().key();
                common_json const& value = object.at(name);
                tool const* const t = d.find_tool(name);
                if (t != nullptr && t->parameters.size() == 1 &&
                    (value.is_number() || value.is_string()))
                {
                    by_name = t;
                    arguments[t->parameters.front().name] = value;
                }
            }

            // Taken only if it fits one tool. A name that is a tool with one
            // parameter, and the parameter of another, could be either.
            if (by_arguments != nullptr && by_name != nullptr &&
                by_arguments != by_name)
            {
                return {};
            }
            if (by_arguments != nullptr)
                return {by_arguments->name, object.dump()};
            if (by_name != nullptr)
                return {by_name->name, arguments.dump()};
            return {};
        }
    }    // namespace

    untagged_call find_untagged_call(
        std::string_view const text, definition const& d)
    {
        std::vector<common_json> const objects = json_objects(text);

        // form 1, the call as the template writes it, takes precedence
        untagged_call result;
        for (common_json const& object : objects)
        {
            if (!object.contains("name") || !object.at("name").is_string() ||
                !object.contains("arguments") ||
                !object.at("arguments").is_object())
            {
                continue;
            }
            if (result.calls == 0)
            {
                result.name = object.at("name").get<std::string>();
                result.arguments = object.at("arguments").dump();
            }
            ++result.calls;
        }
        if (result.calls != 0)
            return result;

        // then the forms 2 and 3
        for (common_json const& object : objects)
        {
            untagged_call call = loose_call(object, d);
            if (call.name.empty())
                continue;
            if (result.calls == 0)
            {
                result.name = std::move(call.name);
                result.arguments = std::move(call.arguments);
            }
            ++result.calls;
        }
        return result;
    }
}    // namespace agents
