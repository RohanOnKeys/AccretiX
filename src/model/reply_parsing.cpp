//  Copyright (c) 2026-2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "model/reply_parsing.hpp"

#include <hpx/modules/format.hpp>

#include "agents/conversation.hpp"
#include "agents/definition.hpp"

// llama.cpp's chat templates, its JSON (nlohmann::ordered_json), and the PEG
// parser of its chat templates
#include "chat.h"
#include "json.h"
#include "peg-parser.h"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <exception>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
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

            // the parser's context and common_json take a std::string
            std::string const input(text);
            std::vector<common_json> objects;
            for (std::size_t start = input.find('{');
                start != std::string::npos;)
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
                    start = input.find('{', start + 1);
                    continue;
                }

                // the grammar's JSON is valid for common_json as well
                common_json object = common_json::parse_no_throw(
                    input.substr(start, result.end - start));
                if (object.is_object())
                    objects.push_back(std::move(object));
                start = input.find('{', result.end);
            }
            return objects;
        }

        // the tool whose parameters are exactly the names of the object, if
        // it is the only one: {"value": 152} for the answer
        tool const* by_parameters(
            common_json const& object, definition const& d)
        {
            auto const fits = [&object](tool const& t) {
                return t.parameters.size() == object.size() &&
                    std::ranges::all_of(t.parameters, [&](parameter const& p) {
                        return object.contains(p.name);
                    });
            };
            auto const found = std::ranges::find_if(d.tools, fits);
            if (found == d.tools.end())
                return nullptr;

            // two tools with the same parameters: it could be either
            if (std::find_if(std::next(found), d.tools.end(), fits) !=
                d.tools.end())
            {
                return nullptr;
            }
            return &*found;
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
            return std::ranges::any_of(d.tools, [&name](tool const& t) {
                return std::string_view(t.name) != "answer" &&
                    name == t.result_name;
            });
        }

        // The call of the forms 2 and 3 (see find_untagged_calls) in the
        // object, if it has one
        std::optional<untagged_call> loose_call(
            common_json const& object, definition const& d)
        {
            if (object.empty() || looks_like_result(object, d))
                return std::nullopt;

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
                return std::nullopt;
            }
            if (by_arguments != nullptr)
                return untagged_call{by_arguments->name, object.dump()};
            if (by_name != nullptr)
                return untagged_call{by_name->name, arguments.dump()};
            return std::nullopt;
        }

        // The call of form 1 (see find_untagged_calls) in the object, if it
        // has one. Its name may be empty.
        std::optional<untagged_call> named_form_call(common_json const& object)
        {
            if (!object.contains("name") || !object.at("name").is_string() ||
                !object.contains("arguments") ||
                !object.at("arguments").is_object())
            {
                return std::nullopt;
            }
            return untagged_call{object.at("name").get<std::string>(),
                object.at("arguments").dump()};
        }

        // The calls in the objects
        template <typename CallIn>
        std::vector<untagged_call> calls_in(
            std::vector<common_json> const& objects, CallIn&& call_in)
        {
            std::vector<untagged_call> result;
            for (common_json const& object : objects)
            {
                if (std::optional<untagged_call> call = call_in(object))
                    result.push_back(std::move(*call));
            }
            return result;
        }

        // A number of the arguments, or not a number if there is none
        double to_number(common_json const& value)
        {
            if (value.is_number())
                return value.get<double>();
            if (value.is_string())
            {
                // models sometimes quote numbers
                try
                {
                    return std::stod(value.get<std::string>());
                }
                catch (std::exception const&)
                {
                }
            }
            return std::numeric_limits<double>::quiet_NaN();
        }

        // The call with the arguments that the model gave, in the order of the
        // parameters, see parse_reply
        tool_call from_arguments(tool const& t, std::string const& text)
        {
            common_json arguments = common_json::parse_no_throw(text);
            if (!arguments.is_object())
                arguments = common_json::object();

            tool_call call{t.name, {}};
            for (parameter const& p : t.parameters)
            {
                common_json const value = arguments.contains(p.name) ?
                    arguments.at(p.name) :
                    common_json();
                if (!p.is_text())
                    call.arguments.push_back(to_number(value));
                else if (value.is_string())
                    call.texts.push_back(value.get<std::string>());
                else
                    call.texts.emplace_back();
            }
            return call;
        }

        // A scanner for the parts of a reply that isn't valid JSON. Each
        // skip_ function returns what follows the part it reads; one that
        // returns an optional returns nothing if the text doesn't start with
        // its part.
        //
        // It doesn't use std::regex: that of libstdc++ calls itself for each
        // character, which takes much of the stack of an HPX thread.

        // white space, as \s of std::regex
        bool is_space(char const c)
        {
            return c == ' ' || c == '\t' || c == '\n' || c == '\v' ||
                c == '\f' || c == '\r';
        }

        bool is_digit(char const c)
        {
            return c >= '0' && c <= '9';
        }

        std::string_view skip_spaces(std::string_view const text)
        {
            return text.substr(static_cast<std::size_t>(
                std::ranges::find_if_not(text, is_space) - text.begin()));
        }

        std::string_view skip_digits(std::string_view const text)
        {
            return text.substr(static_cast<std::size_t>(
                std::ranges::find_if_not(text, is_digit) - text.begin()));
        }

        // a number: -?\d+(\.\d+)?
        std::optional<std::string_view> skip_number(std::string_view text)
        {
            if (text.starts_with('-'))
                text.remove_prefix(1);
            if (text.empty() || !is_digit(text.front()))
                return std::nullopt;
            text = skip_digits(text);
            if (text.size() >= 2 && text[0] == '.' && is_digit(text[1]))
                text = skip_digits(text.substr(1));
            return text;
        }

        // "<name>"\s*:\s*, the beginning of a value with that name
        // The value of a number (-?\d+(\.\d+)?), or not a number if a
        // double can't hold it
        double to_double(std::string_view const number)
        {
            double value = 0;
            if (std::from_chars(
                    number.data(), number.data() + number.size(), value)
                    .ec != std::errc())
            {
                return std::numeric_limits<double>::quiet_NaN();
            }
            return value;
        }

        std::optional<std::string_view> skip_name(
            std::string_view text, std::string_view const name)
        {
            if (!text.starts_with('"') || !text.substr(1).starts_with(name) ||
                !text.substr(1 + name.size()).starts_with('"'))
            {
                return std::nullopt;
            }
            text = skip_spaces(text.substr(name.size() + 2));
            if (!text.starts_with(':'))
                return std::nullopt;
            return skip_spaces(text.substr(1));
        }

        // The arguments of a reply that isn't valid JSON, see parse_reply.
        // Texts stay empty.
        tool_call from_expressions(tool const& t, std::string_view const text)
        {
            tool_call call{t.name, {}};
            for (parameter const& p : t.parameters)
            {
                if (p.is_text())
                    call.texts.emplace_back();
                else
                    call.arguments.push_back(detail::evaluate(text, p.name));
            }
            return call;
        }

    }    // namespace

    namespace detail {

        double evaluate(
            std::string_view const text, std::string_view const name)
        {
            double const missing = std::numeric_limits<double>::quiet_NaN();
            std::string const quoted = hpx::util::format(R"("{})", name);
            for (std::size_t at = text.find(quoted); at != std::string::npos;
                at = text.find(quoted, at + 1))
            {
                std::optional<std::string_view> const value =
                    skip_name(text.substr(at), name);
                std::optional<std::string_view> const after =
                    value ? skip_number(*value) : std::nullopt;
                if (!after)
                    continue;
                double const a =
                    to_double(value->substr(0, value->size() - after->size()));

                // \s*[-+*/]\s* and the second number, if they follow
                std::string_view const op = skip_spaces(*after);
                if (op.empty() || op.find_first_of("-+*/") != 0)
                    return a;
                std::string_view const second = skip_spaces(op.substr(1));
                std::optional<std::string_view> const end = skip_number(second);
                if (!end)
                    return a;
                double const b =
                    to_double(second.substr(0, second.size() - end->size()));
                switch (op.front())
                {
                case '+':
                    return a + b;
                case '-':
                    return a - b;
                case '*':
                    return a * b;
                default:
                    return b != 0 ? a / b : missing;
                }
            }
            return missing;
        }

        std::vector<std::string_view> named_tools(std::string_view const text)
        {
            constexpr std::string_view key = R"("name")";
            std::vector<std::string_view> names;
            for (std::size_t at = text.find(key); at != std::string::npos;)
            {
                std::optional<std::string_view> const value =
                    skip_name(text.substr(at), "name");
                std::string_view const name = value && value->starts_with('"') ?
                    value->substr(1) :
                    std::string_view();
                std::size_t const length = static_cast<std::size_t>(
                    std::ranges::find_if_not(name,
                        [](char const c) {
                            return (c >= 'a' && c <= 'z') ||
                                (c >= 'A' && c <= 'Z') || is_digit(c) ||
                                c == '_';
                        }) -
                    name.begin());
                if (length == 0 || !name.substr(length).starts_with('"'))
                {
                    at = text.find(key, at + 1);
                    continue;
                }
                names.push_back(name.substr(0, length));

                // the next one after this one, as they don't overlap
                at = text.find(key,
                    static_cast<std::size_t>(name.data() - text.data()) +
                        length + 1);
            }
            return names;
        }

        bool has_all_named(std::string_view const text,
            std::vector<untagged_call> const& found)
        {
            // not only their numbers: found may have calls without a name in
            // the text, {"value": 1} for the answer
            std::vector<std::string_view> const names = named_tools(text);
            return std::ranges::all_of(names, [&](std::string_view const name) {
                return std::ranges::count(names, name) <=
                    std::ranges::count(found, name, &untagged_call::name);
            });
        }
    }    // namespace detail

    std::vector<untagged_call> find_untagged_calls(
        std::string_view const text, definition const& d)
    {
        std::vector<common_json> const objects = json_objects(text);

        // form 1, the call as the template writes it, takes precedence,
        // then the forms 2 and 3
        if (auto named = calls_in(objects, named_form_call); !named.empty())
            return named;
        return calls_in(objects,
            [&d](common_json const& object) { return loose_call(object, d); });
    }

    parsed_reply choose_calls(std::vector<untagged_call> found,
        bool const all_read, definition const& d)
    {
        // what the reply has, before some are left out
        std::size_t const all = found.size();
        bool const only_answers = std::ranges::all_of(found,
            [](untagged_call const& call) { return call.name == "answer"; });
        if (found.size() > 1 && (!d.coordinates || only_answers))
            found.resize(1);

        parsed_reply result;
        for (auto call = found.begin(); call != found.end(); ++call)
        {
            bool const repeated = std::any_of(
                found.begin(), call, [&call](untagged_call const& earlier) {
                    return earlier.name == call->name &&
                        earlier.arguments == call->arguments;
                });
            if (call->name.empty() || repeated)
                continue;

            tool const* const t = d.find_tool(call->name);
            result.calls.push_back(t != nullptr ?
                    from_arguments(*t, call->arguments) :
                    tool_call{call->name, {}});
        }

        // the reply isn't a call if nothing is left, or only a guess
        bool const guessed = d.coordinates && (!all_read || !only_answers) &&
            std::ranges::all_of(result.calls,
                [](tool_call const& call) { return call.name == "answer"; });
        if (result.calls.empty() || guessed)
            return {{tool_call()}, all == 0 || (all_read && all == 1)};
        result.complete = all_read && result.calls.size() == all;
        return result;
    }

    parsed_reply parse_reply(definition const& d, common_chat_session& session,
        common_chat_input const& reply)
    {
        common_chat_msg message;
        try
        {
            message = session.finish(reply);
        }
        catch (std::exception const&)
        {
            std::vector<std::string_view> const names =
                detail::named_tools(reply.text);

            // One call that can't be read doesn't spoil the others
            if (d.coordinates)
            {
                std::vector<untagged_call> found =
                    find_untagged_calls(reply.text, d);
                if (!found.empty())
                {
                    bool const all_read =
                        detail::has_all_named(reply.text, found);
                    parsed_reply result =
                        choose_calls(std::move(found), all_read, d);

                    // There may be more that only looks like a call to the
                    // model: it gets back what runs, not its text.
                    result.complete = false;
                    return result;
                }
            }

            // Not a valid call. If it names a tool, it is a call of that
            // tool, see parse_reply in the header: the model sees the error
            // of an argument that isn't a number, and can give the number
            // itself.
            bool const complete = names.size() <= 1;
            if (!names.empty())
            {
                if (tool const* t = d.find_tool(names.front()))
                    return {{from_expressions(*t, reply.text)}, complete};
            }
            return {{tool_call()}, complete};
        }

        // The calls in the text, if the parser has found none. An agent that
        // asks others may have several: for it also those that the parser has
        // left in the text before its first one.
        bool const look_at_text = message.tool_calls.empty() || d.coordinates;
        std::vector<untagged_call> found = look_at_text ?
            find_untagged_calls(message.content, d) :
            std::vector<untagged_call>();
        bool const all_read =
            !d.coordinates || detail::has_all_named(message.content, found);

        for (common_chat_tool_call const& call : message.tool_calls)
            found.push_back({call.name, call.arguments});
        return choose_calls(std::move(found), all_read, d);
    }
}    // namespace agents
