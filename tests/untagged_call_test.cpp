//  Copyright (c) 2026-2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The calls of tools that models write without the tags of their chat
// template (model/reply_parsing.hpp): where the JSON objects of a reply are,
// the forms of calls that are taken, and the replies that stay no call. The
// texts are those that Qwen3-0.6B and Qwen3-1.7B wrote for the rod's
// questions, and variations of them.

#include <hpx/modules/testing.hpp>

#include "agents/coordinator.hpp"
#include "agents/definition.hpp"
#include "agents/heat_agents.hpp"
#include "model/reply_parsing.hpp"

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using agents::find_untagged_calls;

namespace {

    // A tool with numbers as parameters; the tests don't run it
    agents::tool make_tool(char const* name,
        std::vector<agents::parameter> parameters, char const* result_name)
    {
        return {name, "", std::move(parameters), result_name, -1, nullptr};
    }

    // whether the first call of the text is this one, with these arguments as
    // JSON, and whether the text has this number of calls
    void test_call(agents::definition const& d, std::string_view const text,
        std::string const& name, std::string const& arguments,
        std::size_t const calls = 1)
    {
        auto const found = find_untagged_calls(text, d);
        HPX_TEST_EQ_MSG(found.size(), calls, std::string(text));
        if (found.empty())
            return;
        HPX_TEST_EQ_MSG(found.front().name, name, std::string(text));
        HPX_TEST_EQ_MSG(found.front().arguments, arguments, std::string(text));
    }

    // whether the text has no call
    void test_none(agents::definition const& d, std::string_view const text)
    {
        HPX_TEST_MSG(find_untagged_calls(text, d).empty(), std::string(text));
    }

    // where the JSON objects of a reply are: braces and quotes in strings,
    // nested objects, several objects, and objects that aren't closed
    void test_objects()
    {
        agents::definition const& d = agents::rod_definition();

        // braces, escaped quotes and an escaped backslash in strings
        test_call(d,
            R"({"name": "answer", "arguments": {"value": 1}, "note": "}{"})",
            "answer", R"({"value":1})");
        test_call(d,
            R"({"name": "answer", "arguments": {"value": 2}, "note": "\"}"})",
            "answer", R"({"value":2})");
        test_call(d,
            R"({"name": "answer", "arguments": {"value": 3}, "note": "\\"})",
            "answer", R"({"value":3})");

        // an object inside a valid one isn't taken by itself, one inside
        // an object that isn't JSON is
        test_none(d, R"({"reply": {"value": 1}})");
        test_call(d, R"({"value": 1 - 2, "then": {"value": 3}})", "answer",
            R"({"value":3})");

        // several objects, and a closing brace without an opening one
        test_call(d, R"({"value": 1} and {"value": 2})", "answer",
            R"({"value":1})", 2);
        test_call(d, R"(} {"value": 4})", "answer", R"({"value":4})");

        // an object that isn't closed ends the search, also for the objects
        // inside it
        test_none(d, R"({"name": "answer", "arguments": {"value": 1})");
        test_none(d, R"({"note": "})");
        test_call(d, R"({"value": 5} {"then": {"value": 6})", "answer",
            R"({"value":5})");
    }

    // form 1: {"name": ..., "arguments": {...}}
    void test_name_and_arguments()
    {
        agents::definition const& d = agents::rod_definition();

        // alone, as Qwen3-0.6B writes it, and with the closing tag only, as
        // Qwen3-1.7B does
        test_call(d, R"({"name": "answer", "arguments": {"value": 10}})",
            "answer", R"({"value":10})");
        test_call(d,
            R"({"name": "answer", "arguments": {"value":15.76}} </tool_call>)",
            "answer", R"({"value":15.76})");

        // in text, over lines
        test_call(d,
            R"(I read it now:
{"name": "read_value",
 "arguments": {"result": 0, "point": 5, "step": 800}}
Then I answer.)",
            "read_value", R"({"result":0,"point":5,"step":800})");

        // a string with braces and quotes in it
        test_call(d,
            R"({"name": "answer", "arguments": {"value": 1}, "note": "a } { \" b"})",
            "answer", R"({"value":1})");

        // the first of several, which are counted; one that isn't JSON
        // isn't counted
        test_call(d,
            R"({"name": "find_step", "arguments": {"result": 0, "point": 4, "temperature": 20}} )"
            R"({"name": "find_step", "arguments": {"result": 0, "point": 12, "temperature": 20}})",
            "find_step", R"({"result":0,"point":4,"temperature":20})", 2);
        test_call(d,
            R"({"name": "answer", "arguments": {"value": 1 - 2}} )"
            R"({"name": "answer", "arguments": {"value": 3}})",
            "answer", R"({"value":3})");

        // before an object of form 2, also one that comes first
        test_call(d,
            R"({"value": 3} {"name": "answer", "arguments": {"value": 4}})",
            "answer", R"({"value":4})");

        // a tool that the agent doesn't have: the call reports it
        test_call(d, R"({"name": "add", "arguments": {"a": 1, "b": 2}})", "add",
            R"({"a":1,"b":2})");

        // a name that isn't a text, or arguments that aren't an object
        test_none(d, R"({"name": 1, "arguments": {"value": 1}})");
        test_none(d, R"({"name": "answer", "arguments": "{\"value\": 1}"})");
        test_none(d, R"({"name": "answer"})");
    }

    // forms 2 and 3: the arguments alone, the tool's name with its value
    void test_loose_forms()
    {
        agents::definition const& d = agents::rod_definition();

        // form 2, as Qwen3-0.6B writes it, with and without the text after
        // it, and as Qwen3-1.7B does; for a tool with several parameters
        test_call(d, R"({"value": 152} .answer)", "answer", R"({"value":152})");
        test_call(d, R"({"value":5.0})", "answer", R"({"value":5.0})");
        test_call(d, R"({"step": 800, "result": 0, "point": 5})", "read_value",
            R"({"step":800,"result":0,"point":5})");

        // form 3, as Qwen3-1.7B writes it
        test_call(d, R"({"answer": 77.15})", "answer", R"({"value":77.15})");
        test_call(d, R"({"answer":"77.15"})", "answer", R"({"value":"77.15"})");

        // the first of several, which are counted
        test_call(
            d, R"({"value": 1} {"answer": 2})", "answer", R"({"value":1})", 2);

        // parameters missing or too many, or a value that isn't a number or
        // a text for form 3
        test_none(d, R"({"left": 100, "right": 0})");
        test_none(d, R"({"value": 1, "unit": "degrees"})");
        test_none(d, R"({"answer": {"value": 1}})");
        test_none(d, R"({"answer": 1, "value": 1})");
        test_none(d, R"({})");

        // results of tools that the model may repeat
        test_none(d, R"({"temperature": 15.76})");
        test_none(d, R"({"result": 0})");
        test_none(d, R"({"step": 217})");

        // text, and arithmetic, which isn't JSON
        test_none(d, "answer: 152");
        test_none(d,
            "The temperature of point 10 after 200 steps is 15.76 "
            "degrees.");
        test_none(d, R"({"value": 64.47 - 35.52})");
        test_none(d, R"({"value": 1)");
    }

    // forms 2 and 3 that don't fit exactly one tool
    void test_ambiguous()
    {
        // form 2 of two tools, and form 3 where the agent's results have the
        // tool's name: the coordinator's agents answer with {"answer": ...}
        auto const coordinator = agents::make_coordinator(
            {&agents::plate_definition(), &agents::rod_definition()});
        agents::definition const& c = *coordinator->get_definitions().front();
        test_none(c, R"({"question": "What is the temperature of point 3?"})");
        test_none(c, R"({"answer": 12.5})");
        test_call(c, R"({"value": 12.5})", "answer", R"({"value":12.5})");
        test_call(c,
            R"({"name": "ask_rod_agent", "arguments": {"question": "Q?"}})",
            "ask_rod_agent", R"({"question":"Q?"})");

        // a name that is both a tool with one parameter (form 3) and the
        // parameter of another tool (form 2)
        agents::definition d{"test", 1, "", "", {}};
        d.tools = {make_tool("scale", {{"factor", "number", ""}}, "scaled"),
            make_tool("factor", {{"number", "number", ""}}, "factors")};
        test_none(d, R"({"factor": 2})");
        test_call(d, R"({"number": 2})", "factor", R"({"number":2})");
    }

    // which calls of a reply run
    void test_chosen()
    {
        using calls = std::vector<agents::untagged_call>;
        auto const made = agents::make_coordinator(
            {&agents::plate_definition(), &agents::rod_definition()});
        agents::definition const& c = *made->get_definitions().front();

        agents::untagged_call const rod = {
            "ask_rod_agent", R"({"question":"A?"})"};
        agents::untagged_call const plate = {
            "ask_plate_agent", R"({"question":"B?"})"};
        agents::untagged_call const answer = {"answer", R"({"value":1})"};
        agents::untagged_call const second = {"answer", R"({"value":2})"};

        auto const test = [](agents::definition const& d, calls const& found,
                              bool const all_read,
                              std::vector<std::string> const& names,
                              bool const complete) {
            agents::parsed_reply const r =
                agents::choose_calls(found, all_read, d);
            std::vector<std::string> chosen;
            for (agents::tool_call const& call : r.calls)
                chosen.push_back(call.name);
            HPX_TEST(chosen == names);
            HPX_TEST_EQ(r.complete, complete);
        };

        // a coordinator: all, in their order, each one once
        test(c, {plate, rod}, true, {"ask_plate_agent", "ask_rod_agent"}, true);
        test(c, {rod, plate, rod}, true, {"ask_rod_agent", "ask_plate_agent"},
            false);
        test(c, {rod, plate}, false, {"ask_rod_agent", "ask_plate_agent"},
            false);
        test(c, {rod, {"", "{}"}}, true, {"ask_rod_agent"}, false);

        // an answer next to a question is for run_tools to refuse, one next to
        // a call that can't be used isn't taken
        test(c, {rod, answer}, true, {"ask_rod_agent", "answer"}, true);
        test(c, {answer}, false, {""}, false);
        test(c, {{"", "{}"}, answer}, true, {""}, false);
        test(c, {answer}, true, {"answer"}, true);
        test(c, {answer, second}, true, {"answer"}, false);

        // any other agent: the first one
        agents::definition const& d = agents::rod_definition();
        test(d, {answer}, true, {"answer"}, true);
        test(d, {{"read_value", "{}"}, answer}, true, {"read_value"}, false);

        // A call that can't be read has a name that isn't among those found,
        // also if as many others are
        using agents::detail::has_all_named;
        std::string const broken =
            R"({"name": "ask_rod_agent", "arguments": {"question": }})";
        HPX_TEST(has_all_named(R"({"value": 42})", {answer}));
        HPX_TEST(!has_all_named(broken + R"( {"value": 42})", {answer}));
        HPX_TEST(!has_all_named(
            broken + R"({"name": "ask_rod_agent", "arguments": {}})", {rod}));
        HPX_TEST(has_all_named(
            R"({"name": "ask_rod_agent"} {"name": "ask_plate_agent"})",
            {plate, rod}));

        // no call, which is a call without a name
        test(d, {}, true, {""}, true);
        test(d, {{"", "{}"}, answer}, true, {""}, false);
        test(c, {}, true, {""}, true);
        test(c, {}, false, {""}, true);
    }
}    // namespace

int main()
{
    test_chosen();
    test_objects();
    test_name_and_arguments();
    test_loose_forms();
    test_ambiguous();

    return hpx::util::report_errors();
}
