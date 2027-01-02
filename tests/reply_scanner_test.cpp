//  Copyright (c) 2026-2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The scanner that reads a reply which isn't valid JSON
// (model/reply_parsing.hpp, detail::evaluate and detail::named_tools), against
// the regular expressions that describe what it accepts: the same tools named,
// and the same values of the arguments.

#include <hpx/modules/format.hpp>
#include <hpx/modules/testing.hpp>

#include "model/reply_parsing.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <limits>
#include <regex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

    // "name": "<x>" with x of letters, digits and underscores
    std::vector<std::string> named_by_regex(std::string const& text)
    {
        static std::regex const named(R"re("name"\s*:\s*"([A-Za-z0-9_]+)")re");
        std::vector<std::string> names;
        std::transform(std::sregex_iterator(text.begin(), text.end(), named),
            std::sregex_iterator(), std::back_inserter(names),
            [](std::smatch const& m) { return m[1].str(); });
        return names;
    }

    // the value of a number, or not a number if a double can't hold it
    double to_double(std::string const& number)
    {
        try
        {
            return std::stod(number);
        }
        catch (std::out_of_range const&)
        {
            return std::numeric_limits<double>::quiet_NaN();
        }
    }

    // a number after "<name>":, and optionally an operator and a second number
    std::regex argument_of(std::string const& name)
    {
        return std::regex(hpx::util::format(
            R"("{}"\s*:\s*(-?\d+(?:\.\d+)?)(?:\s*([-+*/])\s*(-?\d+(?:\.\d+)?))?)",
            name));
    }

    double evaluated_by_regex(
        std::string const& text, std::regex const& argument)
    {
        double const missing = std::numeric_limits<double>::quiet_NaN();

        std::smatch m;
        if (!std::regex_search(text, m, argument))
            return missing;
        double const a = to_double(m[1].str());
        if (!m[2].matched)
            return a;
        double const b = to_double(m[3].str());
        switch (m[2].str()[0])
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

    void same_names(std::string const& text)
    {
        std::vector<std::string_view> const scanned =
            agents::detail::named_tools(text);
        std::vector<std::string> const expected = named_by_regex(text);
        HPX_TEST_EQ_MSG(scanned.size(), expected.size(), text);
        if (scanned.size() == expected.size())
        {
            HPX_TEST_MSG(
                std::equal(scanned.begin(), scanned.end(), expected.begin()),
                text);
        }
    }

    void same_value(std::string const& text, std::string const& name,
        std::regex const& argument)
    {
        double const scanned = agents::detail::evaluate(text, name);
        double const expected = evaluated_by_regex(text, argument);
        bool const same = (std::isnan(scanned) && std::isnan(expected)) ||
            scanned == expected;
        HPX_TEST_MSG(same, hpx::util::format("{} ({})", text, name));
    }

    // Calls f with every text of up to length characters of the alphabet
    template <typename F>
    void for_each_text(
        std::string_view const alphabet, std::size_t const length, F const& f)
    {
        std::string text;
        std::vector<std::size_t> digits;
        while (true)
        {
            f(text);

            // the next text: count up, the first character changes fastest
            auto const it = std::ranges::find_if(digits,
                [&](std::size_t const d) { return d + 1 != alphabet.size(); });
            std::fill(digits.begin(), it, 0);
            if (it != digits.end())
                ++*it;
            else if (digits.size() != length)
                digits.push_back(0);
            else
                return;

            text.resize(digits.size());
            std::ranges::transform(digits, text.begin(),
                [&](std::size_t const d) { return alphabet[d]; });
        }
    }
}    // namespace

int main()
{
    // tools named: none, several, overlapping keys, spaces, wrong characters
    for (std::string const text : {
             R"({"value": 45.46 - 12.74})",
             R"({"name": "answer", "arguments": {"value": 1 - 2}})",
             R"({"name":"read_value"} {"name" :	"find_step"})",
             R"({"name": "name": "x"})",
             R"({"name": "Answer"} {"name": "answer2"} {"name": ""})",
             R"({"name": "a_b" "name": "c"})",
             R"("name": "answer)",
             R"("name"
                : "answer")",
             R"("names": "answer", "name": "run_simulation")",
             R"("name":"a""name":"b")",
             R"("name": "name": "name": "x")",
             R"("name": "aB")",
             R"("name")"
             "\r\v:\f"
             R"("answer")",
             "",
         })
    {
        same_names(text);
    }

    // values: operators, signs, spaces, decimals, other keys, missing, and
    // numbers a double can't hold
    std::regex const value = argument_of("value");
    std::regex const step = argument_of("step");
    for (std::string const& text : {
             std::string(R"({"value": 45.46 - 12.74})"),
             std::string(R"({"value": 6 / 0.0})"),
             std::string(R"({"value": 6 / -0})"),
             std::string(R"({"value": 2 *-3})"),
             std::string(R"({"value": +5})"),
             std::string(R"({"value": -.5})"),
             std::string(R"({"value": 1.5.2})"),
             std::string(R"({"value": 1e5})"),
             std::string(R"({"value": 6 / 3, "value": 1})"),
             std::string(R"({"value": "x", "value": 7 * 2})"),
             std::string(R"({"values": 1, "value": 2.5 + 0.25})"),
             std::string(R"({"value_2": 1, "value": 2})"),
             std::string(R"({"step": 3, "steps": 4})"),
             std::string(R"({"value")"
                         "\v:\f\r\n\t -4.5}"),
             std::string(R"({"value":)"
                         "\xa0"
                         "5}"),
             std::string(R"({"value": 1)") + std::string(400, '0') + "}",
             std::string(R"({"value": 2 * 1)") + std::string(400, '0') + "}",
             std::string(R"({"value": 0.)") + std::string(400, '0') + "1}",
         })
    {
        same_value(text, "value", value);
        same_value(text, "step", step);
    }

    // every short text after the key: all ways the text can go on and end
    for_each_text(R"(": -+/.01x)", 6, [&](std::string const& rest) {
        same_value(R"({"value)" + rest, "value", value);
    });

    // the same for the names, with another one after them
    for_each_text(R"(": a_A1)", 6, [](std::string const& rest) {
        same_names(R"("name")" + rest);
        same_names(R"("name")" + rest + R"("name": "b")");
    });

    return hpx::util::report_errors();
}
