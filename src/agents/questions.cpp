//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/modules/string_util.hpp>

#include "agents/questions.hpp"

#include <cctype>
#include <fstream>
#include <iterator>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace agents {

    namespace {

        // Takes the last column off a line, without the spaces around it.
        // Nothing if the line has only one column.
        std::optional<std::string> take_column(std::string& line)
        {
            auto const bar = line.rfind('|');
            if (bar == std::string::npos)
                return std::nullopt;
            std::string column =
                hpx::string_util::trim_copy(line.substr(bar + 1));
            line.erase(bar);
            return column;
        }

        bool is_word(std::string const& s)
        {
            return !s.empty() && std::isalpha(static_cast<unsigned char>(s[0]));
        }

        // The numbers of a comment, or none if it has anything else
        std::vector<double> read_numbers(std::string const& comment)
        {
            std::istringstream in(comment.substr(1));
            std::vector<double> numbers{std::istream_iterator<double>(in),
                std::istream_iterator<double>()};
            if (!in.eof())
                numbers.clear();
            return numbers;
        }
    }    // namespace

    std::vector<known_question> read_questions(std::string const& file)
    {
        std::ifstream in(file);
        std::vector<known_question> questions;
        std::vector<double> parts;
        for (std::string line; std::getline(in, line); /**/)
        {
            if (line.starts_with('#'))
            {
                parts = read_numbers(line);
                continue;
            }

            known_question q;
            q.parts = std::exchange(parts, {});

            // the last column is a number or a kind
            std::optional<std::string> error = take_column(line);
            if (error && is_word(*error))
            {
                q.kind = std::move(*error);
                error = take_column(line);
            }
            std::optional<std::string> const right = take_column(line);
            if (!error || !right)
                continue;

            q.question = hpx::string_util::trim_copy(line);
            q.right = std::stod(*right);
            q.error = std::stod(*error);
            questions.push_back(std::move(q));
        }
        return questions;
    }
}    // namespace agents
