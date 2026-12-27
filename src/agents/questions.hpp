//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The files with questions and their right answers (questions/*.txt), for the
// program and for the tests.

#pragma once

#include <string>
#include <vector>

namespace agents {

    // A question with its right answer. The agents only get the question.
    struct known_question
    {
        std::string question;

        // the kind of agent it is for, empty if the file doesn't have it
        std::string kind;

        // The right answers to the parts of the question, for one that needs
        // several agents: the numbers of the comment on the line before it.
        // Empty without such a comment.
        std::vector<double> parts;

        double right = 0;
        double error = 0;    // the accepted error
    };

    // Reads the questions of a file, one on each line:
    //
    //     question | right answer | accepted error [| kind of agent]
    //
    // Leaves out comments, which start with #, and lines without these
    // columns. Empty if the file can't be read. Throws if a right answer or an
    // accepted error isn't a number.
    std::vector<known_question> read_questions(std::string const& file);
}    // namespace agents
