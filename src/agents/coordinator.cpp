//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The agent for questions that need several others. It divides the question,
// asks an agent of the right kind for each part, and makes one answer of
// theirs.

#include <hpx/modules/errors.hpp>

#include "agents/definition.hpp"
#include "agents/heat_agents.hpp"
#include "agents/hub.hpp"
#include "agents/services.hpp"

#include <optional>

namespace agents {

    namespace {

        // Asks an agent of another kind, given by the function that returns
        // its definition
        template <definition const& (*Other)()>
        void ask(conversation const&, step& s, services& available)
        {
            if (!available.ask)
            {
                s.error = "there are no other agents to ask";
                return;
            }

            // This thread is suspended until the other agent is done.
            std::optional<double> answer;
            try
            {
                answer = available.ask(s.call.texts[0], Other().kind()).get();
            }
            catch (hpx::exception const& e)
            {
                // The hub refuses the question if it has no agents of the
                // other kind, which is a plugin and may be disabled. That is
                // the model's to know. Any other error is a failure, after
                // which the hub does this step again.
                if (!is_refused_question(e))
                    throw;
                s.error = hpx::get_error_what(e);
                return;
            }
            if (answer)
                s.result = *answer;
            else
                s.error = "the agent has found no answer to this question";
        }
    }    // namespace

    definition const& coordinator_definition()
    {
        static definition const coordinator = {
            .name = "coordinator",
            .version = 1,
            .description =
                "Answers questions that are about two things at once: one "
                "long and thin, such as a rod, and one flat and square, such "
                "as a plate. For instance how much warmer a point of the one "
                "is than a point of the other. Not for questions about only "
                "one of them.",
            .instructions =
                "You answer a question about a rod and a plate with the help "
                "of two agents. Use one tool at a time. First ask the one, "
                "then the other. Each agent sees only the question that you "
                "give it: describe the rod or the plate completely, with all "
                "its numbers, then ask for one temperature, or for the step "
                "at which a point reaches a temperature. Then call answer. "
                "Never guess.",
            .tools = {{"ask_rod_agent",
                          "Asks the agent for the rod one question. Returns "
                          "its answer, a number.",
                          {{"question", "string",
                              "a complete question: the temperatures of the "
                              "left end, the right end and the rest at the "
                              "start, the point, and the step or the "
                              "temperature"}},
                          "answer", 2, &ask<&rod_definition>},
                {"ask_plate_agent",
                    "Asks the agent for the plate one question. Returns its "
                    "answer, a number.",
                    {{"question", "string",
                        "a complete question: the number of points, the "
                        "temperatures of the upper, lower, left and right "
                        "edge and the rest at the start, the row and the "
                        "column, and the step or the temperature"}},
                    "answer", 2, &ask<&plate_definition>},
                answer_tool()},
            .coordinates = true,
        };
        return coordinator;
    }
}    // namespace agents
