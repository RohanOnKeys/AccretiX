//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// What a model has done since it was created, for the performance counters of
// model_counters.hpp

#pragma once

#include <cstdint>
#include <vector>

namespace agents {

    // What the backend for the Tensix cores has done: see
    // ggml_backend_tensix_times in llama.cpp's ggml-tensix.h. All zeros if the
    // model doesn't run there. The times are in nanoseconds, and each moment is
    // in one of them only.
    struct device_counts
    {
        std::int64_t preparing_ns = 0;
        std::int64_t sending_ns = 0;
        std::int64_t waiting_ns = 0;
        std::int64_t reading_ns = 0;
        std::int64_t on_host_ns = 0;
        std::int64_t copying_ns = 0;
        std::int64_t lists = 0;
        std::int64_t singles = 0;
        std::int64_t on_host = 0;
    };

    // All but active only grow. The scripted model has only requests. An
    // aggregate, so that HPX can serialize it without further code.
    struct model_counts
    {
        // grows with each change of the other numbers: the later one of two
        // answers of a model has the larger one
        std::int64_t revision = 0;
        std::int64_t requests = 0;            // answered
        std::int64_t active = 0;              // the engine has them now
        std::int64_t prompt_tokens = 0;       // computed, not from a cache
        std::int64_t generated_tokens = 0;    // without the ends of replies

        // The time of the engine's steps, in microseconds: of all, and of
        // those that read prompts, which may write replies as well
        std::int64_t step_us = 0;
        std::int64_t prompt_step_us = 0;

        // Sums over the requests that got a first token, in microseconds:
        // from the agent's request until the engine took it, from there to
        // the first token, and from there to the end of the reply
        std::int64_t first_tokens = 0;
        std::int64_t waited_us = 0;
        std::int64_t prompt_us = 0;
        std::int64_t reply_us = 0;

        // the tokens of these requests after their first ones, with the ends of
        // the replies, which take a step as well
        std::int64_t further_tokens = 0;

        device_counts device{};    // when the last step ended
    };

    // What a model answers: its numbers, and the times of single requests that
    // whoever asks doesn't have yet
    struct model_report
    {
        model_counts counts;

        // From the agent's request to the first token of the reply, in
        // microseconds, of the requests that counts.first_tokens counts:
        // without as many of the first ones as the caller has
        std::vector<std::int64_t> first_token_us{};
    };
}    // namespace agents
