//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include <hpx/config.hpp>

#include <cstdint>

// What it costs to bring back the cache of a conversation: importing it from
// the KV store (kv_store.hpp), or computing it again. Both are measured while
// the model runs. Aggregates, so that HPX can serialize them without further
// code.

namespace agents {

    // The time that tokens took. Mostly the last ones: after `window` tokens,
    // the earlier ones count less and less.
    struct token_time
    {
        // several conversations
        static constexpr double window = 4096;

        double tokens = 0;
        double us = 0;

        void add(double const more_tokens, double const more_us)
        {
            tokens += more_tokens;
            us += more_us;
            if (tokens > window)
            {
                us *= window / tokens;
                tokens = window;
            }
        }

        bool known() const
        {
            return tokens > 0;
        }

        // how long so many tokens probably take, if known
        double expected_us(double const n) const
        {
            return us / tokens * n;
        }
    };

    struct kv_costs
    {
        token_time importing;
        token_time computing;

        // Whether computing a conversation of so many tokens again is probably
        // faster than importing it. The first ones don't have to be computed,
        // for instance as the model shares them between conversations. False if
        // one of the times isn't known yet.
        bool compute_again(double const tokens, double const shared) const
        {
            return importing.known() && computing.known() &&
                computing.expected_us(tokens - shared) <
                importing.expected_us(tokens);
        }

        // To be called for each conversation that is computed again: as no
        // import is measured then, imports are taken for a bit faster each
        // time, until one is tried. The slower they are, the longer that takes.
        void expect_faster_import()
        {
            importing.us *= 0.95;
        }
    };
}    // namespace agents
