//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The numbers of all models of a run, put together from what each of them
// answers. The part of model_counters.cpp that needs no model, so that it can
// be tested with made-up answers.

#pragma once

#include <hpx/assert.hpp>

#include "model/model_counts.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace agents {

    // a + sign * b, member by member
    inline device_counts add(
        device_counts a, device_counts const& b, std::int64_t const sign = 1)
    {
        a.preparing_ns += sign * b.preparing_ns;
        a.sending_ns += sign * b.sending_ns;
        a.waiting_ns += sign * b.waiting_ns;
        a.reading_ns += sign * b.reading_ns;
        a.on_host_ns += sign * b.on_host_ns;
        a.copying_ns += sign * b.copying_ns;
        a.lists += sign * b.lists;
        a.singles += sign * b.singles;
        a.on_host += sign * b.on_host;
        return a;
    }

    inline model_counts add(
        model_counts a, model_counts const& b, std::int64_t const sign = 1)
    {
        a.revision += sign * b.revision;
        a.requests += sign * b.requests;
        a.active += sign * b.active;
        a.prompt_tokens += sign * b.prompt_tokens;
        a.generated_tokens += sign * b.generated_tokens;
        a.step_us += sign * b.step_us;
        a.prompt_step_us += sign * b.prompt_step_us;
        a.first_tokens += sign * b.first_tokens;
        a.waited_us += sign * b.waited_us;
        a.prompt_us += sign * b.prompt_us;
        a.reply_us += sign * b.reply_us;
        a.further_tokens += sign * b.further_tokens;
        a.device = add(a.device, b.device, sign);
        return a;
    }

    // The smallest of the values that at least this percentage of them doesn't
    // exceed, 0 if there are none
    inline std::int64_t percentile(
        std::vector<std::int64_t> values, std::int64_t const percent)
    {
        if (values.empty())
            return 0;
        auto const n = static_cast<std::int64_t>(values.size());
        auto const nth = values.begin() + ((n * percent + 99) / 100 - 1);
        std::nth_element(values.begin(), nth, values.end());
        return *nth;
    }

    // Not for several threads at the same time
    class model_totals
    {
    public:
        // From now on, the answers come from another model
        void next_model()
        {
            before_ = sum();
            before_.active = 0;    // its requests ended with it
            last_ = {};
            ++model_;
        }

        // What an answer belongs to: several can be under way, and arrive in
        // another order, or when there is another model
        struct question
        {
            std::uint64_t model = 0;
            // the times to the first token that the answer needn't have
            std::int64_t known = 0;
        };

        question ask() const
        {
            return {.model = model_, .known = last_.first_tokens};
        }

        // Ignores an answer that a later one or the next model has overtaken
        void add_answer(question const& asked, model_report const& answer)
        {
            if (asked.model != model_ ||
                answer.counts.revision < last_.revision)
            {
                return;
            }
            HPX_ASSERT(asked.known +
                    static_cast<std::int64_t>(answer.first_token_us.size()) ==
                answer.counts.first_tokens);

            // without those that another answer has brought meanwhile
            first_token_us_.insert(first_token_us_.end(),
                answer.first_token_us.begin() +
                    (last_.first_tokens - asked.known),
                answer.first_token_us.end());
            last_ = answer.counts;
        }

        model_counts sum() const
        {
            return add(before_, last_);
        }

        // The times of n requests, after the given number of earlier ones.
        // sum().first_tokens says how many there are.
        std::vector<std::int64_t> first_token_us(
            std::int64_t const earlier, std::int64_t const n) const
        {
            auto const first = first_token_us_.begin() + earlier;
            return {first, first + n};
        }

    private:
        std::uint64_t model_ = 0;
        model_counts before_;    // of the models before the current one
        model_counts last_;      // the last answer of the current one

        // of the requests with a first token in before_, then in last_
        std::vector<std::int64_t> first_token_us_;
    };
}    // namespace agents
