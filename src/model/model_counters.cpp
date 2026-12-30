//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "model/model_counters.hpp"

#include <hpx/include/performance_counters.hpp>
#include <hpx/modules/futures.hpp>
#include <hpx/modules/runtime_distributed.hpp>
#include <hpx/modules/synchronization.hpp>

#include "model/model.hpp"
#include "model/model_counts.hpp"

#include <chrono>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

namespace agents {

    namespace {

        using clock = std::chrono::steady_clock;

        // A model that doesn't answer in this time may be lost: the counters
        // show its last known numbers then
        constexpr std::chrono::milliseconds answer_limit(200);

        // a + sign * b, member by member
        model_counts add(
            model_counts a, model_counts const& b, std::int64_t const sign = 1)
        {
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
            return a;
        }

        // The numbers of all models of this run
        class all_counts
        {
        public:
            void follow(model m)
            {
                // the previous model is released after the lock
                std::lock_guard<hpx::spinlock> lock(mutex_);
                before_ = add(before_, last_);
                before_.active = 0;    // its requests ended with it
                last_ = {};
                std::swap(current_, m);
                ++generation_;
            }

            model_counts get()
            {
                model asked;
                std::uint64_t generation = 0;
                {
                    std::lock_guard<hpx::spinlock> lock(mutex_);
                    asked = current_;
                    generation = generation_;
                }

                // not under the lock, as this waits
                model_counts counts;
                bool const answered = ask(asked, counts);

                std::lock_guard<hpx::spinlock> lock(mutex_);

                // An answer can be overtaken by a later one, or by the next
                // model
                if (answered && generation == generation_ &&
                    counts.step_us >= last_.step_us &&
                    counts.requests >= last_.requests)
                {
                    last_ = counts;
                }
                return add(before_, last_);
            }

        private:
            static bool ask(model const& m, model_counts& counts)
            {
                // a model that is still being created has done nothing yet
                if (!m.valid() || !m.is_ready())
                    return false;
                try
                {
                    hpx::future<model_counts> answer = m.get_counts();
                    if (answer.wait_for(answer_limit) !=
                        hpx::future_status::ready)
                    {
                        return false;
                    }
                    counts = answer.get();
                    return true;
                }
                catch (std::exception const&)
                {
                    return false;    // lost, or it couldn't be created
                }
            }

            hpx::spinlock mutex_;
            model current_;
            std::uint64_t generation_ = 0;
            model_counts before_;    // of the models before the current one
            model_counts last_;      // of the current one, when last asked
        };

        all_counts& counts()
        {
            static all_counts all;
            return all;
        }

        // What happened since a counter was last reset
        struct change
        {
            model_counts counts;
            std::int64_t us = 0;
        };

        // the average in nanoseconds, HPX's unit for times
        std::int64_t average_ns(std::int64_t const us, std::int64_t const n)
        {
            return n == 0 ? 0 : us * 1000 / n;
        }

        // Registers one type of counters. Each has its own start, which a reset
        // moves, as the counters are read and reset one by one.
        template <typename F>
        void install(std::string const& name, std::string const& help,
            std::string const& unit, F value)
        {
            struct start
            {
                hpx::spinlock mutex;
                model_counts counts;
                clock::time_point time = clock::now();
            };

            auto read = [value, from = std::make_shared<start>()](
                            bool const reset) -> std::int64_t {
                clock::time_point const now = clock::now();
                model_counts const now_counts = counts().get();

                std::lock_guard<hpx::spinlock> lock(from->mutex);

                // somebody else has reset the counter in between
                if (now < from->time ||
                    now_counts.step_us < from->counts.step_us)
                    return value(
                        change{.counts = {.active = now_counts.active}});

                change c{.counts = add(now_counts, from->counts, -1),
                    .us = std::chrono::duration_cast<std::chrono::microseconds>(
                        now - from->time)
                        .count()};
                c.counts.active = now_counts.active;    // not a sum
                if (reset)
                {
                    from->counts = now_counts;
                    from->time = now;
                }
                return value(c);
            };

            hpx::performance_counters::install_counter_type("/accretix/" + name,
                hpx::function<std::int64_t(bool)>(std::move(read)), help, unit);
        }
    }    // namespace

    void install_model_counters()
    {
        if (hpx::get_locality_id() != 0)
            return;

        install("requests/completed", "requests that the model has answered",
            "", [](change const& c) { return c.counts.requests; });
        install("requests/active", "requests that the model works on now", "",
            [](change const& c) { return c.counts.active; });

        install("tokens/generated", "tokens of the model's replies", "",
            [](change const& c) { return c.counts.generated_tokens; });
        install("tokens/prompt",
            "tokens of prompts that the model has computed, without those it "
            "had in its cache",
            "", [](change const& c) { return c.counts.prompt_tokens; });
        install("tokens/rate",
            "tokens of replies in a second, of all conversations together, "
            "since the last reset",
            "1/s", [](change const& c) {
                return c.us <= 0 ? std::int64_t(0) :
                                   c.counts.generated_tokens * 1000000 / c.us;
            });

        install("time/first-token",
            "average time from an agent's request to the first token of the "
            "reply: time/waiting and time/prompt together",
            "ns", [](change const& c) {
                return average_ns(c.counts.waited_us + c.counts.prompt_us,
                    c.counts.first_tokens);
            });
        install("time/waiting",
            "average time from an agent's request until the model starts with "
            "it",
            "ns", [](change const& c) {
                return average_ns(c.counts.waited_us, c.counts.first_tokens);
            });
        install("time/prompt",
            "average time from there to the first token of the reply", "ns",
            [](change const& c) {
                return average_ns(c.counts.prompt_us, c.counts.first_tokens);
            });
        install("time/next-token", "average time between two tokens of a reply",
            "ns", [](change const& c) {
                return average_ns(c.counts.reply_us, c.counts.further_tokens);
            });

        install("time/steps", "time that the model has worked", "ns",
            [](change const& c) { return c.counts.step_us * 1000; });
        install("time/prompt-steps",
            "the part of time/steps in which it has read at least one prompt",
            "ns",
            [](change const& c) { return c.counts.prompt_step_us * 1000; });
    }

    void count_model(model const& m)
    {
        counts().follow(m);
    }

    void finish_model_counts()
    {
        counts().get();
        counts().follow(model());
    }
}    // namespace agents
