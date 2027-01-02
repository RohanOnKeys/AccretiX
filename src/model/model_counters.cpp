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
#include "model/model_totals.hpp"

#include <chrono>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace agents {

    namespace {

        using clock = std::chrono::steady_clock;

        // A model that doesn't answer in this time may be lost: the counters
        // show its last known numbers then
        constexpr std::chrono::milliseconds answer_limit(200);

        // The numbers of all models of this run
        class all_counts
        {
        public:
            void follow(model m)
            {
                // the previous model is released after the lock
                std::lock_guard<hpx::spinlock> lock(mutex_);
                totals_.next_model();
                std::swap(current_, m);
            }

            model_counts get()
            {
                model asked;
                model_totals::question question;
                {
                    std::lock_guard<hpx::spinlock> lock(mutex_);
                    asked = current_;
                    question = totals_.ask();
                }

                // not under the lock, as this waits
                model_report answer;
                bool const answered = ask(asked, question.known, answer);

                std::lock_guard<hpx::spinlock> lock(mutex_);
                if (answered)
                    totals_.add_answer(question, answer);
                return totals_.sum();
            }

            // see model_totals; get() must have counted these requests
            std::vector<std::int64_t> first_token_us(
                std::int64_t const earlier, std::int64_t const n)
            {
                std::lock_guard<hpx::spinlock> lock(mutex_);
                return totals_.first_token_us(earlier, n);
            }

        private:
            static bool ask(
                model const& m, std::int64_t const known, model_report& answer)
            {
                // a model that is still being created has done nothing yet
                if (!m.valid() || !m.is_ready())
                    return false;
                try
                {
                    hpx::future<model_report> report = m.get_counts(known);
                    if (report.wait_for(answer_limit) !=
                        hpx::future_status::ready)
                    {
                        return false;
                    }
                    answer = report.get();
                    return true;
                }
                catch (std::exception const&)
                {
                    return false;    // lost, or it couldn't be created
                }
            }

            hpx::spinlock mutex_;
            model current_;
            model_totals totals_;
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
            std::int64_t first_tokens_before = 0;
        };

        // the average in nanoseconds, HPX's unit for times
        std::int64_t average_ns(std::int64_t const us, std::int64_t const n)
        {
            return n == 0 ? 0 : us * 1000 / n;
        }

        std::int64_t first_token_ns(change const& c, std::int64_t const percent)
        {
            return percentile(counts().first_token_us(
                                  c.first_tokens_before, c.counts.first_tokens),
                       percent) *
                1000;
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

                change c;
                {
                    std::lock_guard<hpx::spinlock> lock(from->mutex);

                    // otherwise somebody else has reset the counter meanwhile
                    if (now >= from->time &&
                        now_counts.revision >= from->counts.revision)
                    {
                        c = {.counts = add(now_counts, from->counts, -1),
                            .us = std::chrono::duration_cast<
                                std::chrono::microseconds>(now - from->time)
                                .count(),
                            .first_tokens_before = from->counts.first_tokens};
                        if (reset)
                        {
                            from->counts = now_counts;
                            from->time = now;
                        }
                    }
                }
                c.counts.active = now_counts.active;    // not a sum

                // not under the lock, as this may take another one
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
        install("time/first-token-median",
            "the time to the first token that half of the requests don't "
            "exceed",
            "ns", [](change const& c) { return first_token_ns(c, 50); });
        install("time/first-token-99",
            "the time to the first token that 99 % of the requests don't "
            "exceed",
            "ns", [](change const& c) { return first_token_ns(c, 99); });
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

        // The same for all that the device tells
        auto const install_device = [](std::string const& name,
                                        std::string const& help,
                                        std::string const& unit,
                                        std::int64_t device_counts::* member) {
            install("device/" + name, help, unit,
                [member](change const& c) { return c.counts.device.*member; });
        };
        install_device("waiting",
            "time that the model has waited for the Tensix cores", "ns",
            &device_counts::waiting_ns);
        install_device("preparing",
            "time to find out what the Tensix cores have to do", "ns",
            &device_counts::preparing_ns);
        install_device("sending",
            "time to write commands into the card's queue, with waiting for "
            "space in it",
            "ns", &device_counts::sending_ns);
        install_device("reading",
            "time to read positions, masks and tokens from the card's memory "
            "while it computes a step",
            "ns", &device_counts::reading_ns);
        install_device("copying",
            "time to copy tensors to and from the card's memory", "ns",
            &device_counts::copying_ns);
        install_device("on-cpu",
            "time of operations that the CPU has computed for the Tensix "
            "cores, as they have no program that fits",
            "ns", &device_counts::on_host_ns);
        install_device("operations/on-cpu", "the number of these operations",
            "", &device_counts::on_host);
        install_device("operations/lists",
            "lists of several operations that were sent to the Tensix cores",
            "", &device_counts::lists);
        install_device("operations/single",
            "operations that were sent to the Tensix cores one by one", "",
            &device_counts::singles);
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
