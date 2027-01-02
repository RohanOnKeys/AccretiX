//  Copyright (c) 2026-2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "model/language_model.hpp"

#include <hpx/functional.hpp>
#include <hpx/modules/async_local.hpp>
#include <hpx/modules/futures.hpp>
#include <hpx/modules/synchronization.hpp>

#include "agents/conversation.hpp"
#include "agents/definition.hpp"
#include "agents/router.hpp"
#include "model/chat_prompt.hpp"
#include "model/device_times.hpp"
#include "model/engine_setup.hpp"
#include "model/kv_link.hpp"
#include "model/language_model_options.hpp"
#include "model/model_counts.hpp"
#include "model/prompt_tokens.hpp"
#include "model/reply_parsing.hpp"
#include "model/request_queue.hpp"

// llama.cpp: the model and its chat templates, and its HPX engine
#include "chat.h"
#include "common.h"
#include "engine.h"
#include "llama.h"
#include "types.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <map>
#include <mutex>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace agents {

    namespace {

        // The most tokens of one reply: enough for one call of a tool, or for
        // the questions to several agents at once
        std::int32_t max_reply_tokens(definition const& d)
        {
            return d.coordinates ? 1024 : 256;
        }

        // On the engine's clock, in microseconds
        std::int64_t engine_time(std::chrono::steady_clock::time_point const t)
        {
            return std::chrono::duration_cast<std::chrono::microseconds>(
                t.time_since_epoch())
                .count();
        }

        // The prompt has the tokens of the conversation's earlier requests as
        // well, which the engine may still have in its cache
        void print_times(conversation const& c, std::size_t const prompt_size,
            std::int64_t const asked, request_result const& r)
        {
            // the engine's times are negative for what didn't happen
            if (r.t_admitted_us < 0 || r.t_complete_us < 0)
                return;
            std::int64_t const first_token = r.t_first_publish_us < 0 ?
                r.t_complete_us :    // the reply is empty
                r.t_first_publish_us;
            auto const ms = [](std::int64_t const from, std::int64_t const to) {
                return static_cast<double>(to - from) / 1000;
            };
            std::printf("request: question %llu, step %zu: waited %.1f ms, "
                        "prompt of %zu tokens %.1f ms, reply of %zu tokens "
                        "%.1f ms\n",
                static_cast<unsigned long long>(c.number), c.steps.size(),
                ms(asked, r.t_admitted_us), prompt_size,
                ms(r.t_admitted_us, first_token), r.generated_tokens.size(),
                ms(first_token, r.t_complete_us));
            std::fflush(stdout);
        }

        // model_counts, for an engine that counts while others read. The lock is
        // taken for each step, and a few times for each request, but not for
        // each token.
        class running_counts
        {
        public:
            // a step of the engine, which waits for this, and what the device
            // has done until now
            void add_step(step_report const& step, device_counts const& device)
            {
                std::lock_guard<hpx::spinlock> lock(mutex_);
                ++counts_.revision;
                counts_.prompt_tokens += step.prompt_tokens;
                counts_.generated_tokens += step.new_tokens;
                counts_.step_us += step.duration_us;
                counts_.device = device;
                if (step.prompt_tokens != 0)
                    counts_.prompt_step_us += step.duration_us;
            }

            void start_request()
            {
                std::lock_guard<hpx::spinlock> lock(mutex_);
                ++counts_.revision;
                ++counts_.active;
            }

            void end_request()
            {
                std::lock_guard<hpx::spinlock> lock(mutex_);
                ++counts_.revision;
                --counts_.active;
            }

            // An answered request, asked at that time of the engine's clock,
            // for a reply of at most this many tokens
            void add_request(std::int64_t const asked,
                std::int64_t const max_tokens, request_result const& r)
            {
                std::lock_guard<hpx::spinlock> lock(mutex_);
                ++counts_.revision;
                ++counts_.requests;

                // the engine's times are negative for what didn't happen
                if (r.t_admitted_us < 0 || r.t_first_publish_us < 0 ||
                    r.t_complete_us < 0)
                {
                    return;
                }
                ++counts_.first_tokens;
                first_token_us_.push_back(r.t_first_publish_us - asked);
                counts_.waited_us += r.t_admitted_us - asked;
                counts_.prompt_us += r.t_first_publish_us - r.t_admitted_us;
                counts_.reply_us += r.t_complete_us - r.t_first_publish_us;

                // a reply that isn't cut off has an end, which isn't in it
                auto const tokens =
                    static_cast<std::int64_t>(r.generated_tokens.size());
                counts_.further_tokens +=
                    tokens < max_tokens ? tokens : tokens - 1;
            }

            // without the times of the first known requests
            model_report get(std::int64_t const known) const
            {
                std::lock_guard<hpx::spinlock> lock(mutex_);
                auto const first = first_token_us_.begin() +
                    std::clamp(known, std::int64_t(0), counts_.first_tokens);
                return {counts_, {first, first_token_us_.end()}};
            }

        private:
            mutable hpx::spinlock mutex_;
            model_counts counts_;
            // of all counts_.first_tokens requests, 8 bytes each
            std::vector<std::int64_t> first_token_us_;
        };

        // An answer that run_tool accepts ends the agent: one number
        bool is_answer(tool_call const& call)
        {
            return call.name == "answer" && call.arguments.size() == 1 &&
                std::isfinite(call.arguments[0]);
        }
    }    // namespace

    struct language_model::impl
    {
        explicit impl(language_model_options const& options);

        ~impl();

        // see language_model::stop
        void stop();

        // Runs the engine until its shutdown, and prints what it did
        void run();

        // Hands a request to the engine. Throws once it was stopped.
        submit_handle submit(submit_request request);

        // The router asks once for each question: its cache isn't kept.
        bool keeps_session(conversation const& c) const
        {
            return c.kind.name != router_name;
        }

        // How many tokens the prompt has in common with the last one of another
        // conversation with the same kind of agent: the engine has them
        // already, if it shares the beginnings of prompts
        std::size_t shared_tokens(std::string const& kind,
            std::string const& key, std::vector<llama_token> const& prompt)
        {
            if (!llama.shares_prefixes())
                return 0;
            std::lock_guard<hpx::mutex> lock(last_mutex);
            last_prompt& last = last_prompts[kind];
            auto const common =
                static_cast<std::size_t>(std::distance(last.tokens.begin(),
                    std::ranges::mismatch(last.tokens, prompt).in1));

            // the prompt can also be shorter than the conversation's last one
            if (last.key == key)
                return (std::min) (common, last.shared);
            last = {key, prompt, common};
            return common;
        }

        // counts, llama and store, which the engine uses, come before it, so
        // that they outlive it.
        running_counts counts;
        detail::llama_setup llama;
        detail::device_times device;    // without what loading the model took
        bool times;                     // see language_model_options
        std::optional<detail::kv_link> store;

        // the engine, and the HPX task that runs it
        std::optional<engine> decoder;
        hpx::future<void> running;

        // The engine never answers a request that it gets after its shutdown.
        // The mutex keeps the two in order: requests that are accepted come
        // before the shutdown, and are still answered.
        hpx::mutex stop_mutex;
        bool stopped = false;

        std::atomic<std::int32_t> next_request{0};

        // see shared_tokens
        struct last_prompt
        {
            std::string key;    // of the conversation
            std::vector<llama_token> tokens;
            std::size_t shared = 0;    // with the conversation before
        };
        hpx::mutex last_mutex;
        std::map<std::string, last_prompt> last_prompts;    // for each kind
    };

    language_model::impl::impl(language_model_options const& options)
      : llama(options)
      , times(options.times)
    {
        engine_options run_options = llama.make_engine_options();

        // for the counters (model_counters.hpp), and for options.times
        run_options.lib.enable_responsiveness_timing = true;
        run_options.lib.step_sink = [this](step_report const& step) {
            counts.add_step(step, device.get());
            if (store && step.prompt_tokens != 0)
                store->add_prefill(step.prompt_tokens, step.duration_us);
        };
        if (options.kv_store)
        {
            store.emplace(options.kv_store, options.restore, options.times);
            store->connect(run_options);
        }

        decoder.emplace(std::move(run_options));
        running = hpx::async(
            hpx::annotated_function([this] { run(); }, "run language model"));
    }

    void language_model::impl::run()
    {
        decoder->run();

        // The engine picks the tokens itself, without a message, if the
        // device can't
        engine_result const& result = decoder->result();
        std::string const picked = llama.samples_on_device() ?
            std::to_string(result.device_sampled_tokens) + " tokens" :
            std::string("off");
        std::printf("the model took %d steps, in passes of at most %u tokens; "
                    "picked on the device: %s\n",
            result.decode_calls, llama.tokens_per_pass(), picked.c_str());
        if (llama.guesses_tokens())
        {
            std::printf("guessed %lld tokens of the replies, %lld of them "
                        "right\n",
                static_cast<long long>(result.guessed_tokens),
                static_cast<long long>(result.guessed_right_tokens));
            if (result.guess_fillers != 0)
            {
                std::printf("filled up steps with %lld more tokens, so that "
                            "conversations could share a pass\n",
                    static_cast<long long>(result.guess_fillers));
            }
        }
        if (llama.shares_prefixes())
        {
            std::printf("shared beginnings of prompts: %d stored, %d requests "
                        "started with one, %lld tokens not computed again\n",
                result.shared_prefixes_kept_count,
                result.shared_prefix_admitted_count,
                static_cast<long long>(result.shared_prefix_tokens));
        }
        std::fflush(stdout);
    }

    void language_model::impl::stop()
    {
        {
            std::lock_guard<hpx::mutex> lock(stop_mutex);
            if (decoder && !stopped)
                decoder->request_shutdown();
            stopped = true;
        }
        if (running.valid())
            running.wait();
    }

    submit_handle language_model::impl::submit(submit_request request)
    {
        std::lock_guard<hpx::mutex> lock(stop_mutex);
        if (stopped)
            throw std::runtime_error("the language model was stopped");
        return decoder->submit_request(std::move(request));
    }

    language_model::impl::~impl()
    {
        stop();
        decoder.reset();
    }

    language_model::language_model(language_model_options const& options)
      : impl_(std::make_unique<impl>(options))
    {
    }

    language_model::~language_model() = default;

    std::vector<tool_call> language_model::next_calls(conversation const& c,
        std::chrono::steady_clock::time_point const asked,
        hpx::stop_token const& cancelled)
    {
        impl& m = *impl_;
        llama_vocab const* const vocab = m.llama.vocab();
        definition const& d = get_definition(c.kind);
        bool const keep = m.keeps_session(c);
        std::string const key = detail::conversation_key(c);

        // the chat, with the tools, as the template of the model writes it
        common_chat_session session(
            m.llama.templates(), vocab, detail::chat_inputs(d, c));

        std::vector<llama_token> const generation_prompt =
            detail::tokenize_with_special(vocab, session.generation_prompt());

        submit_request request;
        request.request_id = m.next_request++;
        request.prompt_tokens =
            detail::tokenize_prompt(vocab, session.prompt());
        if (keep)
        {
            request.prompt_tokens = detail::with_generation_prompts(
                request.prompt_tokens, generation_prompt);
            request.session_id = key;
        }

        // Not for a request that was cancelled just now: nobody may be left
        // who ends the conversation again
        if (cancelled.stop_requested())
            throw request_cancelled();

        // The reply has to fit in the cache as well: the engine ends, for all
        // conversations, if one of them runs out of cells.
        std::size_t const prompt_size = request.prompt_tokens.size();
        std::int64_t const room = m.llama.tokens_per_conversation() -
            static_cast<std::int64_t>(prompt_size);
        if (room <= 0)
        {
            // an hpx::exception: only this question ends with it (see
            // hub::answer)
            HPX_THROW_EXCEPTION(hpx::error::invalid_status,
                "agents::language_model::next_calls",
                "the conversation has {} tokens, no room is left for a reply",
                prompt_size);
        }
        auto const reply_tokens = static_cast<std::int32_t>(
            (std::min) (room, std::int64_t(max_reply_tokens(d))));

        if (keep && m.store)
        {
            m.store->restore(key,
                {.tokens = request.prompt_tokens.size(),
                    .shared = m.shared_tokens(
                        c.kind.name, key, request.prompt_tokens),
                    .begun = !c.steps.empty()},
                *m.decoder);
        }
        request.decode_budget = reply_tokens;

        // The agent waits here without using a core, while the engine
        // decodes its request together with those of other agents.
        request_result const result = [&] {
            m.counts.start_request();
            auto const ended =
                hpx::experimental::scope_exit([&m] { m.counts.end_request(); });
            // The import from the store can take a while
            if (cancelled.stop_requested())
                throw request_cancelled();
            submit_handle submitted = m.submit(std::move(request));

            // The engine ends it after its current step, and frees the
            // conversation's cache
            hpx::stop_callback const cancel(
                cancelled, [&m, token = submitted.token] {
                    m.decoder->cancel_request(token);
                });
            return submitted.result.get();
        }();
        if (result.status == request_status::cancelled)
        {
            // so the next request of the conversation restores it
            if (keep && m.store)
                m.store->drop(key);
            throw request_cancelled();
        }
        m.counts.add_request(engine_time(asked), reply_tokens, result);
        if (m.times)
            print_times(c, prompt_size, engine_time(asked), result);

        // the reply, up to its end
        common_chat_input reply;
        for (llama_token const token : result.generated_tokens |
                std::views::take_while([vocab](llama_token const t) {
                    return !llama_vocab_is_eog(vocab, t);
                }))
        {
            reply.append(common_token_to_piece(vocab, token, true), token);
        }
        parsed_reply parsed = parse_reply(d, session, reply);

        // A reply with calls that don't run is written into the history as
        // those that do, not as its text: with the text, the model sees calls
        // without results, and takes the results of the others for theirs.
        // No prompt follows an answer, unless it is refused because it comes
        // with other calls (see run_tools).
        bool const ends =
            parsed.calls.size() == 1 && is_answer(parsed.calls.front());
        if (keep && parsed.complete && !ends)
            parsed.calls.front().reply = std::move(reply.text);
        return std::move(parsed.calls);
    }

    void language_model::end(conversation const& c)
    {
        impl& m = *impl_;
        if (!m.keeps_session(c))
            return;
        std::string const key = detail::conversation_key(c);

        // The engine frees the conversation's cache at once, and returns
        // once its parts on their way are sent: a later eviction doesn't
        // send its tail to a store that has fenced it.
        m.decoder->end_session(key).get();
        if (m.store)
            m.store->end(key);
    }

    void language_model::use_store(
        hpx::id_type const& kv_store, std::uint64_t const generation)
    {
        if (!impl_->store)
        {
            throw std::invalid_argument(
                "this model was created without a KV store");
        }
        impl_->store->replace(kv_store, generation);
    }

    model_report language_model::get_counts(std::int64_t const known) const
    {
        return impl_->counts.get(known);
    }

    void language_model::stop()
    {
        impl_->stop();
    }
}    // namespace agents
