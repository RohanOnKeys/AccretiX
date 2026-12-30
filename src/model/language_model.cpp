//  Copyright (c) 2026 TheHPXProject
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
#include "model/engine_setup.hpp"
#include "model/kv_link.hpp"
#include "model/language_model_options.hpp"
#include "model/prefix_stats.hpp"
#include "model/prompt_tokens.hpp"
#include "model/reply_parsing.hpp"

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

        // the most tokens of one reply: enough for one call of a tool
        constexpr std::int32_t max_reply_tokens = 256;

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
        hpx::future<request_result> submit(submit_request request);

        // The router asks once for each question: its cache isn't kept, nor
        // the texts of its replies.
        bool keeps_session(conversation const& c) const
        {
            return c.kind.name != router_name;
        }

        // the reply texts of the conversation's steps so far
        std::vector<detail::reply_text> replies_of(std::string const& key);

        // After a step: the reply's text goes with the history, until the
        // agent answers
        void remember(std::string const& key, std::size_t step,
            std::string const& text, parsed_reply const& parsed);

        void forget_replies(std::string const& key);

        // llama and store, which the engine uses, come before it, so that
        // they outlive it.
        detail::llama_setup llama;
        bool times;    // see language_model_options
        std::optional<detail::prefix_stats> prefix;
        std::optional<detail::kv_link> store;

        // the engine, and the HPX task that runs it
        std::optional<engine> decoder;
        hpx::future<void> running;

        // The engine never answers a request that it gets after its shutdown.
        // The mutex keeps the two in order: requests that are accepted come
        // before the shutdown, and are still answered.
        hpx::mutex stop_mutex;
        bool stopped = false;

        // the text of each reply of each agent's conversation, by step, until
        // the agent answers
        hpx::mutex replies_mutex;
        std::map<std::string, std::vector<detail::reply_text>> replies;

        std::atomic<std::int32_t> next_request{0};
    };

    language_model::impl::impl(language_model_options const& options)
      : llama(options)
      , times(options.times)
    {
        if (!options.prefix_stats.empty())
            prefix.emplace(options.prefix_stats, llama.vocab());

        engine_options run_options = llama.make_engine_options();
        run_options.lib.enable_responsiveness_timing = options.times;
        if (options.kv_store)
        {
            store.emplace(options.kv_store);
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

    hpx::future<request_result> language_model::impl::submit(
        submit_request request)
    {
        std::lock_guard<hpx::mutex> lock(stop_mutex);
        if (stopped)
            throw std::runtime_error("the language model was stopped");
        return decoder->submit_request(std::move(request)).result;
    }

    language_model::impl::~impl()
    {
        stop();
        decoder.reset();
    }

    std::vector<detail::reply_text> language_model::impl::replies_of(
        std::string const& key)
    {
        std::lock_guard<hpx::mutex> lock(replies_mutex);
        auto const it = replies.find(key);
        return it != replies.end() ? it->second :
                                     std::vector<detail::reply_text>();
    }

    void language_model::impl::remember(std::string const& key,
        std::size_t const step, std::string const& text,
        parsed_reply const& parsed)
    {
        std::lock_guard<hpx::mutex> lock(replies_mutex);

        // No request of a conversation follows its answer
        if (is_answer(parsed.call))
        {
            replies.erase(key);
            return;
        }

        // A step that was given up can end after the steps that followed
        // it; chat_inputs uses a text only with its call. A reply with
        // several calls is written into the history as its first call,
        // which is the one that runs, not as its text: with the text, the
        // model sees calls without results, and takes the one result for
        // all.
        std::vector<detail::reply_text>& texts = replies[key];
        texts.resize((std::max) (texts.size(), step + 1));
        texts[step] = {parsed.calls <= 1 ? text : std::string(), parsed.call};
    }

    void language_model::impl::forget_replies(std::string const& key)
    {
        std::lock_guard<hpx::mutex> lock(replies_mutex);
        replies.erase(key);
    }

    language_model::language_model(language_model_options const& options)
      : impl_(std::make_unique<impl>(options))
    {
    }

    language_model::~language_model() = default;

    tool_call language_model::next_call(conversation const& c,
        std::chrono::steady_clock::time_point const asked)
    {
        impl& m = *impl_;
        llama_vocab const* const vocab = m.llama.vocab();
        definition const& d = get_definition(c.kind);
        bool const keep = m.keeps_session(c);
        std::string const key = detail::conversation_key(c);

        // the chat, with the tools, as the template of the model writes it
        common_chat_session session(m.llama.templates(), vocab,
            detail::chat_inputs(d, c,
                keep ? m.replies_of(key) : std::vector<detail::reply_text>()));

        if (keep && m.store)
            m.store->restore(key, *m.decoder);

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
        std::vector<llama_token> prompt;
        if (m.prefix)
            prompt = request.prompt_tokens;
        request.decode_budget = max_reply_tokens;

        // the engine only tells the time of the first token of a stream
        request.want_stream = m.times;
        std::size_t const prompt_size = request.prompt_tokens.size();

        // The agent waits here without using a core, while the engine
        // decodes its request together with those of other agents.
        request_result const result = m.submit(std::move(request)).get();
        if (m.times)
            print_times(c, prompt_size, engine_time(asked), result);
        if (m.prefix)
            m.prefix->record(key, c.steps.size(), prompt, result);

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

        if (keep)
            m.remember(key, c.steps.size(), reply.text, parsed);
        return std::move(parsed.call);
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
        m.forget_replies(key);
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

    void language_model::stop()
    {
        impl_->stop();
    }
}    // namespace agents
