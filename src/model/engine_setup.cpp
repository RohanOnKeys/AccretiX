//  Copyright (c) 2026-2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "model/engine_setup.hpp"

#include <hpx/modules/format.hpp>
#include <hpx/modules/timing.hpp>

#include "model/held_device.hpp"
#include "model/language_model_options.hpp"
#include "model/load_weights.hpp"
#include "model/weights_source.hpp"

// llama.cpp: the model and its chat templates, and its HPX engine
#include "chat.h"
#include "common.h"
#include "engine.h"
#include "ggml-backend.h"
#include "llama-cpp.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string_view>

namespace agents::detail {

    namespace {

        // llama.cpp's backend is set up once per process
        void init_llama()
        {
            static std::once_flag once;
            std::call_once(once, [] {
                common_init();
                llama_backend_init();
            });
        }

        // The backend for the Tensix cores writes its times for debugging,
        // among many other lines of llama.cpp that nobody asked for
        void print_backend_times()
        {
            static std::once_flag once;
            std::call_once(once, [] {
                llama_log_set(
                    [](ggml_log_level const level, char const* const text,
                        void* const data) {
                        bool const times = level == GGML_LOG_LEVEL_DEBUG &&
                            std::string_view(text).starts_with("ggml-tensix: ");
                        common_log_default_callback(
                            times ? GGML_LOG_LEVEL_WARN : level, text, data);
                    },
                    nullptr);
            });
        }

        // The cells of the cache for each sequence, if the options don't
        // give the cells in all, and the room in a batch for each place
        constexpr std::int32_t tokens_per_sequence = 4096;
    }    // namespace

    llama_setup::llama_setup(language_model_options const& options)
    {
        // llama.cpp's limit (256): the conversations beyond it are evicted
        // from their sequences as without kept ones
        std::size_t const max_sequences = llama_max_parallel_sequences();
        if (options.places == 0 || options.places > max_sequences)
        {
            throw std::invalid_argument(hpx::util::format(
                "the language model needs 1 to {} places, not {}",
                max_sequences, options.places));
        }
        if (options.shared_prefixes >
            static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
        {
            throw std::invalid_argument(hpx::util::format(
                "the language model can't keep {} beginnings of prompts",
                options.shared_prefixes));
        }

        if (options.guessed_tokens < 0)
        {
            throw std::invalid_argument(
                hpx::util::format("the language model can't guess {} tokens",
                    options.guessed_tokens));
        }
        guessed_tokens_ = options.guessed_tokens;

        init_llama();
        if (options.times)
            print_backend_times();

        // The backend for the Tensix cores can't compute the attention for the
        // cells of several conversations in one stream. llama.cpp would do that
        // on the CPU, more than 200 times slower on a node of the card. Say so
        // before the weights are loaded.
        on_tensix_cores_ = ggml_backend_dev_by_name("Tensix") != nullptr;
        if (on_tensix_cores_ && options.kv_unified &&
            options.places + options.kept > 1)
        {
            throw std::invalid_argument(
                "the language model can't have one cache for several "
                "conversations on Tensix cores (--model-kv-unified). "
                "Without it, lower --places and --model-kept to keep fewer");
        }

        if (options.weights)
        {
            hpx::chrono::high_resolution_timer const timer;
            loaded_weights loaded;
            model_ = load_model(weights_source(options.weights),
                llama_model_default_params(), device_tile_functions(), &loaded,
                weights_writer());
            std::printf("language model: %zu bytes of weights sent, %zu of "
                        "them as tiles, %zu more were on the device, %zu "
                        "were written there by its holder, in %.3f s\n",
                loaded.tiles + loaded.values, loaded.tiles, loaded.kept,
                loaded.written, timer.elapsed());
            std::fflush(stdout);    // this process may be killed later
        }
        else
        {
            model_.reset(llama_model_load_from_file(
                options.path.c_str(), llama_model_default_params()));
        }
        if (!model_)
        {
            throw std::runtime_error(
                hpx::util::format("can't load the model {}", options.path));
        }

        // The context of an agent grows with each step: room for
        // tokens_per_sequence tokens each, unless the options give the
        // cells in all. A request is decoded as a whole, so the batch has
        // to hold the prompts of all places. The sequences beyond the
        // places only keep the caches of conversations between their
        // steps: no more than places requests decode at a time, as
        // model::ask lets only so many in.
        auto const places = static_cast<std::int32_t>(options.places);
        sequences_ = static_cast<std::int32_t>(options.places +
            (std::min) (options.kept, max_sequences - options.places));
        batch_tokens_ = places * tokens_per_sequence;

        // The cache has a stream of n_ctx / n_seq_max cells for each
        // sequence, or, unified, one stream of n_ctx cells that all
        // sequences share. Either is allocated as a whole here.
        if (options.kv_cells > std::numeric_limits<std::uint32_t>::max())
        {
            throw std::invalid_argument(hpx::util::format(
                "the language model's cache can't have {} cells",
                options.kv_cells));
        }
        llama_context_params params = llama_context_default_params();
        params.n_ctx = options.kv_cells != 0 ?
            static_cast<std::uint32_t>(options.kv_cells) :
            static_cast<std::uint32_t>(sequences_ * tokens_per_sequence);
        params.kv_unified = options.kv_unified;
        params.n_batch = static_cast<std::uint32_t>(batch_tokens_);
        params.n_seq_max = static_cast<std::uint32_t>(sequences_);
        params.n_threads = options.threads;
        params.n_threads_batch = options.threads;

        // The engine needs one output for each sequence, that of its last
        // token, and one for each guess: the logits, or the next token with
        // sample_on_device, which works only with this limit. llama.cpp also
        // reserves less memory with it.
        params.n_outputs_max_per_seq =
            static_cast<std::uint32_t>(1 + guessed_tokens_);
        params.n_outputs_max = params.n_seq_max * params.n_outputs_max_per_seq;

        // The programs for the Tensix cores take at most 32 tokens; llama.cpp
        // would compute larger steps on the CPU. They are fastest for 32 tokens
        // of one conversation that start at a multiple of 32.
        if (on_tensix_cores_)
        {
            params.n_ubatch = 32;
            params.ubatch_aligned = true;
        }

        context_.reset(llama_init_from_model(model_.get(), params));
        if (!context_)
        {
            throw std::runtime_error(hpx::util::format(
                "can't create a context for {}", options.path));
        }

        sample_on_device_ = options.sample_on_device;
        shared_prefixes_ = static_cast<std::int32_t>(options.shared_prefixes);
        vocab_ = llama_model_get_vocab(model_.get());
        templates_ = common_chat_templates_init(model_.get(), "");
    }

    std::int64_t llama_setup::tokens_per_conversation() const noexcept
    {
        return (std::min) (std::int64_t(llama_n_ctx_seq(context_.get())),
            std::int64_t(tokens_per_sequence));
    }

    engine_options llama_setup::make_engine_options() const
    {
        engine_options options;
        options.lib.ctx = context_.get();
        options.lib.vocab = vocab_;
        options.lib.n_vocab = llama_vocab_n_tokens(vocab_);
        options.lib.batch_capacity = batch_tokens_;
        options.lib.n_seq_max = sequences_;
        options.lib.initial_idle_slots = sequences_;
        options.lib.keep_alive = true;
        options.lib.sample_on_device = sample_on_device_;
        options.lib.max_shared_prefixes = shared_prefixes_;
        options.lib.max_guessed_tokens = guessed_tokens_;

        // llama.cpp computes a step in passes with equally many tokens of each
        // conversation, so different numbers of guesses take several passes.
        // The Tensix cores take nearly as long for one token as for 32, so
        // there it pays to fill up the shorter ones. On the CPU each filler
        // would cost its time.
        options.lib.pad_guesses = on_tensix_cores_ && guesses_tokens();
        return options;
    }
}    // namespace agents::detail
