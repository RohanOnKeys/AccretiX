//  Copyright (c) 2026-2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include "model/language_model_options.hpp"

// llama.cpp: the model and its chat templates, and its HPX engine
#include "chat.h"
#include "engine.h"
#include "llama-cpp.h"
#include "llama.h"

#include <cstdint>

namespace agents::detail {

    // llama.cpp's model and its context, as the language model
    // (language_model.hpp) needs them for the HPX engine of llama.cpp
    class llama_setup
    {
    public:
        // Loads the model, and creates a context with room for the places
        // and the kept conversations of the options. Throws if it can't.
        explicit llama_setup(language_model_options const& options);

        llama_vocab const* vocab() const noexcept
        {
            return vocab_;
        }

        common_chat_templates const* templates() const noexcept
        {
            return templates_.get();
        }

        // The options of a long-running engine for this context, with a
        // place for each request it decodes at the same time: the agents
        // submit their requests while it runs
        engine_options make_engine_options() const;

        // whether the device that computes the logits is asked to pick the
        // tokens as well
        bool samples_on_device() const noexcept
        {
            return sample_on_device_;
        }

        // whether conversations start with copies of common beginnings
        bool shares_prefixes() const noexcept
        {
            return shared_prefixes_ != 0;
        }

        // whether the engine guesses tokens of the replies
        bool guesses_tokens() const noexcept
        {
            return guessed_tokens_ != 0;
        }

        // the most tokens that llama.cpp computes at once
        std::uint32_t tokens_per_pass() const noexcept
        {
            return llama_n_ubatch(context_.get());
        }

        // The most tokens that a conversation can have, its next reply
        // included: those that its part of the cache has room for, and a batch
        // for each place, as a prompt may be computed as a whole.
        std::int64_t tokens_per_conversation() const noexcept;

    private:
        // freed in the reverse order: the context before the model
        common_chat_templates_ptr templates_;
        llama_model_ptr model_;
        llama_context_ptr context_;
        llama_vocab const* vocab_ = nullptr;

        // the tokens of a batch: the prompts of all places
        std::int32_t batch_tokens_ = 0;

        // the places and the kept conversations
        std::int32_t sequences_ = 0;

        // see samples_on_device
        bool sample_on_device_ = false;

        // how many beginnings of prompts the engine keeps for all
        // conversations, see shares_prefixes
        std::int32_t shared_prefixes_ = 0;

        // the most tokens the engine guesses for a reply in each step
        std::int32_t guessed_tokens_ = 0;

        // whether llama.cpp has its backend for the Tensix cores of a
        // Tenstorrent card, or for their emulation
        bool on_tensix_cores_ = false;
    };
}    // namespace agents::detail
