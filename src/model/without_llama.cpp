//  Copyright (c) 2026-2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The language model in a build without llama.cpp (without
// ACCRETIX_WITH_LLAMA): it can't be created, so that the model component
// needs no case of its own for such a build.

#include "model/language_model.hpp"

#include <hpx/modules/synchronization.hpp>

#include "agents/conversation.hpp"
#include "model/language_model_options.hpp"
#include "model/model_counts.hpp"

#include <chrono>
#include <cstdint>
#include <stdexcept>

namespace agents {

    namespace {

        [[noreturn]] void no_llama()
        {
            throw std::runtime_error("this program is built without llama.cpp, "
                                     "see ACCRETIX_WITH_LLAMA");
        }
    }    // namespace

    struct language_model::impl
    {
    };

    language_model::language_model(language_model_options const&)
    {
        no_llama();
    }

    language_model::~language_model() = default;

    std::vector<tool_call> language_model::next_calls(conversation const&,
        std::chrono::steady_clock::time_point, hpx::stop_token const&)
    {
        no_llama();
    }

    void language_model::end(conversation const&)
    {
        no_llama();
    }

    void language_model::use_store(hpx::id_type const&, std::uint64_t)
    {
        no_llama();
    }

    model_report language_model::get_counts(std::int64_t) const
    {
        no_llama();
    }

    void language_model::stop()
    {
        no_llama();
    }
}    // namespace agents
