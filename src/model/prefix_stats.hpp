//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include <hpx/modules/synchronization.hpp>

// llama.cpp's tokens, and the results of the HPX engine of llama.cpp
#include "llama.h"
#include "types.h"

#include <cstddef>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace agents::detail {

    // A measurement of the prefill that sessions of the engine would save
    // (--model-prefix-stats): for each request, the longest common prefix
    // with the tokens the engine would have kept of the previous request of
    // the same conversation, one line of a file for each request.
    class prefix_stats
    {
    public:
        // Appends to the file, as a hub that is created again creates the
        // model again, and writes the header into an empty one. Throws if
        // it can't.
        prefix_stats(std::string const& path, llama_vocab const* vocab);

        // the line of a request of the conversation with this key, at this
        // step, with this prompt
        void record(std::string const& key, std::size_t step,
            std::vector<llama_token> const& prompt,
            request_result const& result);

    private:
        // what is known of the previous request of a conversation
        struct previous_request
        {
            std::vector<llama_token> kept;
            std::size_t number = 0;    // of the conversation, from 1
            std::size_t prompt = 0;    // the tokens of its prompt
        };

        struct file_closer
        {
            void operator()(std::FILE* f) const
            {
                std::fclose(f);
            }
        };

        hpx::mutex mutex_;
        std::map<std::string, previous_request> previous_;
        std::unique_ptr<std::FILE, file_closer> file_;
        llama_vocab const* vocab_;

        // tells apart the models of one run: the time this one was created,
        // in ms since the epoch
        long long model_;

        bool failed_ = false;
    };
}    // namespace agents::detail
