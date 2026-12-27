//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "model/prefix_stats.hpp"

#include <hpx/modules/format.hpp>
#include <hpx/modules/synchronization.hpp>

// llama.cpp's tokens, and the results of the HPX engine of llama.cpp
#include "common.h"
#include "llama.h"
#include "types.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <iterator>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace agents::detail {

    namespace {

        // a few tokens from `from` on as text, on one line
        std::string some_text(llama_vocab const* vocab,
            std::vector<llama_token> const& tokens, std::size_t const from)
        {
            std::span<llama_token const> const all(tokens);
            std::size_t const first = (std::min) (tokens.size(), from);
            std::string text;
            for (llama_token const token : all.subspan(first,
                     (std::min) (tokens.size() - first, std::size_t(12))))
            {
                text += common_token_to_piece(vocab, token, true);
            }
            std::ranges::replace(text, '\n', '|');
            std::ranges::replace(text, '\t', ' ');
            return text;
        }
    }    // namespace

    prefix_stats::prefix_stats(
        std::string const& path, llama_vocab const* const vocab)
      : file_(std::fopen(path.c_str(), "a"))
      , vocab_(vocab)
      , model_(static_cast<long long>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch())
                .count()))
    {
        if (!file_)
            throw std::runtime_error(hpx::util::format("can't write {}", path));
        std::fseek(file_.get(), 0, SEEK_END);
        if (std::ftell(file_.get()) == 0 &&
            (std::fputs("model\tconversation\tstep\tprompt\tkept\tmatched\t"
                        "previous_prompt\treuse\tprefill\tprefill_session\t"
                        "engine\tkept_after\tprompt_after\n",
                 file_.get()) < 0 ||
                std::fflush(file_.get()) != 0))
        {
            throw std::runtime_error(hpx::util::format("can't write {}", path));
        }
    }

    // What the engine would do with a session for each conversation, as it
    // decides in admit_one: it keeps the prompt and the reply of a request,
    // without the last token of the reply, which never enters the cache. A
    // request that continues what is kept exactly prefills only the rest.
    // One that shares only a prefix with it does the same if the prefix
    // has at least lcp_min_tokens tokens, after the rest of what is kept is
    // trimmed. Otherwise it prefills its whole prompt. This assumes that
    // what is kept is never evicted.
    void prefix_stats::record(std::string const& key, std::size_t const step,
        std::vector<llama_token> const& prompt, request_result const& result)
    {
        // the engine's k_lcp_min_tokens (engine.cpp), which it doesn't
        // export
        constexpr std::size_t lcp_min_tokens = 32;

        std::vector<llama_token> const& generated = result.generated_tokens;

        std::lock_guard<hpx::mutex> lock(mutex_);
        auto [it, first] = previous_.try_emplace(key);
        previous_request& p = it->second;
        if (first)
            p.number = previous_.size();

        auto const mismatch = std::ranges::mismatch(p.kept, prompt);
        auto const matched = static_cast<std::size_t>(
            std::distance(p.kept.begin(), mismatch.in1));

        char const* reuse = "none";
        std::size_t prefill_session = prompt.size();
        if (!first && matched != 0 && matched < prompt.size())
        {
            if (matched == p.kept.size())
            {
                reuse = "exact";
                prefill_session = prompt.size() - matched;
            }
            else if (matched >= lcp_min_tokens)
            {
                reuse = "prefix";
                prefill_session = prompt.size() - matched;
            }
            else
            {
                reuse = "short";
            }
        }

        int const written = std::fprintf(file_.get(),
            "%lld\t%zu\t%zu\t%zu\t%zu\t%zu\t%zu\t%s\t%zu\t%zu\t%s\t%s\t%s\n",
            model_, p.number, step, prompt.size(), p.kept.size(), matched,
            p.prompt, reuse, prompt.size(), prefill_session,
            admission_source_name(result.admission_src),
            some_text(vocab_, p.kept, matched).c_str(),
            some_text(vocab_, prompt, matched).c_str());
        if ((written < 0 || std::fflush(file_.get()) != 0) && !failed_)
        {
            // The measurement is incomplete, the reply is still valid.
            failed_ = true;
            std::fputs("language model: the measurement of the prefill "
                       "(--model-prefix-stats) can't be written, it is "
                       "incomplete from here\n",
                stderr);
        }

        p.prompt = prompt.size();
        p.kept = prompt;
        p.kept.insert(p.kept.end(), generated.begin(), generated.end());
        if (!generated.empty())
            p.kept.pop_back();
    }
}    // namespace agents::detail
