//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "model/prompt_tokens.hpp"

// llama.cpp: the vocabulary and the chat templates
#include "chat.h"
#include "common.h"
#include "llama.h"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <ranges>
#include <span>
#include <string>
#include <vector>

namespace agents::detail {

    namespace {

        // whether a token is a control token (for Qwen3 <|im_end|>)
        bool is_control(llama_vocab const* vocab, llama_token const token)
        {
            return (llama_vocab_get_attr(vocab, token) &
                       (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_UNKNOWN)) !=
                0;
        }

        // whether a text holds a control token
        bool has_control_token(
            llama_vocab const* vocab, std::string const& text)
        {
            return std::ranges::any_of(tokenize_with_special(vocab, text),
                [vocab](llama_token const token) {
                    return is_control(vocab, token);
                });
        }

        // Whether texts tokenized one by one give the tokens of the whole
        // text, up to where they meet: a BPE vocabulary that doesn't put a
        // space before each text tokenized by itself. A SentencePiece
        // vocabulary with a space prefix does, and so does a BPE vocabulary
        // whose GGUF sets the metaspace prepend scheme "first", which
        // llama.h doesn't expose: a text tokenized by itself shows it.
        bool tokenizes_parts_alike(llama_vocab const* vocab)
        {
            if (llama_vocab_type(vocab) != LLAMA_VOCAB_TYPE_BPE)
                return false;
            std::vector<llama_token> const tokens = common_tokenize(
                vocab, "x", /*add_special=*/false, /*parse_special=*/false);
            if (tokens.empty())
                return false;
            // a space, or U+2581 where the vocabulary doesn't escape spaces
            std::string const piece =
                common_token_to_piece(vocab, tokens.front());
            return !piece.starts_with(' ') &&
                !piece.starts_with("\xE2\x96\x81");
        }
    }    // namespace

    std::vector<llama_token> tokenize_with_special(
        llama_vocab const* vocab, std::string const& text)
    {
        return common_tokenize(
            vocab, text, /*add_special=*/false, /*parse_special=*/true);
    }

    std::vector<llama_token> tokenize_prompt(
        llama_vocab const* vocab, common_chat_prompt const& prompt)
    {
        if (!tokenizes_parts_alike(vocab) ||
            std::ranges::none_of(
                prompt.parts, [vocab](common_chat_prompt_part const& part) {
                    return part.is_input() &&
                        has_control_token(vocab, part.text);
                }))
        {
            return tokenize_with_special(vocab, prompt.str());
        }

        std::vector<llama_token> result;
        for (common_chat_prompt_part const& part : prompt.parts)
        {
            for (llama_token const token :
                tokenize_with_special(vocab, part.text))
            {
                if (part.is_input() && is_control(vocab, token))
                {
                    std::ranges::copy(common_tokenize(vocab,
                                          llama_vocab_get_text(vocab, token),
                                          /*add_special=*/false,
                                          /*parse_special=*/false),
                        std::back_inserter(result));
                }
                else
                {
                    result.push_back(token);
                }
            }
        }
        return result;
    }

    std::vector<llama_token> with_generation_prompts(
        std::vector<llama_token> const& prompt,
        std::vector<llama_token> const& generation)
    {
        if (generation.size() < 3 || prompt.size() < generation.size() ||
            !std::equal(
                generation.rbegin(), generation.rend(), prompt.rbegin()))
        {
            return prompt;
        }
        auto const history_end =
            prompt.end() - static_cast<std::ptrdiff_t>(generation.size());

        auto const lengths =
            std::views::iota(std::size_t(2), generation.size()) |
            std::views::reverse;
        auto const longest =
            std::ranges::find_if(lengths, [&](std::size_t const n) {
                return std::search(prompt.begin(), history_end,
                           generation.begin(),
                           generation.begin() +
                               static_cast<std::ptrdiff_t>(n)) != history_end;
            });
        if (longest == lengths.end())
            return prompt;

        std::span<llama_token const> const head =
            std::span(generation).first(*longest);
        std::span<llama_token const> const rest =
            std::span(generation).subspan(*longest);

        // each place in the history that has the head, until there is none
        std::vector<llama_token> result;
        result.reserve(prompt.size() + 16 * rest.size());
        auto from = prompt.begin();
        while (true)
        {
            auto const at =
                std::search(from, history_end, head.begin(), head.end());
            result.insert(result.end(), from, at);
            if (at == history_end)
                break;

            auto const after = at + static_cast<std::ptrdiff_t>(head.size());
            result.insert(result.end(), head.begin(), head.end());
            bool const has_rest =
                static_cast<std::size_t>(history_end - after) >= rest.size() &&
                std::equal(rest.begin(), rest.end(), after);
            if (!has_rest)
                result.insert(result.end(), rest.begin(), rest.end());
            from = after;
        }
        result.insert(result.end(), history_end, prompt.end());
        return result;
    }
}    // namespace agents::detail
