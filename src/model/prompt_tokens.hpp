//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The tokens of the prompts of the language model (language_model.hpp)

#pragma once

// llama.cpp: the vocabulary and the chat templates
#include "chat.h"
#include "llama.h"

#include <string>
#include <vector>

namespace agents::detail {

    // A text as tokens, with its special tokens parsed (for Qwen3
    // <|im_start|>)
    std::vector<llama_token> tokenize_with_special(
        llama_vocab const* vocab, std::string const& text);

    // The prompt as tokens. The template's own text holds special tokens
    // (for Qwen3 <|im_start|>). The texts of the messages (the question,
    // the results of tools and the model's replies) are marked as input:
    // a control token spelled out in one of them is tokenized as plain
    // text, as llama.cpp's server does it, so that a message can't end
    // its turn or start another. Tokens that aren't control tokens, like
    // <tool_call>, are kept, as the model writes them in its replies.
    //
    // Tokenized part by part, a prompt splits tokens where a message and
    // the template's text meet (the "." at the end of a message and the
    // "\n\n" after it, which are one token in the whole text), so the
    // model would see texts tokenized as it never saw them in training.
    // A prompt whose messages hold no control token is therefore
    // tokenized as a whole; only a prompt with one is tokenized part by
    // part.
    //
    // Only with a vocabulary that tokenizes parts alike (BPE without a
    // prepended space: Qwen, Llama 3): one that puts a space before each
    // text tokenized by itself would change the messages. With a
    // vocabulary that does, a prompt is tokenized as a whole, and a
    // control token spelled out in a message stays a control token.
    std::vector<llama_token> tokenize_prompt(
        llama_vocab const* vocab, common_chat_prompt const& prompt);

    // The prompt as the model saw it when it wrote the replies in it.
    //
    // The generation prompt that ends a prompt can be more than the
    // beginning of a reply in the history: with thinking off, Qwen3's
    // template ends the prompt with an empty think block, but writes the
    // replies in the history without it. A prompt then differs from the
    // previous prompt and its reply before the end of the previous
    // prompt, and the engine trims and prefills all that follows. Here
    // each reply in the history begins with the whole generation prompt
    // again, so that a prompt continues the previous one and its reply.
    //
    // The beginning of a reply is the longest beginning of the generation
    // prompt that the history has (for Qwen3: <|im_start|>assistant\n),
    // at least two tokens long, so that it isn't the beginning of every
    // message. With a vocabulary that tokenizes parts alike, the texts of
    // the messages can't hold it, as tokenize_prompt tokenizes control
    // tokens in them as plain text; with another one a message can, and
    // the rest of the generation prompt is inserted there as well.
    // Nothing changes if the history has no reply yet, or if its replies
    // have the whole generation prompt already.
    std::vector<llama_token> with_generation_prompts(
        std::vector<llama_token> const& prompt,
        std::vector<llama_token> const& generation);
}    // namespace agents::detail
