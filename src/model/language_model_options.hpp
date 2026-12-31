//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include <hpx/modules/naming_base.hpp>

#include <cstddef>
#include <cstdint>
#include <string>

namespace agents {

    // How the cache of a conversation comes back that the model lacks, after an
    // eviction or from a model before this one
    enum class kv_restore : std::uint8_t
    {
        fastest,       // the way that is probably faster, see kv_costs.hpp
        from_store,    // always from the KV store, if it has it
        compute        // always computed again; for measurements
    };

    // How the language model (language_model.hpp) is set up. An aggregate,
    // so that HPX can serialize it without further code (for at most 15
    // members).
    struct language_model_options
    {
        // The model, a GGUF file. With weights below it is only its name in
        // messages.
        std::string path;

        // The source (weights_source.hpp) that the model gets its weights from,
        // instead of reading the file; invalid: none
        hpx::id_type weights;

        // A file for a measurement of the prefill that sessions save, one
        // line for each request; empty: none. A model that is created again
        // appends to it.
        std::string prefix_stats;

        // The KV store (kv_store.hpp) that gets a part of each conversation's
        // cache after each step, and that restores the conversations this
        // model doesn't know; invalid: none. The store knows a
        // conversation by its kind, number and question, so a model with a
        // store serves one hub (see create_hub).
        hpx::id_type kv_store;

        // the number of requests the engine decodes together, at least 1
        std::size_t places = 0;

        // The conversations whose caches are kept beyond the places: the
        // engine has places + kept sequences, of which at most places
        // decode at a time. At most llama.cpp's 256 sequences in all, fewer
        // kept ones otherwise.
        std::size_t kept = 0;

        // the cells of the cache in all; 0: 4096 for each sequence
        std::size_t kv_cells = 0;

        // How many beginnings of prompts the engine keeps for all
        // conversations, like the instructions and tools of each kind of
        // agent: a new conversation begins with a copy of its cache instead of
        // computing it again. 0: none. Each needs as much memory on the model's
        // locality as its cells in the cache. The replies can differ from
        // those without it, as the prompts are computed in other pieces.
        std::size_t shared_prefixes = 0;

        // the number of llama.cpp's compute threads
        int threads = 0;

        // How many tokens of a reply the engine may guess in each step, by
        // looking up what followed the last tokens before: in the conversation
        // and in recent replies to others. 0: none. The model checks the
        // guesses in the same step, and each right one saves a step. The
        // replies can differ from those without guesses only as llama.cpp
        // computes slightly different logits in steps of another size.
        int guessed_tokens = 0;

        // Whether all conversations share one cache, in which each can grow
        // as long as there are free cells, instead of a stream of kv_cells /
        // sequences cells for each sequence. A request whose prompt and reply
        // don't fit next to the others makes the engine evict conversations
        // that don't decode, least recently used first; with the KV store
        // each goes there first and its next request imports it.
        bool kv_unified = false;

        // Whether a device that computes the logits also picks the tokens,
        // so that the logits aren't copied to the host. Without effect if
        // the CPU computes them. Among tokens with equal logits, a device
        // may take another one than the host does.
        bool sample_on_device = false;

        // How the conversations come back from the KV store
        kv_restore restore = kv_restore::fastest;

        // Whether the model prints a line for each request, with how long it
        // has waited, read its prompt, and written its reply, and one for
        // each part of a cache that it saves or restores (kv_store). With
        // GGML_TENSIX_TIMES=1 in the environment, also what the backend for
        // the Tensix cores tells about its times.
        bool times = false;
    };
}    // namespace agents
