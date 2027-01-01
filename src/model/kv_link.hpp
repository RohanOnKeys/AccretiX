//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include <hpx/modules/futures.hpp>
#include <hpx/modules/naming_base.hpp>
#include <hpx/modules/synchronization.hpp>

#include "model/kv_costs.hpp"
#include "model/kv_store.hpp"
#include "model/language_model_options.hpp"

// the HPX engine of llama.cpp
#include "engine.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <string>

namespace agents::detail {

    // The prompt of a request
    struct prompt_size
    {
        std::size_t tokens = 0;

        // how many of them the engine doesn't compute again, as it has them
        // from other conversations
        std::size_t shared = 0;

        // Whether the conversation had requests before, so that the store
        // probably has a part of it
        bool begun = false;
    };

    // What links the language model (language_model.hpp) to the KV store
    // (kv_store.hpp): the model's owner epoch there, and the conversations
    // the model's engine has seen (asked or imported) and still holds, each
    // with its import, which a request of it waits for.
    class kv_link
    {
    public:
        // Claims the store, so that only this model writes there from now on.
        // how: see restore. times: whether to print how long each part and each
        // import takes
        explicit kv_link(hpx::id_type const& store,
            kv_restore how = kv_restore::fastest, bool times = false);

        // prints how many conversations it imported, how many the engine
        // evicted to the store, and how many it left to the engine
        ~kv_link();

        kv_link(kv_link const&) = delete;
        kv_link& operator=(kv_link const&) = delete;

        // After each step, the engine sends what the step added to a
        // conversation's cache to the store, with this model's owner epoch.
        // A part the store refuses makes the engine send the conversation
        // from its beginning the next time. A conversation the engine
        // evicts for room in its cache, and that the store then holds
        // whole, is imported from there by its next request; one the store
        // doesn't hold is prefilled. The engine's run waits for these
        // calls, before the engine goes, so this has to outlive it.
        void connect(engine_options& options);

        // A step of the engine computed so many tokens of prompts, see
        // kv_costs. The engine waits for this.
        void add_prefill(std::int32_t tokens, std::int64_t us);

        // Imports a conversation from the store before this model's first
        // request of it, if the store has parts of it: a model before this
        // one had the conversation. One that fails to import is prefilled,
        // as without the store. With kv_restore::fastest, so is one for which
        // that is probably faster, see kv_costs.
        void restore(
            std::string const& key, prompt_size const& prompt, engine& decoder);

        // The engine doesn't have the conversation's cache any more: its next
        // request restores it.
        void drop(std::string const& key);

        // The conversation has ended: the store forgets it, and takes none
        // of its parts until the next claim. Throws if the store refuses.
        void end(std::string const& key);

        // Claims the next store, and uses it from now on, see
        // language_model::use_store. One that isn't newer than the current
        // one is left alone: two replacements can arrive in the wrong order.
        // It may come from a checkpoint: it forgets the conversations that
        // have ended here.
        void replace(hpx::id_type const& store, std::uint64_t generation);

    private:
        // the store, this model's owner epoch there, and which store it is
        // (see state_locality)
        struct claimed_store
        {
            kv_store store;
            std::uint64_t owner = 0;
            std::uint64_t generation = 0;
        };

        // The store can be replaced at any time: every call takes a copy
        claimed_store current() const;

        // whether the engine computes the conversation again, see restore
        bool compute_again(prompt_size const& prompt);

        kv_costs costs() const;

        hpx::mutex known_mutex_;
        std::map<std::string, hpx::shared_future<void>> known_;
        std::set<std::string> ended_;    // guarded by known_mutex_
        mutable hpx::mutex current_mutex_;
        claimed_store current_;
        std::atomic<std::size_t> imported_{0};
        std::atomic<std::size_t> imported_tokens_{0};
        std::atomic<std::size_t> import_failed_{0};
        std::atomic<std::size_t> evicted_{0};
        std::atomic<std::size_t> computed_again_{0};

        // The imports wait for the first one, until its time is known
        hpx::binary_semaphore first_import_{1};
        mutable hpx::spinlock costs_mutex_;
        kv_costs costs_;    // guarded by costs_mutex_
        kv_restore const how_;
        bool const times_;
    };
}    // namespace agents::detail
