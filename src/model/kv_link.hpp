//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include <hpx/modules/futures.hpp>
#include <hpx/modules/naming_base.hpp>
#include <hpx/modules/synchronization.hpp>

#include "model/kv_store.hpp"

// the HPX engine of llama.cpp
#include "engine.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>

namespace agents::detail {

    // What links the language model (language_model.hpp) to the KV store
    // (kv_store.hpp): the model's owner epoch there, and the conversations
    // the model's engine has seen (asked or imported) and still holds, each
    // with its import, which a request of it waits for.
    class kv_link
    {
    public:
        // Claims the store, so that only this model writes there from now on
        explicit kv_link(hpx::id_type const& store);

        // prints how many conversations it imported, and how many the engine
        // evicted to the store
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

        // Imports a conversation from the store before this model's first
        // request of it, if the store has parts of it: a model before this
        // one had the conversation. One that fails to import is prefilled,
        // as without the store.
        void restore(std::string const& key, engine& decoder);

        // The conversation has ended: the store forgets it, and takes none
        // of its parts until the next claim. Throws if the store refuses.
        void end(std::string const& key);

    private:
        // the engine evicted the conversation, see connect
        void forget(std::string const& key);

        hpx::mutex known_mutex_;
        std::map<std::string, hpx::shared_future<void>> known_;
        kv_store store_;
        std::uint64_t owner_;
        std::atomic<std::size_t> imported_{0};
        std::atomic<std::size_t> imported_tokens_{0};
        std::atomic<std::size_t> import_failed_{0};
        std::atomic<std::size_t> evicted_{0};
    };
}    // namespace agents::detail
