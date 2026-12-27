//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include <hpx/hpx.hpp>

#include "agents/localities.hpp"
#include "model/model.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace agents {

    // The KV store on the state locality (--state-locality): a started
    // locality of its own, without agents, on the host, so that a failure
    // in the store can't take down locality 0. Lives on locality 0: creates
    // the store on a locality it starts, and once that locality is gone
    // creates a new, empty store on another new one and gives it to the
    // model it serves (model::use_kv_store). What the lost store held is
    // gone: the model sends each session from its beginning again with its
    // next part, and prefills a conversation the new store can't import
    // yet. No answer changes.
    class kept_kv_store
    {
    public:
        // A store with its generation: 0 for the first, one more for each
        // that replaced a lost one
        struct in_use
        {
            hpx::id_type id;
            std::uint64_t generation = 0;
        };

        // \param started  the started localities, on locality 0
        explicit kept_kv_store(started_localities const& started);

        // Stops watching the state locality
        ~kept_kv_store();

        kept_kv_store(kept_kv_store const&) = delete;
        kept_kv_store& operator=(kept_kv_store const&) = delete;

        // The current store. Waits while the state locality is lost, until
        // the next store is there; throws if it couldn't be created.
        in_use get() const;

        // The model that gets the next store; generation: that of the store
        // the model was created with (see get), the model gets a newer one
        // at once. An empty model: none.
        void serve(model const& m, std::uint64_t generation);

        // For tests: kills the state locality, see started_localities.
        // Returns false if that didn't happen.
        bool kill() const;

        // How many stores were created so far
        std::size_t created() const;

        // What the kept store shares with the thread that watches the state
        // locality, see kept_kv_store.cpp
        struct shared;

    private:
        std::shared_ptr<shared> shared_;
        hpx::future<void> watching_;
    };
}    // namespace agents
