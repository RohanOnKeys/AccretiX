//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include <hpx/hpx.hpp>

#include "agents/hub.hpp"
#include "agents/localities.hpp"
#include "model/model.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace agents {

    // The checkpoints of the stores (#69)
    struct checkpoint_options
    {
        // where the state locality writes them, an absolute path; empty: none
        std::string directory;

        // The KV store is created with it (see server::kv_store); empty
        // without checkpoints
        std::string kv_parts_directory() const
        {
            return directory.empty() ? directory : directory + "/kv-parts";
        }

        // the time between two of them
        std::chrono::milliseconds every{10000};
    };

    // The state locality (--state-locality, #20): a started locality of its
    // own, without agents, on the host, with the conversation store and the
    // KV store if there is one, so that a failure in them can't take down
    // locality 0. Lives on locality 0: creates the stores on a locality it
    // starts, and once that locality is gone creates new stores on another
    // new one and gives them to the model (model::use_kv_store) and the hub
    // (hub::replace_conversation_store) it serves.
    //
    // With a directory for checkpoints, the state locality writes both
    // stores there from time to time, and once more at the end. The new
    // stores are created from the last checkpoints of this run, or empty
    // where there is none or it can't be read.
    //
    // What the new stores lack comes again: the hub writes each open question
    // with its next step. The model sends a session from its beginning again
    // if the store misses a part before the next one, and prefills what it
    // can't import. What they have too much goes: the hub and the model erase
    // what has ended since the checkpoint. A session with more tokens than
    // its conversation is cut back by the model's engine. No answer changes.
    //
    // If locality 0 is lost, the checkpoints are what is left. The program
    // doesn't start from them yet.
    class state_locality
    {
    public:
        // The stores with their generation: 0 for the first, one more for
        // each that replaced lost ones
        struct in_use
        {
            hpx::id_type kv_store;    // invalid: none
            hpx::id_type conversations;
            std::uint64_t generation = 0;
        };

        // \param started        the started localities, on locality 0
        // \param make_kv_store  creates a KV store on the given locality, and
        //                       returns its id; empty: no KV store
        // \param checkpoints    see checkpoint_options
        state_locality(started_localities const& started,
            std::function<hpx::id_type(hpx::id_type const&)> make_kv_store,
            checkpoint_options checkpoints = {});

        // Stops watching the state locality, after the last checkpoint
        ~state_locality();

        state_locality(state_locality const&) = delete;
        state_locality& operator=(state_locality const&) = delete;

        // The current stores. Waits while the state locality is lost, until
        // the next stores are there; throws if they couldn't be created.
        in_use get() const;

        // The model and the hub that get the next stores; generation: that of
        // the stores they were created with (see get), they get newer ones
        // at once. An empty one: none.
        void serve(model const& m, std::uint64_t generation);
        void serve(hub const& h, std::uint64_t generation);

        // For tests: kills the state locality, see started_localities, and
        // get() waits for the next stores. Returns false if that didn't
        // happen.
        bool kill() const;

        // How many times the stores were created so far
        std::size_t created() const;

        // What the state locality shares with the thread that watches it,
        // see state_locality.cpp
        struct shared;

    private:
        std::shared_ptr<shared> shared_;
        hpx::future<void> watching_;
        hpx::future<void> saving_;    // invalid without checkpoints
    };
}    // namespace agents
