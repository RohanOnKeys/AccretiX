//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include <hpx/config.hpp>
#include <hpx/modules/futures.hpp>
#include <hpx/modules/naming_base.hpp>

#include <cstddef>
#include <cstdint>
#include <string>

// What of the KV store (kv_store.hpp) is needed without llama.cpp's headers:
// main creates the store, hands its id to the model and reports on it.
// Defined only in a build with ACCRETIX_WITH_LLAMA.

namespace agents {

    // How much the KV store holds. An aggregate, so that HPX can serialize
    // it without further code, as the types of conversation.hpp.
    struct kv_store_stats
    {
        std::size_t sessions = 0;
        std::size_t parts = 0;
        std::size_t payload_bytes = 0;
        std::size_t added = 0;      // parts accepted so far
        std::size_t refused = 0;    // parts refused so far
        std::uint64_t owner = 0;    // the current owner epoch, 0: none yet
    };

    // Creates the KV store on the given locality, with its id managed on
    // locality 0, and returns its id. The directory is that of the parts in
    // its checkpoints, see server::kv_store.
    hpx::id_type create_kv_store_id(
        hpx::id_type const& where, std::string const& parts_directory = {});

    hpx::future<kv_store_stats> get_kv_store_stats(hpx::id_type const& store);

    // Writes a checkpoint of the store to the file, on the store's locality
    hpx::future<void> save_kv_store(
        hpx::id_type const& store, std::string const& path);

    // Creates the KV store on the given locality from such a checkpoint, and
    // returns its id. Throws if the file can't be read; of a conversation
    // whose parts can't, what comes before them is there.
    hpx::id_type restore_kv_store_id(
        hpx::id_type const& where, std::string const& path);
}    // namespace agents
