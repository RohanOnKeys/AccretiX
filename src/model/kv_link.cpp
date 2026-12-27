//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "model/kv_link.hpp"

#include <hpx/modules/functional.hpp>
#include <hpx/modules/futures.hpp>
#include <hpx/modules/synchronization.hpp>

#include "model/kv_store.hpp"
#include "model/session_parts_store.hpp"

// the HPX engine of llama.cpp
#include "engine.h"
#include "session_parts.h"

#include <cstdint>
#include <cstdio>
#include <exception>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace agents::detail {

    kv_link::kv_link(hpx::id_type const& store)
      : store_(store)
      , owner_(store_.claim().get())
    {
    }

    kv_link::~kv_link()
    {
        std::printf("language model: %zu conversations imported from the KV "
                    "store (%zu tokens), %zu imports failed, %zu "
                    "conversations evicted to it\n",
            imported_.load(), imported_tokens_.load(), import_failed_.load(),
            evicted_.load());
    }

    void kv_link::connect(engine_options& options)
    {
        options.lib.part_sink = [store = store_, owner = owner_](
                                    session_part part) {
            return store.add_part(std::move(part), owner)
                .then([](hpx::future<session_parts_store::added>&& f) {
                    f.get();
                });
        };
        options.lib.evict_sink = [this](std::string key, bool const stored) {
            if (stored)
                forget(key);
        };
    }

    void kv_link::restore(std::string const& key, engine& decoder)
    {
        // A request of a conversation whose import is under way waits for it
        // (an agent that replaced one that was given up)
        hpx::promise<void> imported_here;
        {
            std::unique_lock<hpx::mutex> lock(known_mutex_);
            auto const [it, first] = known_.try_emplace(key);
            if (!first)
            {
                hpx::shared_future<void> const pending = it->second;
                lock.unlock();
                pending.wait();
                return;
            }
            it->second = imported_here.get_future().share();
        }
        auto const done = hpx::experimental::scope_exit(
            [&imported_here]() { imported_here.set_value(); });
        try
        {
            std::vector<session_part> parts = store_.parts(key).get();
            if (parts.empty())
                return;
            std::uint32_t const tokens = parts.back().header.to;
            decoder.import_parts(key, std::move(parts)).get();
            ++imported_;
            imported_tokens_ += tokens;
        }
        catch (session_exists_error const&)
        {
            // The engine has the conversation's cache again: a request
            // came between its eviction and the report of it.
        }
        catch (std::exception const& e)
        {
            ++import_failed_;
            std::fprintf(stderr,
                "language model: can't import %s from the KV store: %s\n",
                key.c_str(), e.what());
        }
    }

    // A conversation the engine evicted: its next request imports it from
    // the store. One whose import is under way stays: the import brings it
    // back. A request that came between the eviction and this report finds
    // the conversation in the engine, and the import finds it there too;
    // one evicted again before its request is prefilled.
    void kv_link::forget(std::string const& key)
    {
        ++evicted_;
        std::lock_guard<hpx::mutex> lock(known_mutex_);
        if (auto const it = known_.find(key);
            it != known_.end() && it->second.is_ready())
        {
            known_.erase(it);
        }
    }

    void kv_link::end(std::string const& key)
    {
        {
            std::lock_guard<hpx::mutex> lock(known_mutex_);
            known_.erase(key);
        }
        store_.erase(key, owner_).get();
    }
}    // namespace agents::detail
