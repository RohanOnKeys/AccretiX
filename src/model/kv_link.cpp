//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "model/kv_link.hpp"

#include <hpx/modules/functional.hpp>
#include <hpx/modules/futures.hpp>
#include <hpx/modules/synchronization.hpp>

#include "model/kv_costs.hpp"
#include "model/kv_store.hpp"
#include "model/language_model_options.hpp"
#include "model/session_parts_store.hpp"

// the HPX engine of llama.cpp
#include "engine.h"
#include "session_parts.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace agents::detail {

    namespace {

        using clock = std::chrono::steady_clock;

        double ms_since(clock::time_point const start)
        {
            return std::chrono::duration<double, std::milli>(
                clock::now() - start)
                .count();
        }

        // engine_us: how long the engine did nothing else meanwhile
        void print_added(session_part_header const& part,
            std::size_t const bytes, std::int64_t const engine_us,
            clock::time_point const start)
        {
            std::printf("KV store: saved tokens %u to %u of a conversation, "
                        "%.1f MiB, %.1f ms in the engine, %.1f ms to the "
                        "store\n",
                part.from, part.to, static_cast<double>(bytes) / (1 << 20),
                static_cast<double>(engine_us) / 1000, ms_since(start));
            std::fflush(stdout);
        }
    }    // namespace

    kv_link::kv_link(
        hpx::id_type const& store, kv_restore const how, bool const times)
      : how_(how)
      , times_(times)
    {
        current_.store = kv_store(store);
        kv_claim const claim = current_.store.claim().get();
        current_.owner = claim.owner;
        costs_ = claim.costs;
    }

    kv_link::~kv_link()
    {
        std::printf("language model: %zu conversations imported from the KV "
                    "store (%zu tokens), %zu imports failed, %zu "
                    "conversations evicted to it, %zu computed again instead "
                    "of asking it\n",
            imported_.load(), imported_tokens_.load(), import_failed_.load(),
            evicted_.load(), computed_again_.load());
    }

    void kv_link::connect(engine_options& options)
    {
        options.lib.part_sink = [this](session_part part) {
            claimed_store const to = current();
            if (!times_)
            {
                return to.store.add_part(std::move(part), to.owner, costs())
                    .then([](hpx::future<session_parts_store::added>&& f) {
                        f.get();
                    });
            }
            auto print = [header = part.header, bytes = part.payload.size(),
                             engine_us = part.engine_us, start = clock::now()] {
                print_added(header, bytes, engine_us, start);
            };
            return to.store.add_part(std::move(part), to.owner, costs())
                .then([print = std::move(print)](
                          hpx::future<session_parts_store::added>&& f) {
                    f.get();
                    print();
                });
        };
        options.lib.evict_sink = [this](std::string key, bool const stored) {
            if (stored)
            {
                ++evicted_;
                drop(key);
            }
        };
    }

    kv_costs kv_link::costs() const
    {
        std::lock_guard<hpx::spinlock> lock(costs_mutex_);
        return costs_;
    }

    void kv_link::add_prefill(std::int32_t const tokens, std::int64_t const us)
    {
        std::lock_guard<hpx::spinlock> lock(costs_mutex_);
        costs_.computing.add(tokens, static_cast<double>(us));
    }

    bool kv_link::compute_again(prompt_size const& prompt)
    {
        if (how_ == kv_restore::from_store)
            return false;

        auto const tokens = static_cast<double>(prompt.tokens);
        auto const shared = static_cast<double>(prompt.shared);
        kv_costs expected;
        {
            std::lock_guard<hpx::spinlock> lock(costs_mutex_);
            expected = costs_;
            if (how_ == kv_restore::fastest)
            {
                if (!expected.compute_again(tokens, shared))
                    return false;
                if (prompt.begun)
                    costs_.expect_faster_import();
            }
        }
        if (!prompt.begun)
            return true;

        ++computed_again_;
        if (times_ && how_ == kv_restore::fastest)
        {
            std::printf("KV store: not asked for a conversation of %zu tokens, "
                        "computing it takes probably %.1f ms instead of %.1f "
                        "ms\n",
                prompt.tokens,
                expected.computing.expected_us(tokens - shared) / 1000,
                expected.importing.expected_us(tokens) / 1000);
            std::fflush(stdout);
        }
        return true;
    }

    void kv_link::restore(
        std::string const& key, prompt_size const& prompt, engine& decoder)
    {
        // A request of a conversation whose import is under way waits for it
        // (an agent that replaced one that was given up)
        hpx::promise<void> imported_here;
        {
            std::unique_lock<hpx::mutex> lock(known_mutex_);
            auto const [it, inserted] = known_.try_emplace(key);
            if (!inserted)
            {
                hpx::shared_future<void> const pending = it->second;
                lock.unlock();
                pending.wait();
                return;
            }
            it->second = imported_here.get_future().share();
            ended_.erase(key);    // asked again
        }
        auto const done = hpx::experimental::scope_exit(
            [&imported_here]() { imported_here.set_value(); });

        // Nothing to compare with yet: one import after the other, so that the
        // choice is there for the second one. That costs little, as they share
        // the way from the store anyway.
        bool const first =
            how_ == kv_restore::fastest && !costs().importing.known();
        if (first)
            first_import_.acquire();
        auto const next = hpx::experimental::scope_exit([this, first]() {
            if (first)
                first_import_.release();
        });
        if (compute_again(prompt))
            return;

        try
        {
            // in the layout of this engine's cache, which may differ from that
            // of the model that sent them (rows or a device's tiles)
            auto const asked = clock::now();
            std::vector<session_part> parts =
                current().store.parts(key, decoder.kv_layout()).get();
            if (parts.empty())
                return;
            double const from_store = ms_since(asked);
            std::uint32_t const imported = parts.back().header.to;
            auto const start = clock::now();
            session_import_times const into_cache =
                decoder.import_parts(key, std::move(parts)).get();
            {
                double const us = ms_since(asked) * 1000;
                std::lock_guard<hpx::spinlock> lock(costs_mutex_);
                costs_.importing.add(imported, us);
            }
            if (times_)
            {
                auto const ms = [](std::int64_t us) { return us / 1000.0; };
                std::printf("KV store: restored %u tokens of a conversation, "
                            "%.1f ms from the store, %.1f ms into the cache "
                            "(%.1f waiting, %.1f checking, %.1f in the engine, "
                            "%.1f writing, %.1f until taken over)\n",
                    imported, from_store, ms_since(start),
                    ms(into_cache.waited_us), ms(into_cache.checked_us),
                    ms(into_cache.engine_us), ms(into_cache.written_us),
                    ms(into_cache.taken_over_us));
                std::fflush(stdout);
            }
            ++imported_;
            imported_tokens_ += imported;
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

    // The engine evicted the conversation, or freed its cache with a request
    // that was cancelled. One whose import is under way stays: the import
    // brings it back. A request that came before this report finds the
    // conversation in the engine, and the import finds it there too; one that
    // the engine has lost again before its request is prefilled.
    void kv_link::drop(std::string const& key)
    {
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
            ended_.insert(key);
        }

        // A store that was replaced meanwhile has gone with its locality,
        // and replace() tells the next one
        claimed_store const from = current();
        try
        {
            from.store.erase(key, from.owner).get();
        }
        catch (std::exception const&)
        {
            if (current().generation == from.generation)
                throw;
        }
    }

    void kv_link::replace(
        hpx::id_type const& store, std::uint64_t const generation)
    {
        if (generation <= current().generation)
            return;

        // claimed without the lock, so that the calls to the current store
        // don't wait for it
        kv_store next(store);
        std::uint64_t const owner = next.claim().get().owner;
        {
            std::lock_guard<hpx::mutex> l(current_mutex_);
            if (generation <= current_.generation)
                return;
            current_ = {next, owner, generation};
        }

        // Those that end from now on are erased there by end(). Nobody waits
        // for these calls: the store may be lost again, and one that stays
        // only takes memory.
        std::set<std::string> ended;
        {
            std::lock_guard<hpx::mutex> lock(known_mutex_);
            ended = ended_;
        }
        for (std::string const& key : ended) [[maybe_unused]]
            auto const erased = next.erase(key, owner);
    }

    kv_link::claimed_store kv_link::current() const
    {
        std::lock_guard<hpx::mutex> l(current_mutex_);
        return current_;
    }
}    // namespace agents::detail
