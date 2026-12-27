//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/hpx.hpp>

#include "model/kept_kv_store.hpp"

#include "agents/localities.hpp"
#include "model/kv_store_stats.hpp"
#include "model/model.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <mutex>
#include <tuple>
#include <utility>

namespace agents {

    struct kept_kv_store::shared
    {
        started_localities started;

        hpx::mutex mtx;
        hpx::condition_variable changed;
        in_use current;        // its id is invalid while the store is lost
        hpx::id_type where;    // the state locality
        model served;
        std::size_t created = 0;
        std::exception_ptr failed;    // no next store, get() throws it

        hpx::promise<void> stop;
        hpx::shared_future<void> stopped = stop.get_future().share();
    };

    namespace {

        // Creates a store on a newly started locality on this machine (the
        // host), which gets no agents, and returns the store and the locality
        std::pair<hpx::id_type, hpx::id_type> start_store(
            started_localities const& started)
        {
            hpx::id_type const where = started.start(false, true).target;
            return {create_kv_store_id(where), where};
        }

        // Tells the model about the next store. The model's locality may be
        // lost as well: the next model gets the store when it is created.
        void tell(model const& m, kept_kv_store::in_use const& store)
        {
            if (!m)
                return;
            try
            {
                m.use_kv_store(store.id, store.generation).get();
            }
            catch (std::exception const& e)
            {
                std::fprintf(stderr,
                    "kept KV store: the model doesn't get it: %s\n", e.what());
            }
        }

        // Creates the next store once the state locality is gone (see
        // watch_started_locality), and returns its locality
        hpx::id_type replace_store(kept_kv_store::shared& s)
        {
            hpx::chrono::high_resolution_timer const timer;
            {
                std::lock_guard<hpx::mutex> l(s.mtx);
                s.current.id = hpx::invalid_id;
            }

            hpx::id_type id, where;
            try
            {
                std::tie(id, where) = start_store(s.started);
            }
            catch (...)
            {
                // those waiting in get() get the error instead of waiting
                // for good; the watching ends with it
                {
                    std::lock_guard<hpx::mutex> l(s.mtx);
                    s.failed = std::current_exception();
                }
                s.changed.notify_all();
                throw;
            }
            kept_kv_store::in_use next;
            model served;
            {
                std::lock_guard<hpx::mutex> l(s.mtx);
                next = {id, s.current.generation + 1};
                s.current = next;
                s.where = where;
                ++s.created;
                served = s.served;
            }
            s.changed.notify_all();
            tell(served, next);
            std::printf("kept KV store: the state locality was lost, the next "
                        "store is there after %.3f s\n",
                timer.elapsed());
            return where;
        }
    }    // namespace

    kept_kv_store::kept_kv_store(started_localities const& started)
      : shared_(std::make_shared<shared>())
    {
        if (!started)
        {
            HPX_THROW_EXCEPTION(hpx::error::bad_parameter,
                "agents::kept_kv_store::kept_kv_store",
                "the state locality is started, this needs started "
                "localities");
        }
        shared_->started = started;
        auto const [id, where] = start_store(started);
        shared_->current = {id, 0};
        shared_->where = where;
        shared_->created = 1;
        watching_ = hpx::async([s = shared_]() {
            watch_started_locality(s->started, s->where, s->stopped,
                [&s]() { return replace_store(*s); });
        });
    }

    kept_kv_store::~kept_kv_store()
    {
        shared_->stop.set_value();
        try
        {
            watching_.get();
        }
        catch (std::exception const& e)
        {
            std::fprintf(stderr,
                "kept KV store: watching the state locality failed: %s\n",
                e.what());
        }
    }

    kept_kv_store::in_use kept_kv_store::get() const
    {
        std::unique_lock<hpx::mutex> l(shared_->mtx);
        shared_->changed.wait(l, [&]() {
            return static_cast<bool>(shared_->current.id) || shared_->failed;
        });
        if (!shared_->current.id)
            std::rethrow_exception(shared_->failed);
        return shared_->current;
    }

    void kept_kv_store::serve(model const& m, std::uint64_t const generation)
    {
        in_use current;
        {
            std::lock_guard<hpx::mutex> l(shared_->mtx);
            shared_->served = m;
            // A store that came after the one the model got. While there is
            // none, the next one goes to this model.
            if (!shared_->current.id ||
                shared_->current.generation == generation)
                return;
            current = shared_->current;
        }
        tell(m, current);
    }

    bool kept_kv_store::kill() const
    {
        hpx::id_type where;
        {
            std::lock_guard<hpx::mutex> l(shared_->mtx);
            where = shared_->where;
        }
        return shared_->started.kill(where);
    }

    std::size_t kept_kv_store::created() const
    {
        std::lock_guard<hpx::mutex> l(shared_->mtx);
        return shared_->created;
    }
}    // namespace agents
