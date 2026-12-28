//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/hpx.hpp>

#include "agents/state_locality.hpp"

#include "agents/conversation_store.hpp"
#include "agents/hub.hpp"
#include "agents/localities.hpp"
#include "model/model.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <tuple>
#include <utility>

namespace agents {

    struct state_locality::shared
    {
        started_localities started;
        std::function<hpx::id_type(hpx::id_type const&)> make_kv_store;

        hpx::mutex mtx;
        hpx::condition_variable changed;
        in_use current;        // its conversations are invalid while it is lost
        hpx::id_type where;    // the state locality
        model served_model;
        hub served_hub;
        std::size_t created = 0;
        std::exception_ptr failed;    // no next stores, get() throws it

        hpx::promise<void> stop;
        hpx::shared_future<void> stopped = stop.get_future().share();
    };

    namespace {

        // Creates the stores on a newly started locality on this machine
        // (the host), which gets no agents, and returns them and the
        // locality
        std::pair<state_locality::in_use, hpx::id_type> start_stores(
            state_locality::shared const& s, std::uint64_t const generation)
        {
            hpx::id_type const where =
                s.started.start(locality_use::state).target;
            state_locality::in_use stores;
            stores.conversations = create_conversation_store(where);
            if (s.make_kv_store)
                stores.kv_store = s.make_kv_store(where);
            stores.generation = generation;
            return {stores, where};
        }

        // Tells the model and the hub about the next stores. Their
        // localities may be lost as well: the next ones get the stores when
        // they are created.
        void tell(model const& m, state_locality::in_use const& stores)
        {
            if (!m || !stores.kv_store)
                return;
            try
            {
                m.use_kv_store(stores.kv_store, stores.generation).get();
            }
            catch (std::exception const& e)
            {
                std::fprintf(stderr,
                    "state locality: the model doesn't get the next KV "
                    "store: %s\n",
                    e.what());
            }
        }

        void tell(hub const& h, state_locality::in_use const& stores)
        {
            if (!h)
                return;
            try
            {
                h.replace_conversation_store(
                     stores.conversations, stores.generation)
                    .get();
            }
            catch (std::exception const& e)
            {
                std::fprintf(stderr,
                    "state locality: the hub doesn't get the next "
                    "conversation store: %s\n",
                    e.what());
            }
        }

        // Creates the next stores once the state locality is gone (see
        // watch_started_locality), and returns its locality
        hpx::id_type replace_stores(state_locality::shared& s)
        {
            hpx::chrono::high_resolution_timer const timer;
            std::uint64_t generation = 0;
            {
                std::lock_guard<hpx::mutex> l(s.mtx);
                s.current.conversations = hpx::invalid_id;
                generation = s.current.generation + 1;
            }

            state_locality::in_use next;
            hpx::id_type where;
            try
            {
                std::tie(next, where) = start_stores(s, generation);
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
            model served_model;
            hub served_hub;
            {
                std::lock_guard<hpx::mutex> l(s.mtx);
                s.current = next;
                s.where = where;
                ++s.created;
                served_model = s.served_model;
                served_hub = s.served_hub;
            }
            s.changed.notify_all();
            tell(served_model, next);
            tell(served_hub, next);
            std::printf("state locality: lost, the next stores are there "
                        "after %.3f s\n",
                timer.elapsed());
            return where;
        }
    }    // namespace

    state_locality::state_locality(started_localities const& started,
        std::function<hpx::id_type(hpx::id_type const&)> make_kv_store)
      : shared_(std::make_shared<shared>())
    {
        if (!started)
        {
            HPX_THROW_EXCEPTION(hpx::error::bad_parameter,
                "agents::state_locality::state_locality",
                "the state locality is started, this needs started "
                "localities");
        }
        shared_->started = started;
        shared_->make_kv_store = std::move(make_kv_store);
        auto const [stores, where] = start_stores(*shared_, 0);
        shared_->current = stores;
        shared_->where = where;
        shared_->created = 1;
        watching_ = hpx::async([s = shared_]() {
            watch_started_locality(s->started, s->where, s->stopped,
                [&s]() { return replace_stores(*s); });
        });
    }

    state_locality::~state_locality()
    {
        shared_->stop.set_value();
        try
        {
            watching_.get();
        }
        catch (std::exception const& e)
        {
            std::fprintf(
                stderr, "state locality: watching it failed: %s\n", e.what());
        }
    }

    state_locality::in_use state_locality::get() const
    {
        std::unique_lock<hpx::mutex> l(shared_->mtx);
        shared_->changed.wait(l, [&]() {
            return static_cast<bool>(shared_->current.conversations) ||
                shared_->failed;
        });
        if (!shared_->current.conversations)
            std::rethrow_exception(shared_->failed);
        return shared_->current;
    }

    namespace {

        // Serves the model or the hub: it gets newer stores than those it was
        // created with at once
        template <typename Served>
        void serve_one(state_locality::shared& s, Served& served,
            Served const& next, std::uint64_t const generation)
        {
            state_locality::in_use current;

            // Holds the previous one afterwards: this may be its last
            // reference, which mustn't be released while the mutex is locked
            Served previous = next;
            {
                std::lock_guard<hpx::mutex> l(s.mtx);
                std::swap(served, previous);
                // While there are none, the next ones go to it
                if (!s.current.conversations ||
                    s.current.generation == generation)
                    return;
                current = s.current;
            }
            tell(next, current);
        }
    }    // namespace

    void state_locality::serve(model const& m, std::uint64_t const generation)
    {
        serve_one(*shared_, shared_->served_model, m, generation);
    }

    void state_locality::serve(hub const& h, std::uint64_t const generation)
    {
        serve_one(*shared_, shared_->served_hub, h, generation);
    }

    bool state_locality::kill() const
    {
        hpx::id_type where;
        {
            std::lock_guard<hpx::mutex> l(shared_->mtx);
            where = shared_->where;
        }
        if (!shared_->started.kill(where))
            return false;

        // Its stores are gone: get() waits for the next ones from now on,
        // instead of handing out these until the loss is noticed
        std::lock_guard<hpx::mutex> l(shared_->mtx);
        if (shared_->where == where)
            shared_->current.conversations = hpx::invalid_id;
        return true;
    }

    std::size_t state_locality::created() const
    {
        std::lock_guard<hpx::mutex> l(shared_->mtx);
        return shared_->created;
    }
}    // namespace agents
