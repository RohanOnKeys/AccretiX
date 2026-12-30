//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/hpx.hpp>
#include <hpx/modules/checkpoint.hpp>

#include "agents/state_locality.hpp"

#include "agents/conversation_store.hpp"
#include "agents/hub.hpp"
#include "agents/localities.hpp"
#include "model/kv_store_stats.hpp"
#include "model/model.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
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

        // the last checkpoints of this run, empty: none yet
        std::string saved_conversations;
        std::string saved_kv_store;

        hpx::promise<void> stop;
        hpx::shared_future<void> stopped = stop.get_future().share();
    };

    namespace {

        // Restores a store from its checkpoint if there is one, otherwise or
        // if that fails creates a new one. Both return the store's id.
        template <typename Restore, typename Create>
        hpx::id_type restored_or_new(char const* const what,
            std::string const& path, Restore const& restore,
            Create const& create)
        {
            if (!path.empty())
            {
                try
                {
                    hpx::id_type id = restore(path);
                    std::printf("state locality: the next %s comes from its "
                                "checkpoint\n",
                        what);
                    return id;
                }
                catch (std::exception const& e)
                {
                    std::fprintf(stderr,
                        "state locality: the next %s is empty, its "
                        "checkpoint can't be read: %s\n",
                        what, e.what());
                }
            }
            return create();
        }

        // Creates the stores on a newly started locality on this machine
        // (the host), which gets no agents, and returns them and the
        // locality
        std::pair<state_locality::in_use, hpx::id_type> start_stores(
            state_locality::shared& s, std::uint64_t const generation)
        {
            hpx::id_type const where =
                s.started.start(locality_use::state).target;
            std::string saved_conversations;
            std::string saved_kv_store;
            {
                std::lock_guard<hpx::mutex> l(s.mtx);
                saved_conversations = s.saved_conversations;
                saved_kv_store = s.saved_kv_store;
            }

            state_locality::in_use stores;
            stores.conversations = restored_or_new(
                "conversation store", saved_conversations,
                [&](std::string const& path) {
                    return hpx::util::restore_checkpoint_from_file<
                        conversation_store>(where, path)
                        .get()
                        .get_id();
                },
                [&]() { return create_conversation_store(where); });
#if defined(ACCRETIX_HAVE_LLAMA)
            if (s.make_kv_store)
            {
                stores.kv_store = restored_or_new(
                    "KV store", saved_kv_store,
                    [&](std::string const& path) {
                        return restore_kv_store_id(where, path);
                    },
                    [&]() { return s.make_kv_store(where); });
            }
#endif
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

        state_locality::in_use present(state_locality::shared& s)
        {
            std::lock_guard<hpx::mutex> l(s.mtx);
            return s.current;
        }

        // The answer of a store of the given generation. A lost store may
        // never answer: this waits until it is replaced, or at the end of the
        // program for 10 s. So no two stores write a file at the same time.
        template <typename T>
        T answer(state_locality::shared& s, std::uint64_t const generation,
            hpx::future<T> f)
        {
            std::chrono::seconds const wait(10);
            while (f.wait_for(wait) != hpx::future_status::ready)
            {
                if (s.stopped.is_ready() || present(s).generation != generation)
                    throw std::runtime_error("the store doesn't answer");
            }
            return f.get();
        }

        // The checkpoints of a store and of those that replace it, one after
        // the other in the same file
        class store_checkpoints
        {
        public:
            explicit store_checkpoints(std::filesystem::path path)
              : path_(std::move(path))
            {
            }

            // Saves the store of the given generation, unless nothing has
            // changed since the last time. Returns whether it did.
            //
            // \param accepted  how many writes the store has accepted so far
            // \param held      how many conversations it has. Each change
            //                  shows in one of the two.
            // \param save      lets the store's locality write the file with
            //                  the given name
            template <typename Save>
            bool save(state_locality::shared& s, std::uint64_t const generation,
                std::size_t const accepted, std::size_t const held,
                Save const& save)
            {
                // A new store that nothing was written to yet leaves the
                // checkpoint of the lost one alone
                std::tuple const state(generation, accepted, held);
                if (accepted == 0 || state == saved_)
                    return false;

                // under another name first, so that the file with the right
                // name is always complete
                std::filesystem::path unfinished = path_;
                unfinished += ".new";
                answer(s, generation, save(unfinished.string()));
                std::filesystem::rename(unfinished, path_);
                saved_ = state;
                ++written_;
                return true;
            }

            std::size_t written() const
            {
                return written_;
            }

            std::string path() const
            {
                return path_.string();
            }

        private:
            std::filesystem::path path_;
            // the generation and the two numbers of the last one
            std::tuple<std::uint64_t, std::size_t, std::size_t> saved_;
            std::size_t written_ = 0;
        };

        void save_conversations(
            state_locality::shared& s, store_checkpoints& checkpoints)
        {
            state_locality::in_use const current = present(s);
            if (!current.conversations)
                return;    // lost, the next one isn't there yet

            conversation_store const store(current.conversations);
            conversation_store_stats const now =
                answer(s, current.generation, store.stats());
            bool const saved = checkpoints.save(s, current.generation,
                now.written, now.conversations, [&](std::string const& path) {
                    return hpx::util::save_checkpoint_to_file(store, path);
                });
            if (saved)
            {
                std::lock_guard<hpx::mutex> l(s.mtx);
                s.saved_conversations = checkpoints.path();
            }
        }

#if defined(ACCRETIX_HAVE_LLAMA)
        // Deletes the files of the parts that no checkpoint from `since` on
        // has listed: each checkpoint sets the time of all it lists
        void remove_unlisted_parts(std::filesystem::path const& directory,
            std::filesystem::file_time_type const since)
        {
            for (auto const& entry :
                std::filesystem::directory_iterator(directory))
            {
                if (entry.last_write_time() < since)
                    std::filesystem::remove(entry.path());
            }
        }

        // unlisted_since: set while there may be files that the checkpoint
        // doesn't list, see remove_unlisted_parts. It stays set if deleting
        // them fails: the next call tries again.
        void save_kv_parts(state_locality::shared& s,
            store_checkpoints& checkpoints, std::string const& parts_directory,
            std::optional<std::filesystem::file_time_type>& unlisted_since)
        {
            // While the state locality is lost, the KV store's id is still
            // that of the lost one
            state_locality::in_use const current = present(s);
            if (!current.conversations || !current.kv_store)
                return;

            // some file systems keep whole seconds only
            auto const begin = std::filesystem::file_time_type::clock::now() -
                std::chrono::seconds(2);
            kv_store_stats const now = answer(
                s, current.generation, get_kv_store_stats(current.kv_store));
            bool const saved = checkpoints.save(s, current.generation,
                now.added, now.sessions, [&](std::string const& path) {
                    return save_kv_store(current.kv_store, path);
                });

            // The present checkpoint doesn't need the files of other parts any
            // more
            if (saved)
            {
                unlisted_since = begin;
                std::lock_guard<hpx::mutex> l(s.mtx);
                s.saved_kv_store = checkpoints.path();
            }
            if (unlisted_since)
            {
                remove_unlisted_parts(parts_directory, *unlisted_since);
                unlisted_since.reset();
            }
        }
#endif

        // Writes the checkpoints until the state locality isn't watched any
        // more, and then the last ones
        void write_checkpoints(
            state_locality::shared& s, checkpoint_options const& options)
        {
            std::filesystem::path const directory = options.directory;
            store_checkpoints conversations(directory / "conversations");
            store_checkpoints kv_store(directory / "kv-store");
#if defined(ACCRETIX_HAVE_LLAMA)
            std::optional<std::filesystem::file_time_type> unlisted_since;
#endif
            bool failed = false;    // the last time
            for (bool last = false; !last;)
            {
                last = s.stopped.wait_for(options.every) ==
                    hpx::future_status::ready;
                try
                {
                    std::filesystem::create_directories(directory);
                    save_conversations(s, conversations);
#if defined(ACCRETIX_HAVE_LLAMA)
                    save_kv_parts(s, kv_store, options.kv_parts_directory(),
                        unlisted_since);
#endif
                    failed = false;
                }
                catch (std::exception const& e)
                {
                    // only the first one of several in a row
                    if (!failed)
                    {
                        std::fprintf(stderr,
                            "state locality: no checkpoint: %s\n", e.what());
                    }
                    failed = true;
                }
            }
            std::printf("state locality: %zu checkpoints of the conversations "
                        "and %zu of the KV store written to %s\n",
                conversations.written(), kv_store.written(), directory.c_str());
        }
    }    // namespace

    state_locality::state_locality(started_localities const& started,
        std::function<hpx::id_type(hpx::id_type const&)> make_kv_store,
        checkpoint_options checkpoints)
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
        watching_ = hpx::async(hpx::annotated_function(
            [s = shared_]() {
                watch_started_locality(s->started, s->where, s->stopped,
                    [&s]() { return replace_stores(*s); });
            },
            "watch state locality"));
        if (!checkpoints.directory.empty())
        {
            saving_ = hpx::async(hpx::annotated_function(
                [s = shared_, options = std::move(checkpoints)]() {
                    write_checkpoints(*s, options);
                },
                "write checkpoints"));
        }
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
        if (saving_.valid())
            saving_.wait();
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
