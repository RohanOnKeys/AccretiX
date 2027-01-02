//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The requests to a model: it works on a limited number of them at the same
// time, the others wait in the order in which they came. Unlike a semaphore,
// it knows each request by the agent that asks, so that it can say whether one
// waits, and one that nobody needs any more can be cancelled.

#pragma once

#include <hpx/config.hpp>
#include <hpx/modules/futures.hpp>
#include <hpx/modules/naming_base.hpp>
#include <hpx/modules/synchronization.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace agents {

    // Who asks a model: the id of an agent, which stays the same if the agent
    // moves. A new agent that continues the work of a lost one has another id,
    // so what is meant for the request of the old one never concerns that of
    // the new one, in whatever order the calls arrive. An agent has at most one
    // request at a time. Default: nobody that anyone asks about later.
    using requester = hpx::naming::gid_type;

    // The same for every reference to the agent, without the bits for credits
    // and caching
    inline requester to_requester(hpx::id_type const& agent)
    {
        return hpx::naming::detail::get_stripped_gid(agent.get_gid());
    }

    // What a model does with the request of an agent
    struct request_state
    {
        enum class phase : std::uint8_t
        {
            unknown,    // there is none, or it was cancelled
            waiting,    // for a place
            working
        };

        phase now = phase::unknown;
        std::int64_t working_us = 0;    // since when, if it works on it

        // The time since any request has got or left a place. If requests wait
        // and this is long, the model hangs.
        std::int64_t unchanged_us = 0;
    };

    // Thrown to whoever has asked for a request that was cancelled. Callers on
    // another locality get it as std::runtime_error, as HPX doesn't know this
    // type.
    struct request_cancelled : std::runtime_error
    {
        request_cancelled()
          : std::runtime_error("the request to the model was cancelled")
        {
        }
    };

    class request_queue
    {
        struct request
        {
            requester who;

            // The end of the wait: whether it has a place, or was cancelled
            hpx::promise<bool> admitted;
            hpx::stop_source cancelled;
            std::chrono::steady_clock::time_point since;
        };
        using request_ptr = std::shared_ptr<request>;

        using clock = std::chrono::steady_clock;

        static std::int64_t us(clock::duration const d)
        {
            return std::chrono::duration_cast<std::chrono::microseconds>(d)
                .count();
        }

        // With the lock. Nobody asks about requests of an unknown requester.
        static auto find(auto& requests, requester const& who)
        {
            return who == requester() ?
                requests.end() :
                std::ranges::find(
                    requests, who, [](request_ptr const& r) { return r->who; });
        }

    public:
        explicit request_queue(std::size_t const places)
          : free_(places)
        {
        }

        // A place, which is free again at the end of this object
        class place
        {
        public:
            place(request_queue& queue, request_ptr r)
              : queue_(queue)
              , request_(std::move(r))
            {
            }
            place(place const&) = delete;
            place& operator=(place const&) = delete;
            ~place()
            {
                queue_.leave(request_);
            }

            // Tells whether, and when, the request is cancelled
            hpx::stop_token get_stop_token() const
            {
                return request_->cancelled.get_token();
            }

        private:
            request_queue& queue_;
            request_ptr request_;
        };

        // Waits for a place, without using a core. Throws request_cancelled
        // if the request is cancelled meanwhile.
        place enter(requester const& who)
        {
            auto const r = std::make_shared<request>();
            r->who = who;
            hpx::future<bool> admitted;
            {
                std::lock_guard<hpx::spinlock> lock(mutex_);
                if (free_ != 0)
                {
                    r->since = changed_ = clock::now();
                    working_.push_back(r);
                    --free_;
                }
                else
                {
                    admitted = r->admitted.get_future();
                    waiting_.push_back(r);
                }
            }
            if (admitted.valid() && !admitted.get())
                throw request_cancelled();
            return place(*this, r);
        }

        request_state look(requester const& who) const
        {
            std::lock_guard<hpx::spinlock> lock(mutex_);
            auto const now = clock::now();
            request_state state{.unchanged_us = us(now - changed_)};
            if (find(waiting_, who) != waiting_.end())
            {
                state.now = request_state::phase::waiting;
            }
            else if (auto const r = find(working_, who);
                r != working_.end() && !(*r)->cancelled.stop_requested())
            {
                state.now = request_state::phase::working;
                state.working_us = us(now - (*r)->since);
            }
            return state;
        }

        // Cancels the request of this agent. One that waits leaves the queue at
        // once. One that the model works on keeps its place until the model has
        // stopped with it (see get_stop_token), and may still be answered if it
        // was about to end. Returns whether there was one.
        bool cancel(requester const& who)
        {
            request_ptr waited, worked;
            {
                std::lock_guard<hpx::spinlock> lock(mutex_);
                if (auto const r = find(waiting_, who); r != waiting_.end())
                {
                    waited = *r;
                    waiting_.erase(r);
                }
                else if (auto const w = find(working_, who);
                    w != working_.end())
                {
                    worked = *w;
                }
            }

            // Without the lock: both run code of others
            if (waited)
                waited->admitted.set_value(false);
            return waited || (worked && worked->cancelled.request_stop());
        }

        // how many wait for a place
        std::size_t waiting() const
        {
            std::lock_guard<hpx::spinlock> lock(mutex_);
            return waiting_.size();
        }

    private:
        // The place goes to the one that has waited longest. Allocates
        // nothing, as a destructor calls it.
        void leave(request_ptr const& r)
        {
            request_ptr next;
            {
                std::lock_guard<hpx::spinlock> lock(mutex_);
                working_.remove(r);
                changed_ = clock::now();
                if (waiting_.empty())
                {
                    ++free_;
                }
                else
                {
                    next = waiting_.front();
                    next->since = changed_;
                    working_.splice(working_.end(), waiting_, waiting_.begin());
                }
            }
            if (next)
                next->admitted.set_value(true);
        }

        mutable hpx::spinlock mutex_;
        std::size_t free_;
        clock::time_point changed_ = clock::now();    // see unchanged_us
        std::list<request_ptr> waiting_;
        std::list<request_ptr> working_;
    };
}    // namespace agents
