//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The requests to a model: it works on a limited number of them at the same
// time, the others wait in the order in which they came. Unlike a semaphore,
// it knows each request by its conversation, so that it can say whether one
// waits, and one that nobody needs any more can be cancelled.

#pragma once

#include <hpx/config.hpp>
#include <hpx/modules/futures.hpp>
#include <hpx/modules/synchronization.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace agents {

    // What a model does with the request of a conversation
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
            std::string conversation;

            // The end of the wait: whether it has a place, or was cancelled
            hpx::promise<bool> admitted;
            hpx::stop_source cancelled;
            std::chrono::steady_clock::time_point since;
        };
        using request_ptr = std::shared_ptr<request>;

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
        place enter(std::string conversation)
        {
            auto const r = std::make_shared<request>();
            r->conversation = std::move(conversation);
            hpx::future<bool> admitted;
            {
                std::lock_guard<hpx::spinlock> lock(mutex_);
                if (free_ != 0)
                {
                    r->since = std::chrono::steady_clock::now();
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

        // Of the last request of this conversation, if there are several: an
        // agent that was given up may have left one.
        request_state look(std::string const& conversation) const
        {
            auto const same = [&](request_ptr const& r) {
                return r->conversation == conversation &&
                    !r->cancelled.stop_requested();
            };
            std::lock_guard<hpx::spinlock> lock(mutex_);
            if (std::ranges::any_of(waiting_, same))
                return {.now = request_state::phase::waiting};

            auto const r =
                std::find_if(working_.rbegin(), working_.rend(), same);
            if (r == working_.rend())
                return {};
            return {.now = request_state::phase::working,
                .working_us =
                    std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - (*r)->since)
                        .count()};
        }

        // Cancels all requests that this conversation has now. One that waits
        // leaves the queue at once. One that the model works on keeps its
        // place until the model has stopped with it (see get_stop_token), and
        // may still be answered if it was about to end. Returns how many there
        // were.
        std::size_t cancel(std::string const& conversation)
        {
            std::vector<request_ptr> waited, worked;
            {
                std::lock_guard<hpx::spinlock> lock(mutex_);
                for (request_ptr const& r : waiting_)
                {
                    if (r->conversation == conversation)
                        waited.push_back(r);
                }
                std::erase_if(waiting_, [&](request_ptr const& r) {
                    return r->conversation == conversation;
                });
                for (request_ptr const& r : working_)
                {
                    if (r->conversation == conversation &&
                        !r->cancelled.stop_requested())
                    {
                        worked.push_back(r);
                    }
                }
            }

            // Without the lock: both run code of others
            for (request_ptr const& r : waited)
                r->admitted.set_value(false);
            for (request_ptr const& r : worked)
                r->cancelled.request_stop();
            return waited.size() + worked.size();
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
                if (waiting_.empty())
                {
                    ++free_;
                }
                else
                {
                    next = waiting_.front();
                    next->since = std::chrono::steady_clock::now();
                    working_.splice(working_.end(), waiting_, waiting_.begin());
                }
            }
            if (next)
                next->admitted.set_value(true);
        }

        mutable hpx::spinlock mutex_;
        std::size_t free_;
        std::list<request_ptr> waiting_;
        std::list<request_ptr> working_;
    };
}    // namespace agents
