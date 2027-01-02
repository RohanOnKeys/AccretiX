//  Copyright (c) 2026-2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "model/model.hpp"

#include <hpx/modules/actions.hpp>
#include <hpx/modules/runtime_components.hpp>
#include <hpx/modules/synchronization.hpp>
#include <hpx/modules/threading.hpp>
#include <hpx/modules/tracing.hpp>

#include "agents/conversation.hpp"
#include "model/language_model.hpp"
#include "model/language_model_options.hpp"
#include "model/model_counts.hpp"
#include "model/request_queue.hpp"
#include "model/scripts.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>

HPX_REGISTER_COMPONENT(
    hpx::components::component<agents::server::model>, agents_model)
HPX_REGISTER_ACTION(agents::server::model::ask_action, agents_model_ask_action)
HPX_REGISTER_ACTION(
    agents::server::model::look_action, agents_model_look_action)
HPX_REGISTER_ACTION(
    agents::server::model::cancel_action, agents_model_cancel_action)
HPX_REGISTER_ACTION(agents::server::model::end_action, agents_model_end_action)
HPX_REGISTER_ACTION(agents::server::model::get_requests_action,
    agents_model_get_requests_action)
HPX_REGISTER_ACTION(
    agents::server::model::get_counts_action, agents_model_get_counts_action)
HPX_REGISTER_ACTION(agents::server::model::use_kv_store_action,
    agents_model_use_kv_store_action)
HPX_REGISTER_ACTION(
    agents::server::model::stop_action, agents_model_stop_action)

namespace agents::server {

    model::model(std::size_t const places, std::int64_t const think_us)
      : queue_(places)
      , think_time_(think_us)
    {
        // see trace_from_creation
        hpx::tracing::enable_tracing(true);
    }

    model::model(language_model_options const& options)
      : queue_(options.places)
      , language_model_(std::make_shared<language_model>(options))
    {
        hpx::tracing::enable_tracing(true);    // now that it is loaded
    }

    model::~model() = default;

    std::vector<tool_call> model::ask(
        conversation const& c, requester const& who)
    {
        auto const asked = std::chrono::steady_clock::now();

        // free again when this function ends, in any way
        request_queue::place const place = queue_.enter(who);
        hpx::stop_token const cancelled = place.get_stop_token();

        ++requests_;
        if (language_model_)
            return language_model_->next_calls(c, asked, cancelled);
        if (think_time_.count() != 0)
            think(cancelled);
        return choose_next_calls(c);
    }

    void model::think(hpx::stop_token const& cancelled) const
    {
        hpx::mutex mtx;
        hpx::condition_variable_any never;
        std::unique_lock<hpx::mutex> l(mtx);
        never.wait_for(l, cancelled, think_time_, [] { return false; });
        if (cancelled.stop_requested())
            throw request_cancelled();
    }

    request_state model::look(requester const& who) const
    {
        return queue_.look(who);
    }

    bool model::cancel(requester const& who)
    {
        return queue_.cancel(who);
    }

    void model::end(conversation const& c)
    {
        if (language_model_)
            language_model_->end(c);
    }

    std::size_t model::get_requests() const
    {
        return requests_;
    }

    model_report model::get_counts(std::int64_t const known) const
    {
        if (language_model_)
            return language_model_->get_counts(known);
        auto const requests = static_cast<std::int64_t>(get_requests());
        return {.counts = {.revision = requests, .requests = requests}};
    }

    void model::use_kv_store(
        hpx::id_type const& kv_store, std::uint64_t const generation)
    {
        if (!language_model_)
        {
            throw std::runtime_error(
                "this model has no KV store: it is the scripted one");
        }
        language_model_->use_store(kv_store, generation);
    }

    void model::stop()
    {
        if (language_model_)
            language_model_->stop();
    }
}    // namespace agents::server

namespace agents {

    void trace_from_creation(model const& m)
    {
        m.share().then(hpx::launch::sync,
            [](hpx::shared_future<hpx::id_type> const& created) {
                if (!created.has_exception())
                    hpx::tracing::enable_tracing(true);
            });
    }
}    // namespace agents
