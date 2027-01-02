//  Copyright (c) 2026-2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The model that all agents share: a component on one locality, which agents
// ask from anywhere. It is either a script (scripts.hpp), which stands in for
// a language model, so that everything else can be tested with the same
// result each time, or a language model in the HPX engine of llama.cpp
// (language_model.hpp), if the program was built with it. Both offer the
// same interface.

#pragma once

#include <hpx/config.hpp>
#include <hpx/modules/actions.hpp>
#include <hpx/modules/actions_base.hpp>
#include <hpx/modules/async_distributed.hpp>
#include <hpx/modules/components.hpp>
#include <hpx/modules/components_base.hpp>
#include <hpx/modules/futures.hpp>
#include <hpx/modules/naming_base.hpp>
#include <hpx/modules/synchronization.hpp>

#include "agents/conversation.hpp"
#include "model/language_model_options.hpp"
#include "model/model_counts.hpp"
#include "model/request_queue.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace agents {

    class language_model;    // see language_model.hpp

    namespace server {

        // The model that all agents share.
        //
        // It supports migration, so that it can be created with
        // hpx::named_target, which keeps its id on locality 0 wherever it
        // lives. A model that is lost with its locality is replaced by a new
        // one with a new id (see kept_model in hub.hpp).
        struct model
          : hpx::components::migration_support<
                hpx::components::component_base<model>>
        {
            model() = default;

            // The script
            //
            // \param places    the number of requests it works on at the same
            //                  time, the others wait
            // \param think_us  how long it thinks about each one, in
            //                  microseconds
            model(std::size_t places, std::int64_t think_us);

            // A language model instead of the script. Throws if the program
            // was built without llama.cpp (ACCRETIX_WITH_LLAMA). Works on
            // options.places requests at the same time.
            explicit model(language_model_options const& options);

            ~model();

            // Chooses the next step for an agent. Waits for a free place first,
            // like a request to a real model. The waiting thread is suspended
            // and uses no core. Throws request_cancelled if the request is
            // cancelled, but not if it was about to end.
            //
            // Returns at least one call. Several only for an agent that asks
            // others (definition::coordinates), see run_tools.
            //
            // \param who  the agent, for look and cancel
            std::vector<tool_call> ask(
                conversation const& c, requester const& who);

            // What it does with the request of an agent: it may only wait for a
            // place, which says nothing about the model.
            request_state look(requester const& who) const;

            // Cancels the request of an agent, as nobody waits for the answer
            // any more. Returns whether there was one. One that waits is never
            // worked on. One that the model works on ends after the model's
            // current step, which can be the one that reads the whole prompt,
            // and has its place until then.
            bool cancel(requester const& who);

            // The conversation has its outcome, the hub won't ask for it
            // again: the language model forgets it (language_model::end).
            // Nothing for the script.
            void end(conversation const& c);

            // how many requests it has answered so far
            std::size_t get_requests() const;

            // What it has done so far, for model_counters.hpp, without the
            // times of the first known requests
            model_report get_counts(std::int64_t known) const;

            // The next KV store, once the state locality is lost, with its
            // generation, see language_model::use_store and state_locality
            void use_kv_store(
                hpx::id_type const& kv_store, std::uint64_t generation);

            // Ends the engine of a language model (language_model::stop), at
            // the end of the program. Nothing for the script. It can't wait
            // until nobody refers to the model any more: a locality that was
            // killed never returns its references, and HPX doesn't end while
            // the engine's task runs.
            void stop();

            HPX_DEFINE_COMPONENT_ACTION(model, ask)
            HPX_DEFINE_COMPONENT_ACTION(model, look)
            HPX_DEFINE_COMPONENT_ACTION(model, cancel)
            HPX_DEFINE_COMPONENT_ACTION(model, end)
            HPX_DEFINE_COMPONENT_ACTION(model, get_requests)
            HPX_DEFINE_COMPONENT_ACTION(model, get_counts)
            HPX_DEFINE_COMPONENT_ACTION(model, use_kv_store)
            HPX_DEFINE_COMPONENT_ACTION(model, stop)

        private:
            // Thinks about a request, for the script. Throws request_cancelled
            // if it is cancelled.
            void think(hpx::stop_token const& cancelled) const;

            request_queue queue_{1};
            std::shared_ptr<language_model> language_model_;
            std::chrono::microseconds think_time_{0};
            std::atomic<std::size_t> requests_{0};
        };
    }    // namespace server

    // The client: refers to a model on any locality, and can be copied freely
    class model : public hpx::components::client_base<model, server::model>
    {
        using base_type = hpx::components::client_base<model, server::model>;

    public:
        model() = default;
        model(hpx::future<hpx::id_type>&& id)
          : base_type(std::move(id))
        {
        }
        explicit model(hpx::id_type const& id)
          : base_type(id)
        {
        }

        hpx::future<std::vector<tool_call>> ask(
            conversation const& c, requester const& who = {}) const
        {
            return hpx::async<server::model::ask_action>(
                this->get_id(), c, who);
        }
        hpx::future<request_state> look(requester const& who) const
        {
            return hpx::async<server::model::look_action>(this->get_id(), who);
        }
        hpx::future<bool> cancel(requester const& who) const
        {
            return hpx::async<server::model::cancel_action>(
                this->get_id(), who);
        }
        hpx::future<void> end(conversation const& c) const
        {
            return hpx::async<server::model::end_action>(this->get_id(), c);
        }

        // waits for the answer
        std::size_t get_requests() const
        {
            return hpx::async<server::model::get_requests_action>(
                this->get_id())
                .get();
        }
        hpx::future<model_report> get_counts(std::int64_t const known) const
        {
            return hpx::async<server::model::get_counts_action>(
                this->get_id(), known);
        }
        hpx::future<void> use_kv_store(
            hpx::id_type const& kv_store, std::uint64_t generation) const
        {
            return hpx::async<server::model::use_kv_store_action>(
                this->get_id(), kv_store, generation);
        }
        hpx::future<void> stop() const
        {
            return hpx::async<server::model::stop_action>(this->get_id());
        }
    };

    // Loading a language model takes long, and nobody wants it in a recording
    // of the questions. With --hpx:ini=hpx.tracing.enabled=0, HPX doesn't record
    // when the program starts. A model turns that on where it lives once it is
    // created, and this does so here, without waiting for it. If it can't be
    // created, nothing changes. Without the setting everything is recorded from
    // the start, and this has no effect.
    void trace_from_creation(model const& m);
}    // namespace agents

HPX_REGISTER_ACTION_DECLARATION(
    agents::server::model::ask_action, agents_model_ask_action)
HPX_REGISTER_ACTION_DECLARATION(
    agents::server::model::look_action, agents_model_look_action)
HPX_REGISTER_ACTION_DECLARATION(
    agents::server::model::cancel_action, agents_model_cancel_action)
HPX_REGISTER_ACTION_DECLARATION(
    agents::server::model::end_action, agents_model_end_action)
HPX_REGISTER_ACTION_DECLARATION(agents::server::model::get_requests_action,
    agents_model_get_requests_action)
HPX_REGISTER_ACTION_DECLARATION(
    agents::server::model::get_counts_action, agents_model_get_counts_action)
HPX_REGISTER_ACTION_DECLARATION(agents::server::model::use_kv_store_action,
    agents_model_use_kv_store_action)
HPX_REGISTER_ACTION_DECLARATION(
    agents::server::model::stop_action, agents_model_stop_action)
