//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "model/model.hpp"

#include <hpx/modules/actions.hpp>
#include <hpx/modules/functional.hpp>
#include <hpx/modules/runtime_components.hpp>
#include <hpx/modules/threading.hpp>

#include "agents/conversation.hpp"
#include "model/language_model.hpp"
#include "model/language_model_options.hpp"
#include "model/scripts.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

HPX_REGISTER_COMPONENT(
    hpx::components::component<agents::server::model>, agents_model)
HPX_REGISTER_ACTION(agents::server::model::ask_action, agents_model_ask_action)
HPX_REGISTER_ACTION(agents::server::model::end_action, agents_model_end_action)
HPX_REGISTER_ACTION(agents::server::model::get_requests_action,
    agents_model_get_requests_action)
HPX_REGISTER_ACTION(agents::server::model::use_kv_store_action,
    agents_model_use_kv_store_action)

namespace agents::server {

    model::model(std::size_t const places, std::int64_t const think_us)
      : places_(static_cast<std::ptrdiff_t>(places))
      , think_time_(think_us)
    {
    }

    model::model(language_model_options const& options)
      : places_(static_cast<std::ptrdiff_t>(options.places))
      , language_model_(std::make_shared<language_model>(options))
    {
    }

    model::model(std::string const& path, std::size_t const places,
        int const threads, bool const grammar, bool const sessions,
        std::size_t const kept, std::string const& prefix_stats,
        bool const kv_unified, std::size_t const kv_cells,
        hpx::id_type const& kv_store)
      : model(language_model_options{.path = path,
            .prefix_stats = prefix_stats,
            .kv_store = kv_store,
            .places = places,
            .kept = kept,
            .kv_cells = kv_cells,
            .threads = threads,
            .grammar = grammar,
            .sessions = sessions,
            .kv_unified = kv_unified})
    {
    }

    model::~model() = default;

    tool_call model::ask(conversation const& c)
    {
        // the place is free again when this function ends, in any way
        places_.acquire();
        auto const release =
            hpx::experimental::scope_exit([this]() { places_.release(); });

        ++requests_;
        if (language_model_)
            return language_model_->next_call(c);
        if (think_time_.count() != 0)
            hpx::this_thread::sleep_for(think_time_);
        return choose_next_call(c);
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
}    // namespace agents::server
