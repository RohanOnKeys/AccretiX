//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/hpx.hpp>

#include "model/coordinator_script.hpp"
#include "model/model.hpp"
#include "model/plate_script.hpp"
#include "model/rod_script.hpp"
#if defined(ACCRETIX_HAVE_LLAMA)
#include "model/language_model.hpp"
#endif

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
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

namespace agents {

    tool_call choose_next_call(conversation const& c)
    {
        // which kind of agent a question is for
        if (c.kind.name == "router")
        {
            auto const is_about = [&c](char const* what) {
                return c.question.find(what) != std::string::npos;
            };
            if (is_about("rod") && is_about("plate"))
                return {"ask_coordinator_agent", {}};
            return {
                is_about("plate") ? "ask_plate_agent" : "ask_rod_agent", {}};
        }

        // each kind of agent has a script of its own, the rod by default
        if (c.kind.name == "coordinator")
            return choose_next_coordinator_call(c);
        if (c.kind.name == "plate")
            return choose_next_plate_call(c);
        return choose_next_rod_call(c);
    }

    namespace server {

        model::model(std::size_t const places, std::int64_t const think_us)
          : places_(static_cast<std::ptrdiff_t>(places))
          , think_time_(think_us)
        {
        }

        model::model([[maybe_unused]] std::string const& path,
            std::size_t const places, [[maybe_unused]] int const threads,
            [[maybe_unused]] bool const grammar,
            [[maybe_unused]] bool const sessions,
            [[maybe_unused]] std::size_t const kept,
            [[maybe_unused]] std::string const& prefix_stats,
            [[maybe_unused]] bool const kv_unified,
            [[maybe_unused]] std::size_t const kv_cells,
            [[maybe_unused]] hpx::id_type const& kv_store)
          : places_(static_cast<std::ptrdiff_t>(places))
        {
#if defined(ACCRETIX_HAVE_LLAMA)
            language_model_ = std::make_shared<language_model>(path, places,
                threads, grammar, sessions, kept, prefix_stats, kv_unified,
                kv_cells, kv_store);
#else
            throw std::runtime_error(
                "this program is built without llama.cpp, see "
                "ACCRETIX_WITH_LLAMA");
#endif
        }

        model::~model() = default;

        tool_call model::ask(conversation const& c)
        {
            // the place is free again when this function ends, in any way
            places_.acquire();
            auto const release =
                hpx::experimental::scope_exit([this]() { places_.release(); });

            ++requests_;
#if defined(ACCRETIX_HAVE_LLAMA)
            if (language_model_)
                return language_model_->next_call(c);
#endif
            if (think_time_.count() != 0)
                hpx::this_thread::sleep_for(think_time_);
            return choose_next_call(c);
        }

        void model::end([[maybe_unused]] conversation const& c)
        {
#if defined(ACCRETIX_HAVE_LLAMA)
            if (language_model_)
                language_model_->end(c);
#endif
        }

        std::size_t model::get_requests() const
        {
            return requests_;
        }

        void model::use_kv_store([[maybe_unused]] hpx::id_type const& kv_store,
            [[maybe_unused]] std::uint64_t const generation)
        {
#if defined(ACCRETIX_HAVE_LLAMA)
            if (language_model_)
            {
                language_model_->use_store(kv_store, generation);
                return;
            }
#endif
            throw std::runtime_error(
                "this model has no KV store: it is the scripted one");
        }
    }    // namespace server
}    // namespace agents
