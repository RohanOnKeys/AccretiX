//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include <hpx/hpx.hpp>
#include <hpx/modules/checkpoint.hpp>
#include <hpx/modules/distribution_policies.hpp>
#include <hpx/modules/runtime_components.hpp>
#include <hpx/modules/runtime_distributed.hpp>
#include <hpx/modules/serialization.hpp>

#include "agents/conversation.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <type_traits>
#include <utility>

namespace agents {

    // How much the conversation store holds. An aggregate, so that HPX can
    // serialize it without further code.
    struct conversation_store_stats
    {
        std::size_t conversations = 0;
        std::size_t written = 0;    // writes accepted so far
        std::size_t refused = 0;    // writes refused so far
        std::uint64_t owner = 0;    // the current owner epoch, 0: none yet
    };

    namespace server {

        // The conversation store (#20): the latest conversation of each open
        // question, by its number, on the state locality. The hub writes a
        // question's conversation after each step of its agent, and erases
        // it once its outcome stands; a hub that replaces a lost one reads
        // it and continues the question from there instead of from the
        // beginning.
        //
        // Only the current owner writes: a hub claims the store when it is
        // created (or gets a new store) and gets a new owner epoch, which
        // its writes and erasures carry. Those of an earlier owner are
        // refused, so a lost hub's late write can't change a question its
        // replacement works on.
        //
        // Migratable, so that it can be created with hpx::named_target (its
        // id is managed on locality 0) and can move with its conversations.
        struct conversation_store
          : hpx::components::migration_support<
                hpx::components::component_base<conversation_store>>
        {
            conversation_store() = default;

            // see the client below
            std::uint64_t claim();
            void write(conversation c, std::uint64_t owner);
            conversation read(std::uint64_t number) const;
            void erase(std::uint64_t number, std::uint64_t owner);
            conversation_store_stats stats() const;

            HPX_DEFINE_COMPONENT_ACTION(conversation_store, claim)
            HPX_DEFINE_COMPONENT_ACTION(conversation_store, write)
            HPX_DEFINE_COMPONENT_ACTION(conversation_store, read)
            HPX_DEFINE_COMPONENT_ACTION(conversation_store, erase)
            HPX_DEFINE_COMPONENT_ACTION(conversation_store, stats)

            // HPX needs the rest for the migration. The lock doesn't go
            // along.
            conversation_store(conversation_store&& rhs)
              : conversations_(std::move(rhs.conversations_))
              , written_(rhs.written_)
              , refused_(rhs.refused_)
              , owner_(rhs.owner_)
            {
            }
            conversation_store& operator=(conversation_store&&) = delete;

            // Also what a checkpoint holds, which HPX takes while the hub goes
            // on writing. A spinlock, as a migration may get here on a thread
            // that isn't HPX's.
            template <typename Archive>
            void serialize(Archive& ar, unsigned)
            {
                std::lock_guard<hpx::spinlock> l(mtx_);
                ar & conversations_ & written_ & refused_ & owner_;
            }

        private:
            mutable hpx::spinlock mtx_;
            std::map<std::uint64_t, conversation> conversations_;
            std::size_t written_ = 0;
            std::size_t refused_ = 0;
            std::uint64_t owner_ = 0;

            // throws if `owner` isn't the current owner epoch
            void check_owner(std::uint64_t owner, char const* what);
        };
    }    // namespace server

    // The client: refers to the conversation store on any locality, and can
    // be copied freely
    class conversation_store
      : public hpx::components::client_base<conversation_store,
            server::conversation_store>
    {
        using base_type = hpx::components::client_base<conversation_store,
            server::conversation_store>;

    public:
        conversation_store() = default;
        conversation_store(hpx::future<hpx::id_type>&& id)
          : base_type(std::move(id))
        {
        }
        explicit conversation_store(hpx::id_type const& id)
          : base_type(id)
        {
        }

        // Makes the caller the store's owner: returns a new owner epoch for
        // write and erase. Writes with an earlier one are refused from now
        // on.
        hpx::future<std::uint64_t> claim() const
        {
            return hpx::async<server::conversation_store::claim_action>(
                this->get_id());
        }

        // Keeps the conversation as the latest of its question (its number,
        // not 0). The future holds an error for an earlier owner epoch.
        hpx::future<void> write(conversation c, std::uint64_t owner) const
        {
            return hpx::async<server::conversation_store::write_action>(
                this->get_id(), std::move(c), owner);
        }

        // The latest conversation of the question; one with number 0 if the
        // store has none
        hpx::future<conversation> read(std::uint64_t number) const
        {
            return hpx::async<server::conversation_store::read_action>(
                this->get_id(), number);
        }

        // Forgets the question, once its outcome stands. The future holds an
        // error for an earlier owner epoch.
        hpx::future<void> erase(std::uint64_t number, std::uint64_t owner) const
        {
            return hpx::async<server::conversation_store::erase_action>(
                this->get_id(), number, owner);
        }

        hpx::future<conversation_store_stats> stats() const
        {
            return hpx::async<server::conversation_store::stats_action>(
                this->get_id());
        }

    private:
        // How HPX creates the store again from a checkpoint
        // (hpx::util::restore_checkpoint_from_file): with its id managed on
        // locality 0, like that of a new one
        friend conversation_store tag_invoke(
            hpx::util::restore_component_state_t,
            std::type_identity<conversation_store>,
            std::shared_ptr<server::conversation_store>&& state,
            hpx::id_type const& where)
        {
            return hpx::new_<server::conversation_store>(
                hpx::named_target(where, hpx::find_root_locality()),
                std::move(*state));
        }
    };

    // Creates the conversation store on the given locality, with its id
    // managed on locality 0, and returns its id
    hpx::id_type create_conversation_store(hpx::id_type const& where);
}    // namespace agents

HPX_REGISTER_ACTION_DECLARATION(
    agents::server::conversation_store::claim_action,
    agents_conversation_store_claim_action)
HPX_REGISTER_ACTION_DECLARATION(
    agents::server::conversation_store::write_action,
    agents_conversation_store_write_action)
HPX_REGISTER_ACTION_DECLARATION(agents::server::conversation_store::read_action,
    agents_conversation_store_read_action)
HPX_REGISTER_ACTION_DECLARATION(
    agents::server::conversation_store::erase_action,
    agents_conversation_store_erase_action)
HPX_REGISTER_ACTION_DECLARATION(
    agents::server::conversation_store::stats_action,
    agents_conversation_store_stats_action)
