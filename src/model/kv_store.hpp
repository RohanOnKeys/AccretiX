//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include <hpx/config.hpp>
#include <hpx/modules/actions.hpp>
#include <hpx/modules/actions_base.hpp>
#include <hpx/modules/async_distributed.hpp>
#include <hpx/modules/checkpoint.hpp>
#include <hpx/modules/checkpoint_base.hpp>
#include <hpx/modules/components.hpp>
#include <hpx/modules/components_base.hpp>
#include <hpx/modules/datastructures.hpp>
#include <hpx/modules/distribution_policies.hpp>
#include <hpx/modules/futures.hpp>
#include <hpx/modules/naming_base.hpp>
#include <hpx/modules/runtime_components.hpp>
#include <hpx/modules/runtime_distributed.hpp>
#include <hpx/modules/serialization.hpp>
#include <hpx/modules/synchronization.hpp>

#include "model/kv_costs.hpp"
#include "model/kv_store_stats.hpp"
#include "model/session_parts_store.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace agents {

    // What a model gets when it claims the KV store. An aggregate, so that HPX
    // can serialize it without further code.
    struct kv_claim
    {
        std::uint64_t owner = 0;    // the new owner epoch
        kv_costs costs;             // what the model before this one measured
    };

    namespace server {

        // The KV store (docs/kv-store.md): the parts of the model's KV
        // cache for every conversation, from its first turn, on the host.
        // The model's locality sends it a part after every step of a
        // session; when a session's cache is lost (evicted, or with the
        // model's locality), the model imports the session's parts again.
        //
        // Only the current owner writes: a model claims the store when it
        // is created and gets a new owner epoch, and parts and erasures
        // carry it. Those of an earlier owner are refused, so a model taken
        // for lost, or a stale retry of one, can't change a session after
        // its replacement started. An erased session takes no more parts
        // until the next claim, so a part still on its way when the
        // conversation ends can't bring the session back.
        //
        // The store keeps the parts as they come: with the rows of
        // llama.cpp's cache, or with the tiles of a device that keeps its
        // cache so (the Tensix cores; session_parts.h has the formats). It
        // converts them when a model asks for the other layout, here, as the
        // host is faster at it than the cores of the card's nodes.
        //
        // A checkpoint (hpx::util::save_checkpoint_to_file with the client)
        // of a store with a directory for its parts holds only which parts
        // there are. Each part is a file of its own there, written with the
        // first checkpoint that needs it: parts don't change, and those of a
        // conversation are some 100 MB. A store without a directory saves
        // the parts with the rest.
        //
        // A component around session_parts_store, so that every locality
        // can reach it. It supports migration, so that it can be created
        // with hpx::named_target (its id is managed on locality 0) and can
        // move with its parts to another locality.
        struct kv_store
          : hpx::components::migration_support<
                hpx::components::component_base<kv_store>>
        {
            kv_store() = default;

            // \param parts_directory  where checkpoints keep the parts, an
            //                         absolute path; empty: in themselves
            explicit kv_store(std::string parts_directory)
              : parts_directory_(std::move(parts_directory))
            {
            }

            // see the client below
            kv_claim claim();
            session_parts_store::added add_part(
                session_part part, std::uint64_t owner, kv_costs costs);
            std::vector<session_part> parts(std::string session_id,
                std::optional<session_kv_layout> layout) const;
            void erase(std::string session_id, std::uint64_t owner);
            kv_store_stats stats() const;

            HPX_DEFINE_COMPONENT_ACTION(kv_store, claim)
            HPX_DEFINE_COMPONENT_ACTION(kv_store, add_part)
            HPX_DEFINE_COMPONENT_ACTION(kv_store, parts)
            HPX_DEFINE_COMPONENT_ACTION(kv_store, erase)
            HPX_DEFINE_COMPONENT_ACTION(kv_store, stats)

            // HPX needs the rest for the migration: it serializes the store
            // and moves it into a new one on the other locality. The lock
            // doesn't go along.
            kv_store(kv_store&& rhs)
              : store_(std::move(rhs.store_))
              , added_(rhs.added_)
              , refused_(rhs.refused_)
              , owner_(rhs.owner_)
              , ended_(std::move(rhs.ended_))
              , parts_directory_(std::move(rhs.parts_directory_))
              , costs_(rhs.costs_)
            {
            }
            kv_store& operator=(kv_store&&) = delete;

            // For a migration, and for a checkpoint, which HPX takes while
            // the model goes on sending parts
            template <typename Archive>
            void serialize(Archive& ar, unsigned)
            {
                bool const checkpoint =
                    ar.template try_get_extra_data<
                        hpx::util::checkpointing_tag>() != nullptr;
                ar & parts_directory_;
                if (checkpoint && !parts_directory_.empty())
                {
                    serialize_listed(ar);
                    return;
                }
                std::unique_lock<hpx::mutex> l(mtx_, std::defer_lock);
                if (checkpoint)
                    l.lock();
                ar & store_ & added_ & refused_ & owner_ & ended_ & costs_;
            }

        private:
            // the state, with the names of the parts' files instead of the
            // parts
            void serialize_listed(hpx::serialization::output_archive& ar);
            void serialize_listed(hpx::serialization::input_archive& ar);

            mutable hpx::mutex mtx_;
            session_parts_store store_;
            std::size_t added_ = 0;
            std::size_t refused_ = 0;
            std::uint64_t owner_ = 0;
            // the sessions erased since the last claim
            std::set<std::string> ended_;
            std::string parts_directory_;    // see the constructor
            kv_costs costs_;                 // from the last part

            // throws if `owner` isn't the current owner epoch
            void check_owner(std::uint64_t owner, char const* what) const;
        };
    }    // namespace server

    // The client: refers to the KV store on any locality, and can be copied
    // freely
    class kv_store
      : public hpx::components::client_base<kv_store, server::kv_store>
    {
        using base_type =
            hpx::components::client_base<kv_store, server::kv_store>;

    public:
        kv_store() = default;
        kv_store(hpx::future<hpx::id_type>&& id)
          : base_type(std::move(id))
        {
        }
        explicit kv_store(hpx::id_type const& id)
          : base_type(id)
        {
        }

        // Makes the caller the store's owner: returns a new owner epoch,
        // for add_part and erase. Writes with an earlier one are refused
        // from now on, and erased sessions take parts again.
        hpx::future<kv_claim> claim() const
        {
            return hpx::async<server::kv_store::claim_action>(this->get_id());
        }

        // Adds a part of a session, see session_parts_store::add. The
        // future holds an error if the store refused the part (also for an
        // earlier owner epoch, or a session erased since the last claim);
        // the session in the store is then as it was. The costs are for the
        // model that claims the store next.
        hpx::future<session_parts_store::added> add_part(session_part part,
            std::uint64_t owner, kv_costs const& costs = {}) const
        {
            return hpx::async<server::kv_store::add_part_action>(
                this->get_id(), std::move(part), owner, costs);
        }

        // The session's parts, see session_parts_store::parts. With a layout
        // that differs from theirs, the store converts them, see
        // session_parts_with_layout; the future holds an error if it can't.
        hpx::future<std::vector<session_part>> parts(std::string session_id,
            std::optional<session_kv_layout> layout = {}) const
        {
            return hpx::async<server::kv_store::parts_action>(
                this->get_id(), std::move(session_id), layout);
        }

        // Forgets a session, when its conversation has ended. It takes no
        // more parts until the next claim. The future holds an error for an
        // earlier owner epoch, and the session stays.
        hpx::future<void> erase(
            std::string session_id, std::uint64_t owner) const
        {
            return hpx::async<server::kv_store::erase_action>(
                this->get_id(), std::move(session_id), owner);
        }

        // how much the store holds, see kv_store_stats
        hpx::future<kv_store_stats> stats() const
        {
            return hpx::async<server::kv_store::stats_action>(this->get_id());
        }

    private:
        // How HPX creates the store again from a checkpoint
        // (hpx::util::restore_checkpoint_from_file): with its id managed on
        // locality 0, like that of a new one
        friend kv_store tag_invoke(hpx::util::restore_component_state_t,
            std::type_identity<kv_store>,
            std::shared_ptr<server::kv_store>&& state,
            hpx::id_type const& where)
        {
            return hpx::new_<server::kv_store>(
                hpx::named_target(where, hpx::find_root_locality()),
                std::move(*state));
        }
    };

    // Creates the KV store on the given locality, with its id managed on
    // locality 0. The directory: see server::kv_store
    kv_store create_kv_store(hpx::id_type const& where = hpx::find_here(),
        std::string const& parts_directory = {});
}    // namespace agents

HPX_REGISTER_ACTION_DECLARATION(
    agents::server::kv_store::claim_action, agents_kv_store_claim_action)
HPX_REGISTER_ACTION_DECLARATION(
    agents::server::kv_store::add_part_action, agents_kv_store_add_part_action)
HPX_REGISTER_ACTION_DECLARATION(
    agents::server::kv_store::parts_action, agents_kv_store_parts_action)
HPX_REGISTER_ACTION_DECLARATION(
    agents::server::kv_store::erase_action, agents_kv_store_erase_action)
HPX_REGISTER_ACTION_DECLARATION(
    agents::server::kv_store::stats_action, agents_kv_store_stats_action)
