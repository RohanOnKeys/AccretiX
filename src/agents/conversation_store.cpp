//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/hpx.hpp>

#include "agents/conversation_store.hpp"

#include "agents/conversation.hpp"

#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <utility>

HPX_REGISTER_COMPONENT(
    hpx::components::component<agents::server::conversation_store>,
    agents_conversation_store)
HPX_REGISTER_ACTION(agents::server::conversation_store::claim_action,
    agents_conversation_store_claim_action)
HPX_REGISTER_ACTION(agents::server::conversation_store::write_action,
    agents_conversation_store_write_action)
HPX_REGISTER_ACTION(agents::server::conversation_store::read_action,
    agents_conversation_store_read_action)
HPX_REGISTER_ACTION(agents::server::conversation_store::erase_action,
    agents_conversation_store_erase_action)
HPX_REGISTER_ACTION(agents::server::conversation_store::stats_action,
    agents_conversation_store_stats_action)

namespace agents {

    namespace server {

        void conversation_store::check_owner(
            std::uint64_t const owner, char const* const what)
        {
            if (owner == 0 || owner != owner_)
            {
                ++refused_;
                throw std::runtime_error(hpx::util::format(
                    "the conversation store refuses {} of owner epoch {}: "
                    "its owner epoch is {}",
                    what, owner, owner_));
            }
        }

        std::uint64_t conversation_store::claim()
        {
            std::lock_guard<hpx::spinlock> l(mtx_);
            return ++owner_;
        }

        void conversation_store::write(
            conversation c, std::uint64_t const owner)
        {
            if (c.number == 0)
            {
                throw std::invalid_argument(
                    "the conversation store keeps numbered questions only");
            }
            std::lock_guard<hpx::spinlock> l(mtx_);
            check_owner(owner, "a write");
            std::uint64_t const number = c.number;
            conversations_.insert_or_assign(number, std::move(c));
            ++written_;
        }

        conversation conversation_store::read(std::uint64_t const number) const
        {
            std::lock_guard<hpx::spinlock> l(mtx_);
            auto const it = conversations_.find(number);
            return it != conversations_.end() ? it->second : conversation{};
        }

        void conversation_store::erase(
            std::uint64_t const number, std::uint64_t const owner)
        {
            std::lock_guard<hpx::spinlock> l(mtx_);
            check_owner(owner, "an erasure");
            conversations_.erase(number);
        }

        conversation_store_stats conversation_store::stats() const
        {
            std::lock_guard<hpx::spinlock> l(mtx_);
            return {conversations_.size(), written_, refused_, owner_};
        }
    }    // namespace server

    hpx::id_type create_conversation_store(hpx::id_type const& where)
    {
        return hpx::new_<server::conversation_store>(
            hpx::named_target(where, hpx::find_root_locality()))
            .get();
    }
}    // namespace agents
