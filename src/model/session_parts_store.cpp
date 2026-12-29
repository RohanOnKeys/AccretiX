//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "model/session_parts_store.hpp"

#include <hpx/modules/format.hpp>

// llama.cpp: llama_token
#include "llama.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <numeric>
#include <ranges>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace agents {

    namespace {

        [[noreturn]] void refuse(
            session_part_header const& h, std::string const& why)
        {
            throw std::runtime_error(hpx::util::format(
                "the KV store refuses part [{}, {}) of {}: {}", h.from, h.to,
                h.session_id, why));
        }

        // the bytes of the payloads of the parts from `first` on
        std::size_t parts_bytes(
            session_parts_store::session const& parts, std::size_t first = 0)
        {
            return std::transform_reduce(
                parts.begin() + static_cast<std::ptrdiff_t>(first), parts.end(),
                std::size_t(0), std::plus<>(),
                [](session_parts_store::stored_part const& p) {
                    return p->payload.size();
                });
        }
    }    // namespace

    std::uint64_t session_parts_store::tokens_hash_before(
        session const& s, std::uint32_t at)
    {
        // the part that holds position `at`, or the one that ends there:
        // the hash of the tokens before it, continued over its tokens before
        // `at`, which begin its payload
        auto const it = std::find_if(s.begin(), s.end(),
            [&](stored_part const& p) { return at <= p->header.to; });
        session_part const& part = **it;
        return session_fnv1a(part.payload.data(),
            sizeof(llama_token) *
                static_cast<std::size_t>(at - part.header.from),
            part.header.prefix_hash);
    }

    session_parts_store::added session_parts_store::add(session_part part)
    {
        session_part_header const& h = part.header;
        std::string const problem = session_part_check(part);
        if (!problem.empty())
        {
            refuse(h, problem);
        }

        if (h.from == 0)
        {
            // a new session, or the engine sends it again from the start
            if (h.prefix_hash != session_tokens_hash(nullptr, 0))
            {
                refuse(h, "it starts at 0 with tokens before it");
            }
            // everything that can throw happens before the store changes
            std::size_t const bytes = part.payload.size();
            session fresh;
            fresh.push_back(
                std::make_shared<session_part const>(std::move(part)));
            auto const [it, inserted] =
                sessions_.try_emplace(fresh.front()->header.session_id);
            payload_bytes_ = payload_bytes_ - parts_bytes(it->second) + bytes;
            it->second.swap(fresh);
            return inserted ? added::appended : added::started_over;
        }

        auto const found = sessions_.find(h.session_id);
        if (found == sessions_.end())
        {
            refuse(h, "the store has no part of the session before it");
        }
        session& s = found->second;
        session_part_header const& first = s.front()->header;
        std::uint32_t const end = s.back()->header.to;
        if (h.model_id != first.model_id)
        {
            refuse(h, "its model differs from the session's");
        }
        if (h.layout != first.layout)
        {
            refuse(h, "its KV layout differs from the session's");
        }
        if (h.from > end)
        {
            refuse(h,
                hpx::util::format(
                    "the session ends at {}, a part is missing", end));
        }
        if (h.prefix_hash != tokens_hash_before(s, h.from))
        {
            refuse(h, "the tokens before it aren't the session's");
        }

        // Everything that can throw happens before the session changes: the
        // two new parts, and the room for them, so that the push_backs don't
        // allocate. A failed add leaves the session as it was.
        s.reserve(s.size() + 1);
        std::uint32_t const from = h.from;
        stored_part added_part =
            std::make_shared<session_part const>(std::move(part));
        if (from == end)
        {
            payload_bytes_ += added_part->payload.size();
            s.push_back(std::move(added_part));
            return added::appended;
        }

        // Cut the session back to `from`: the parts before the one that holds
        // that position stay, that one is shortened to its tokens before it
        // (or goes, if it starts there), the later ones go. At most
        // the head and the part come after the parts kept, so the session
        // grows by one part at most, which the reserve above made room for.
        auto const holder = std::find_if(s.begin(), s.end(),
            [&](stored_part const& p) { return from < p->header.to; });
        auto const at = static_cast<std::size_t>(holder - s.begin());
        stored_part head;
        if ((*holder)->header.from < from)
        {
            head = std::make_shared<session_part const>(
                session_part_head(**holder, from));
        }

        payload_bytes_ -= parts_bytes(s, at);
        s.erase(holder, s.end());
        if (head)
        {
            payload_bytes_ += head->payload.size();
            s.push_back(std::move(head));
        }
        payload_bytes_ += added_part->payload.size();
        s.push_back(std::move(added_part));
        return added::truncated;
    }

    session_parts_store::session session_parts_store::parts(
        std::string const& session_id) const
    {
        auto const found = sessions_.find(session_id);
        return found == sessions_.end() ? session{} : found->second;
    }

    std::vector<session_parts_store::session> session_parts_store::all_parts()
        const
    {
        std::vector<session> all;
        all.reserve(sessions_.size());
        std::ranges::copy(
            sessions_ | std::views::values, std::back_inserter(all));
        return all;
    }

    std::size_t session_parts_store::part_count() const noexcept
    {
        return std::transform_reduce(sessions_.begin(), sessions_.end(),
            std::size_t(0), std::plus<>(),
            [](auto const& s) { return s.second.size(); });
    }

    void session_parts_store::erase(std::string const& session_id)
    {
        auto const found = sessions_.find(session_id);
        if (found != sessions_.end())
        {
            payload_bytes_ -= parts_bytes(found->second);
            sessions_.erase(found);
        }
    }
}    // namespace agents
