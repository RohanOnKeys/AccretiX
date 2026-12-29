//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include <hpx/modules/serialization.hpp>

#include "session_parts.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

// A layout is eight 32-bit integers without padding: HPX copies it as it
// is, and calls serialize() only where the two ends differ in endianness.
static_assert(std::has_unique_object_representations_v<session_kv_layout>);
HPX_IS_BITWISE_SERIALIZABLE(session_kv_layout)

template <typename Archive>
void serialize(Archive& ar, session_kv_layout& l, unsigned)
{
    ar & l.n_layer & l.n_head_kv & l.head_dim_k & l.head_dim_v;
    ar & l.k_type & l.v_type & l.v_trans & l.tile;
}

// HPX serializes a part field by field and its payload as it is, not a
// temporary copy in llama.cpp's wire format: HPX doesn't copy an array above
// its zero-copy threshold (8 KB by default) but sends it from where it is,
// after the serialization has returned. The part itself lives as long as
// the parcel that holds it. A part read isn't checked here: with zero-copy
// receive the payload arrives after this has returned. add() checks it.
template <typename Archive>
void serialize(Archive& ar, session_part& part, unsigned)
{
    session_part_header& h = part.header;
    ar & h.format_version & h.session_id & h.from & h.to & h.model_id;
    ar & h.layout & h.prefix_hash & h.payload_bytes & h.payload_checksum;
    ar & h.header_checksum & part.payload;
}

// Saving a part never defers anything to the preprocessing pass of HPX's
// archives: it has integers, a string, a bitwise layout and the payload's
// bytes. So a parcel with parts (the argument of add_part, the result of
// parts) is encoded in one pass.
namespace hpx::traits {
    template <>
    struct needs_preprocessing<session_part> : std::false_type
    {
    };
}    // namespace hpx::traits

namespace agents {

    // The parts of the model's KV cache for each conversation, from its first
    // turn: what the KV store (docs/kv-store.md) keeps on the host.
    //
    // The engine of llama.cpp sends a part after every step of a session
    // (library_options::part_sink): the tokens and the KV cache for positions
    // [from, to). A part continues the session where the previous one ended,
    // or, when the step reused only a prefix of the session's tokens (a
    // trimmed history), it starts inside what the store has. Each part
    // carries the hash of the tokens before it, so the store can tell
    // whether it continues the conversation it has.
    //
    // This class only keeps the parts; the component around it is kv_store
    // (model/kv_store.hpp). Not thread-safe.
    class session_parts_store
    {
    public:
        // What add() did with a part
        enum class added
        {
            appended,       // it continued the session where it ended
            truncated,      // it started inside the session, which was cut
                            // back to its beginning first
            started_over    // it started at 0, the session was replaced
        };

        // A part in the store never changes, so it is handed out without a
        // copy
        using stored_part = std::shared_ptr<session_part const>;

        // the parts of a session, in order, from 0 without a gap
        using session = std::vector<stored_part>;

        // Add a part of a session. Throws std::runtime_error, and keeps the
        // session as it was, if the part fails session_part_check, if it
        // doesn't start at 0 and the store has no part of its session, if
        // it starts past the session's end (a part is missing), if its model
        // or KV layout differ from the session's, or if the tokens before it
        // aren't the session's tokens before that position. The engine then
        // sends the session again from 0 with its next part.
        added add(session_part part);

        // The session's parts, in order. Empty for a session the store
        // doesn't have.
        session parts(std::string const& session_id) const;

        // the parts of all sessions
        std::vector<session> all_parts() const;

        // Forget a session, when its conversation has ended
        void erase(std::string const& session_id);

        std::size_t sessions() const noexcept
        {
            return sessions_.size();
        }

        // the number of parts of all sessions
        std::size_t part_count() const noexcept;

        // the bytes of all parts' payloads
        std::size_t payload_bytes() const noexcept
        {
            return payload_bytes_;
        }

    private:
        // the hash of the session's tokens before position `at`, in
        // (0, end]
        static std::uint64_t tokens_hash_before(
            session const& s, std::uint32_t at);

        friend class hpx::serialization::access;

        // for the component around the store, which moves with its locality
        void serialize(hpx::serialization::output_archive& ar, unsigned)
        {
            ar << payload_bytes_ << sessions_.size();
            for (auto const& [id, parts] : sessions_)
            {
                ar << id << parts.size();
                for (stored_part const& p : parts)
                    ar << *p;
            }
        }

        void serialize(hpx::serialization::input_archive& ar, unsigned)
        {
            std::size_t sessions = 0;
            ar >> payload_bytes_ >> sessions;
            for (; sessions != 0; --sessions)
            {
                std::string id;
                std::size_t parts = 0;
                ar >> id >> parts;
                session& s = sessions_[id];
                s.reserve(parts);
                for (; parts != 0; --parts)
                {
                    // in its place before it is read: the payload may arrive
                    // after this has returned
                    auto const p = std::make_shared<session_part>();
                    s.push_back(p);
                    ar >> *p;
                }
            }
        }

        std::map<std::string, session> sessions_;
        std::size_t payload_bytes_ = 0;
    };
}    // namespace agents
