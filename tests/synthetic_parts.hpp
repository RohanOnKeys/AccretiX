//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Synthetic parts of the model's KV cache in llama.cpp's part format, for the
// tests of the KV store. Their KV bytes depend on the position and the token,
// so a part of another history differs.

#pragma once

#include "session_parts.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

namespace synthetic {

    inline session_kv_layout layout()
    {
        session_kv_layout l;
        l.n_layer = 2;
        l.n_head_kv = 1;
        l.head_dim_k = 4;
        l.head_dim_v = 4;
        l.k_type = 1;    // GGML_TYPE_F16
        l.v_type = 1;
        return l;
    }

    // The part [from, to) of a session whose tokens are `tokens`, as the
    // engine would send it
    inline session_part make_part(std::vector<llama_token> const& tokens,
        std::uint32_t from, std::uint32_t to, std::string const& id = "s",
        std::uint64_t model = 7, session_kv_layout l = layout())
    {
        session_part p;
        p.header.session_id = id;
        p.header.from = from;
        p.header.to = to;
        p.header.model_id = model;
        p.header.layout = l;
        p.header.prefix_hash = session_tokens_hash(tokens.data(), from);
        auto const put = [&](void const* data, std::size_t n) {
            auto const* b = static_cast<std::uint8_t const*>(data);
            p.payload.insert(p.payload.end(), b, b + n);
        };
        put(tokens.data() + from, 4 * std::size_t(to - from));
        std::size_t const row = l.k_row_bytes();
        std::size_t const v_pos = l.v_pos_bytes();
        for (std::uint32_t layer = 0; layer != l.n_layer; ++layer)
        {
            for (std::size_t n : {row, v_pos})
            {
                for (std::uint32_t pos = from; pos != to; ++pos)
                {
                    for (std::size_t b = 0; b != n; ++b)
                    {
                        auto const v = static_cast<std::uint8_t>(layer * 31 +
                            pos * 7 + b * 3 + n * 101 +
                            static_cast<std::uint32_t>(tokens[pos]));
                        p.payload.push_back(v);
                    }
                }
            }
        }
        session_part_seal(p);
        return p;
    }

    inline std::vector<llama_token> make_tokens(
        std::size_t n, llama_token first)
    {
        std::vector<llama_token> t(n);
        std::iota(t.begin(), t.end(), first);
        return t;
    }

    // The first `keep` of the tokens, then n new ones from `first` on: the
    // history of a conversation that goes on after position `keep`
    inline std::vector<llama_token> continue_tokens(
        std::vector<llama_token> tokens, std::size_t keep, std::size_t n,
        llama_token first)
    {
        std::vector<llama_token> const more = make_tokens(n, first);
        tokens.resize(keep);
        tokens.insert(tokens.end(), more.begin(), more.end());
        return tokens;
    }

    // Whether the parts of the session `id`, merged, equal the part made for
    // all of the tokens
    inline bool hold(std::vector<session_part> const& parts,
        std::vector<llama_token> const& tokens, std::string const& id = "s")
    {
        if (parts.empty())
            return tokens.empty();
        session_part const merged = session_parts_merge(parts);
        session_part const whole =
            make_part(tokens, 0, static_cast<std::uint32_t>(tokens.size()), id);
        return merged.header.to == whole.header.to &&
            merged.payload == whole.payload;
    }

    inline bool same_parts(
        std::vector<session_part> const& a, std::vector<session_part> const& b)
    {
        return std::equal(a.begin(), a.end(), b.begin(), b.end(),
            [](session_part const& x, session_part const& y) {
                return x.header.session_id == y.header.session_id &&
                    x.header.from == y.header.from &&
                    x.header.to == y.header.to &&
                    x.header.prefix_hash == y.header.prefix_hash &&
                    x.payload == y.payload;
            });
    }
}    // namespace synthetic
