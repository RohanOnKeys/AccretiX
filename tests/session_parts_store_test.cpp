//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The KV store's parts of a session: appending, cutting back for a part that
// starts inside the session, starting over, and what it refuses. With
// synthetic parts in llama.cpp's part format, whose KV bytes depend on the
// position and the token, so a part of another history differs.

#include "model/session_parts_store.hpp"

#include "session_parts.h"
#include "synthetic_parts.hpp"

#include <hpx/modules/testing.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

using agents::session_parts_store;
using synthetic::continue_tokens;
using synthetic::hold;
using synthetic::make_part;
using synthetic::make_tokens;
using synthetic::same_parts;

namespace {

    std::size_t bytes_of(
        session_parts_store const& store, std::vector<std::string> const& ids)
    {
        std::size_t n = 0;
        for (auto const& id : ids)
            for (auto const& p : store.parts(id))
                n += p->payload.size();
        return n;
    }

    std::vector<session_part> copies(session_parts_store::session const& s)
    {
        std::vector<session_part> parts;
        std::ranges::transform(s, std::back_inserter(parts),
            [](session_parts_store::stored_part const& p) { return *p; });
        return parts;
    }

    // Parts with tiles: neighbours can share a row of tiles, also after the
    // session was cut back inside one
    void test_tiles()
    {
        using added = session_parts_store::added;
        using synthetic::make_tiles_part;
        session_parts_store store;
        auto const holds = [&](std::vector<llama_token> const& t) {
            session_part const whole =
                make_tiles_part(t, 0, static_cast<std::uint32_t>(t.size()));
            return same_parts(
                {session_parts_merge(copies(store.parts("s")))}, {whole});
        };

        std::vector<llama_token> const t = make_tokens(100, 100);
        HPX_TEST(store.add(make_tiles_part(t, 0, 40)) == added::appended);
        HPX_TEST(store.add(make_tiles_part(t, 40, 45)) == added::appended);
        HPX_TEST(store.add(make_tiles_part(t, 45, 100)) == added::appended);
        HPX_TEST(holds(t));

        // inside a part, and at the end of one inside a row of tiles
        std::vector<llama_token> const t2 = continue_tokens(t, 70, 20, 500);
        HPX_TEST(store.add(make_tiles_part(t2, 70, 90)) == added::truncated);
        HPX_TEST(holds(t2));
        std::vector<llama_token> const t3 = continue_tokens(t2, 45, 3, 900);
        HPX_TEST(store.add(make_tiles_part(t3, 45, 48)) == added::truncated);
        HPX_TEST_EQ(store.parts("s").size(), std::size_t(3));
        HPX_TEST(holds(t3));
        HPX_TEST_EQ(store.payload_bytes(), bytes_of(store, {"s"}));

        // The model goes on with rows, for instance on a CPU: the store
        // refuses the next part, and takes the session from its beginning
        std::vector<llama_token> const t4 = continue_tokens(t3, 48, 4, 1300);
        HPX_TEST_THROW(
            store.add(make_part(t4, 48, 52, "s", 7, synthetic::wide_layout())),
            std::runtime_error);
        HPX_TEST(holds(t3));
        HPX_TEST(store.add(make_part(t4, 0, 52, "s", 7,
                     synthetic::wide_layout())) == added::started_over);
    }
}    // namespace

int main()
{
    using added = session_parts_store::added;
    session_parts_store store;

    // the first turns of a conversation
    std::vector<llama_token> const t = make_tokens(15, 100);
    HPX_TEST(store.add(make_part(t, 0, 10)) == added::appended);
    HPX_TEST(store.add(make_part(t, 10, 15)) == added::appended);
    HPX_TEST_EQ(store.parts("s").size(), std::size_t(2));
    HPX_TEST(hold(copies(store.parts("s")), t));

    // a trimmed history: the next turn keeps 12 tokens, inside the last part
    std::vector<llama_token> const t2 = continue_tokens(t, 12, 8, 500);
    HPX_TEST(store.add(make_part(t2, 12, 20)) == added::truncated);
    HPX_TEST_EQ(store.parts("s").size(), std::size_t(3));
    HPX_TEST(hold(copies(store.parts("s")), t2));

    // cut back exactly at the end of a part: that part stays whole
    std::vector<llama_token> const t3 = continue_tokens(t2, 10, 15, 900);
    HPX_TEST(store.add(make_part(t3, 10, 25)) == added::truncated);
    HPX_TEST_EQ(store.parts("s").size(), std::size_t(2));
    HPX_TEST(hold(copies(store.parts("s")), t3));

    // cut back inside the first part
    std::vector<llama_token> const t4 = continue_tokens(t3, 4, 6, 1300);
    HPX_TEST(store.add(make_part(t4, 4, 10)) == added::truncated);
    HPX_TEST_EQ(store.parts("s").size(), std::size_t(2));
    HPX_TEST(hold(copies(store.parts("s")), t4));
    HPX_TEST_EQ(store.payload_bytes(), bytes_of(store, {"s"}));

    // what the store refuses leaves the session as it was
    std::vector<session_part> const before = copies(store.parts("s"));
    std::vector<llama_token> const t5 = continue_tokens(t4, 10, 30, 2000);

    // A gap: the session ends at 10. The hash of the tokens before the part
    // doesn't match either, so the text tells which check refused it.
    try
    {
        store.add(make_part(t5, 12, 20));
        HPX_TEST(false);
    }
    catch (std::runtime_error const& e)
    {
        HPX_TEST(std::string(e.what()).find("a part is missing") !=
            std::string::npos);
    }

    // another history
    std::vector<llama_token> const other = make_tokens(20, 3000);
    HPX_TEST_THROW(store.add(make_part(other, 8, 12)), std::runtime_error);

    // another model, and another layout
    HPX_TEST_THROW(
        store.add(make_part(t5, 10, 14, "s", 8)), std::runtime_error);
    session_kv_layout wide = synthetic::layout();
    wide.head_dim_k = 8;
    HPX_TEST_THROW(
        store.add(make_part(t5, 10, 14, "s", 7, wide)), std::runtime_error);

    // a wrong checksum
    session_part corrupt = make_part(t5, 10, 14);
    corrupt.payload.back() ^= 1;
    HPX_TEST_THROW(store.add(corrupt), std::runtime_error);

    // a hash of tokens before position 0
    session_part bad_start = make_part(t5, 0, 4);
    bad_start.header.prefix_hash ^= 1;
    session_part_seal(bad_start);
    HPX_TEST_THROW(store.add(bad_start), std::runtime_error);

    HPX_TEST(same_parts(copies(store.parts("s")), before));

    // a session the store doesn't have
    HPX_TEST_THROW(
        store.add(make_part(t5, 4, 8, "unknown")), std::runtime_error);
    HPX_TEST_EQ(store.sessions(), std::size_t(1));

    // a second session beside the first, then the first starts over
    std::vector<llama_token> const u = make_tokens(9, 4000);
    HPX_TEST(store.add(make_part(u, 0, 9, "u")) == added::appended);
    HPX_TEST_EQ(store.sessions(), std::size_t(2));
    HPX_TEST(store.add(make_part(other, 0, 6)) == added::started_over);
    HPX_TEST_EQ(store.parts("s").size(), std::size_t(1));
    HPX_TEST(hold(copies(store.parts("s")),
        std::vector<llama_token>(other.begin(), other.begin() + 6)));
    HPX_TEST_EQ(store.payload_bytes(), bytes_of(store, {"s", "u"}));

    store.erase("s");
    HPX_TEST(store.parts("s").empty());
    HPX_TEST_EQ(store.sessions(), std::size_t(1));
    HPX_TEST_EQ(store.payload_bytes(), bytes_of(store, {"u"}));

    test_tiles();

    return hpx::util::report_errors();
}
