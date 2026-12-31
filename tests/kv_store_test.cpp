//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The KV store as a component: parts added and read back through its
// actions, also in the other layout, a refused part as an error at the
// sender, owner epochs and erased sessions, and the store moving to every
// other locality with its sessions and its owner. The moves need more than
// one locality: the test kv_store_moved runs it with hpxrun.py on 2, and it
// prints to how many other localities it moved the store. And the store's
// checkpoints, on each locality.

#include <hpx/hpx.hpp>
#include <hpx/hpx_main.hpp>
#include <hpx/modules/checkpoint.hpp>
#include <hpx/modules/testing.hpp>

#include "model/kv_link.hpp"
#include "model/kv_store.hpp"
#include "model/session_parts_store.hpp"

#include "session_parts.h"
#include "synthetic_parts.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <ios>
#include <iostream>
#include <iterator>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

using added = agents::session_parts_store::added;
using synthetic::continue_tokens;
using synthetic::hold;
using synthetic::make_part;
using synthetic::make_tokens;
using synthetic::same_parts;

namespace {

    // a conversation of two turns, the second one trimmed
    void fill(agents::kv_store const& store, std::string const& id,
        std::vector<llama_token>& tokens, std::uint64_t const owner)
    {
        tokens = make_tokens(15, 100);
        HPX_TEST(store.add_part(make_part(tokens, 0, 10, id), owner).get() ==
            added::appended);
        HPX_TEST(store.add_part(make_part(tokens, 10, 15, id), owner).get() ==
            added::appended);
        tokens = continue_tokens(tokens, 12, 8, 500);
        HPX_TEST(store.add_part(make_part(tokens, 12, 20, id), owner).get() ==
            added::truncated);
    }

    void test_here()
    {
        agents::kv_store const store = agents::create_kv_store();
        std::uint64_t const owner = store.claim().get().owner;
        HPX_TEST_EQ(owner, std::uint64_t(1));
        std::vector<llama_token> t;
        fill(store, "a", t, owner);
        HPX_TEST(hold(store.parts("a").get(), t, "a"));

        // a gap: refused at the sender, the session unchanged
        std::vector<session_part> const before = store.parts("a").get();
        HPX_TEST_THROW(
            store.add_part(make_part(make_tokens(40, 1), 30, 35, "a"), owner)
                .get(),
            std::exception);
        HPX_TEST(same_parts(store.parts("a").get(), before));

        agents::kv_store_stats const s = store.stats().get();
        HPX_TEST_EQ(s.sessions, std::size_t(1));
        HPX_TEST_EQ(s.parts, std::size_t(3));
        HPX_TEST_EQ(s.added, std::size_t(3));
        HPX_TEST_EQ(s.refused, std::size_t(1));
        HPX_TEST_EQ(s.owner, owner);

        store.erase("a", owner).get();
        HPX_TEST(store.parts("a").get().empty());
        HPX_TEST_EQ(store.stats().get().payload_bytes, std::size_t(0));
    }

    // A session with tiles and one with rows, on the given locality: each comes
    // back as it is, and in the other layout if the model asks for that
    void test_layouts(
        hpx::id_type const& where, std::filesystem::path const& directory)
    {
        agents::kv_store const store = agents::create_kv_store(where);
        std::uint64_t const owner = store.claim().get().owner;
        session_kv_layout const rows = synthetic::wide_layout();
        session_kv_layout const tiles = session_layout_with_tiles(rows);
        std::vector<llama_token> const t = make_tokens(70, 100);
        std::vector<session_part> with_tiles;
        std::vector<session_part> with_rows;
        for (auto const& [from, to] :
            {std::pair(0u, 40u), std::pair(40u, 50u), std::pair(50u, 70u)})
        {
            with_tiles.push_back(
                synthetic::make_tiles_part(t, from, to, "tiles"));
            store.add_part(with_tiles.back(), owner).get();
            with_rows.push_back(make_part(t, from, to, "rows", 7, rows));
            store.add_part(with_rows.back(), owner).get();
        }

        HPX_TEST(same_parts(store.parts("tiles").get(), with_tiles));
        HPX_TEST(same_parts(store.parts("tiles", tiles).get(), with_tiles));
        HPX_TEST(same_parts(store.parts("rows", rows).get(), with_rows));

        std::vector<session_part> const as_rows =
            store.parts("tiles", rows).get();
        HPX_TEST_EQ(as_rows.size(), std::size_t(3));
        HPX_TEST(as_rows.front().header.layout == rows);
        HPX_TEST(same_parts(as_rows,
            session_parts_with_layout(
                {&with_tiles[0], &with_tiles[1], &with_tiles[2]}, rows)));

        std::vector<session_part> const as_tiles =
            store.parts("rows", tiles).get();
        HPX_TEST(same_parts(
            as_tiles, {synthetic::make_tiles_part(t, 0, 70, "rows")}));

        // the store has what it had
        HPX_TEST(same_parts(store.parts("tiles").get(), with_tiles));
        HPX_TEST(store.parts("unknown", tiles).get().empty());

        // a store from a checkpoint has them with their layouts, too
        std::filesystem::path const path = directory / "kv-store-layouts";
        hpx::util::save_checkpoint_to_file(store, path.string()).get();
        agents::kv_store const loaded =
            hpx::util::restore_checkpoint_from_file<agents::kv_store>(
                where, path.string())
                .get();
        HPX_TEST(same_parts(loaded.parts("tiles").get(), with_tiles));
        HPX_TEST(same_parts(loaded.parts("rows").get(), with_rows));

        // another model's layout
        session_kv_layout other = tiles;
        other.n_layer = 3;
        HPX_TEST_THROW(store.parts("tiles", other).get(), std::exception);
    }

    // Only the current owner writes, and an erased session takes no parts
    // until the next claim
    void test_owners()
    {
        agents::kv_store const store = agents::create_kv_store();
        std::vector<llama_token> const t = make_tokens(10, 100);

        // nobody has claimed it yet
        HPX_TEST_THROW(
            store.add_part(make_part(t, 0, 10, "a"), 0).get(), std::exception);
        HPX_TEST_THROW(
            store.add_part(make_part(t, 0, 10, "a"), 1).get(), std::exception);

        std::uint64_t const first = store.claim().get().owner;
        HPX_TEST(store.add_part(make_part(t, 0, 5, "a"), first).get() ==
            added::appended);

        // a new owner: the first one can't add or erase any more, and the
        // session stays as it was
        std::uint64_t const second = store.claim().get().owner;
        HPX_TEST(second > first);
        HPX_TEST_THROW(store.add_part(make_part(t, 5, 10, "a"), first).get(),
            std::exception);
        HPX_TEST_THROW(store.erase("a", first).get(), std::exception);
        HPX_TEST(hold(store.parts("a").get(), make_tokens(5, 100), "a"));
        HPX_TEST(store.add_part(make_part(t, 5, 10, "a"), second).get() ==
            added::appended);

        // erased: a part still on its way is refused, also one from 0
        store.erase("a", second).get();
        HPX_TEST_THROW(store.add_part(make_part(t, 0, 10, "a"), second).get(),
            std::exception);
        HPX_TEST(store.parts("a").get().empty());

        // other sessions go on
        HPX_TEST(store.add_part(make_part(t, 0, 10, "b"), second).get() ==
            added::appended);

        // the next owner may start the session again
        std::uint64_t const third = store.claim().get().owner;
        HPX_TEST(store.add_part(make_part(t, 0, 10, "a"), third).get() ==
            added::appended);

        agents::kv_store_stats const s = store.stats().get();
        HPX_TEST_EQ(s.sessions, std::size_t(2));
        HPX_TEST_EQ(s.added, std::size_t(4));
        HPX_TEST_EQ(s.refused, std::size_t(4));
        HPX_TEST_EQ(s.owner, third);
    }

    // created on another locality, then moved here and back, with its
    // sessions; parts added on the way continue them
    void test_moved(hpx::id_type const& there)
    {
        agents::kv_store const store = agents::create_kv_store(there);
        std::uint64_t const owner = store.claim().get().owner;
        std::vector<llama_token> t;
        fill(store, "b", t, owner);
        HPX_TEST_THROW(
            store.add_part(make_part(make_tokens(40, 1), 30, 35, "b"), owner)
                .get(),
            std::exception);
        std::vector<session_part> const before = store.parts("b").get();

        // A part larger than HPX's zero-copy threshold (8 KB): its payload
        // is sent from the part, not copied, both ways
        std::vector<llama_token> const big = make_tokens(2000, 1000);
        HPX_TEST(store.add_part(make_part(big, 0, 2000, "big"), owner).get() ==
            added::appended);
        HPX_TEST(hold(store.parts("big").get(), big, "big"));

        // a session with tiles
        std::vector<session_part> const tiles = {
            synthetic::make_tiles_part(big, 0, 40, "tiles")};
        HPX_TEST(store.add_part(tiles.front(), owner).get() == added::appended);

        // an erased session, which stays erased after the moves
        std::vector<llama_token> const c = make_tokens(10, 900);
        HPX_TEST(store.add_part(make_part(c, 0, 10, "c"), owner).get() ==
            added::appended);
        store.erase("c", owner).get();

        hpx::components::migrate<agents::server::kv_store>(
            store.get_id(), hpx::find_here())
            .get();
        HPX_TEST(
            hpx::get_colocation_id(store.get_id()).get() == hpx::find_here());
        HPX_TEST(same_parts(store.parts("b").get(), before));
        t = continue_tokens(t, 20, 5, 700);
        HPX_TEST(store.add_part(make_part(t, 20, 25, "b"), owner).get() ==
            added::appended);

        hpx::components::migrate<agents::server::kv_store>(
            store.get_id(), there)
            .get();
        HPX_TEST(hpx::get_colocation_id(store.get_id()).get() == there);
        HPX_TEST(hold(store.parts("b").get(), t, "b"));
        HPX_TEST(hold(store.parts("big").get(), big, "big"));
        HPX_TEST(same_parts(store.parts("tiles").get(), tiles));
        HPX_TEST_THROW(store.add_part(make_part(c, 0, 10, "c"), owner).get(),
            std::exception);
        agents::kv_store_stats const s = store.stats().get();
        HPX_TEST_EQ(s.parts, std::size_t(6));
        HPX_TEST_EQ(s.added, std::size_t(7));
        HPX_TEST_EQ(s.refused, std::size_t(2));
        HPX_TEST_EQ(s.owner, owner);
    }

    void save(agents::kv_store const& store, std::filesystem::path const& path)
    {
        hpx::util::save_checkpoint_to_file(store, path.string()).get();
    }

    agents::kv_store load(
        hpx::id_type const& where, std::filesystem::path const& path)
    {
        return hpx::util::restore_checkpoint_from_file<agents::kv_store>(
            where, path.string())
            .get();
    }

    std::set<std::filesystem::path> files(
        std::filesystem::path const& directory)
    {
        std::set<std::filesystem::path> found;
        for (auto const& entry : std::filesystem::directory_iterator(directory))
            found.insert(entry.path());
        return found;
    }

    // With a directory, each part is written once, and a checkpoint has the
    // state of its time. Without one, the checkpoint has the parts itself.
    void test_checkpoints(hpx::id_type const& where,
        std::filesystem::path const& directory, std::string const& parts)
    {
        std::filesystem::path const path = directory / "kv-store";
        agents::kv_store const store = agents::create_kv_store(where, parts);
        std::uint64_t const owner = store.claim().get().owner;
        std::vector<llama_token> t;
        fill(store, "a", t, owner);
        std::vector<llama_token> const big = make_tokens(2000, 1000);
        store.add_part(make_part(big, 0, 2000, "big"), owner).get();
        store.add_part(make_part(big, 0, 5, "gone"), owner).get();
        store.erase("gone", owner).get();
        save(store, path);
        std::vector<session_part> const before = store.parts("a").get();

        std::set<std::filesystem::path> first;
        if (!parts.empty())
        {
            first = files(parts);
            HPX_TEST_EQ(first.size(), std::size_t(4));

            // all 64 bits of the two checksums make the name
            session_part_header const& h = before.front().header;
            std::ostringstream name;
            name << std::hex << std::setfill('0') << std::setw(16)
                 << h.header_checksum << '-' << std::setw(16)
                 << h.payload_checksum;
            HPX_TEST(first.contains(std::filesystem::path(parts) / name.str()));
        }

        // later changes aren't in it
        std::vector<llama_token> const later = continue_tokens(t, 20, 5, 700);
        store.add_part(make_part(later, 20, 25, "a"), owner).get();
        store.erase("big", owner).get();

        agents::kv_store const loaded = load(where, path);
        HPX_TEST(loaded.get_id() != store.get_id());
        HPX_TEST(hpx::get_colocation_id(loaded.get_id()).get() == where);
        HPX_TEST(same_parts(loaded.parts("a").get(), before));
        HPX_TEST(hold(loaded.parts("big").get(), big, "big"));
        agents::kv_store_stats const s = loaded.stats().get();
        HPX_TEST_EQ(s.sessions, std::size_t(2));
        HPX_TEST_EQ(s.parts, std::size_t(4));
        HPX_TEST_EQ(s.owner, owner);

        // an erased session stays erased until the next claim, and the
        // earlier owner is refused after it
        HPX_TEST_THROW(
            loaded.add_part(make_part(big, 0, 5, "gone"), owner).get(),
            std::exception);
        std::uint64_t const next = loaded.claim().get().owner;
        HPX_TEST(next > owner);
        HPX_TEST_THROW(
            loaded.add_part(make_part(later, 20, 25, "a"), owner).get(),
            std::exception);
        HPX_TEST(loaded.add_part(make_part(later, 20, 25, "a"), next).get() ==
            added::appended);
        HPX_TEST(hold(loaded.parts("a").get(), later, "a"));

        // the next checkpoint adds one file
        save(store, path);
        HPX_TEST(hold(load(where, path).parts("a").get(), later, "a"));
        if (!parts.empty())
        {
            std::set<std::filesystem::path> const second = files(parts);
            HPX_TEST_EQ(second.size(), std::size_t(5));
            HPX_TEST(std::ranges::includes(second, first));
        }
    }

    // A part's file that is damaged or missing: the conversation ends before
    // it, the others are whole
    void test_damaged_parts(
        hpx::id_type const& where, std::filesystem::path const& directory)
    {
        std::filesystem::path const parts = directory / "damaged";
        std::filesystem::path const path = directory / "kv-store";
        agents::kv_store const store =
            agents::create_kv_store(where, parts.string());
        std::uint64_t const owner = store.claim().get().owner;
        std::vector<llama_token> const t = make_tokens(30, 100);
        store.add_part(make_part(t, 0, 10, "a"), owner).get();
        store.add_part(make_part(t, 0, 10, "b"), owner).get();
        save(store, path);
        std::set<std::filesystem::path> const first = files(parts);
        store.add_part(make_part(t, 10, 20, "a"), owner).get();
        save(store, path);
        std::set<std::filesystem::path> const second = files(parts);
        std::vector<std::filesystem::path> middle;
        std::ranges::set_difference(second, first, std::back_inserter(middle));
        HPX_TEST_EQ(middle.size(), std::size_t(1));
        store.add_part(make_part(t, 20, 30, "a"), owner).get();
        save(store, path);

        auto const check = [&]() {
            agents::kv_store const loaded = load(where, path);
            HPX_TEST(hold(loaded.parts("a").get(), make_tokens(10, 100), "a"));
            HPX_TEST(hold(loaded.parts("b").get(), make_tokens(10, 100), "b"));
        };
        std::uintmax_t const size = std::filesystem::file_size(middle.front());
        std::filesystem::resize_file(middle.front(), size - 1);
        check();
        {
            // one other byte of the payload
            std::filesystem::resize_file(middle.front(), size);
            std::fstream f(middle.front(),
                std::ios::binary | std::ios::in | std::ios::out);
            f.seekp(-1, std::ios::end);
            f.put('\x55');
        }
        check();
        std::filesystem::remove(middle.front());
        check();

        // the next checkpoint writes the missing file again
        save(store, path);
        HPX_TEST(hold(load(where, path).parts("a").get(), t, "a"));

        // the parts can't be written where a file is
        agents::kv_store const nowhere =
            agents::create_kv_store(where, path.string());
        std::uint64_t const other = nowhere.claim().get().owner;
        nowhere.add_part(make_part(t, 0, 10, "a"), other).get();
        HPX_TEST_THROW(save(nowhere, directory / "other"), std::exception);
        HPX_TEST(hold(nowhere.parts("a").get(), make_tokens(10, 100), "a"));
    }

    // The model sends parts while checkpoints are taken: each has the
    // conversation as it was at some time
    void test_concurrent(
        hpx::id_type const& where, std::filesystem::path const& directory)
    {
        std::filesystem::path const path = directory / "kv-store";
        agents::kv_store const store =
            agents::create_kv_store(where, (directory / "concurrent").string());
        std::uint64_t const owner = store.claim().get().owner;
        std::vector<llama_token> const all = make_tokens(4000, 1);
        store.add_part(make_part(all, 0, 4), owner).get();

        std::atomic<bool> stop(false);
        hpx::future<std::uint32_t> model = hpx::async([&]() {
            std::uint32_t end = 4;
            do
            {
                store.add_part(make_part(all, end, end + 4), owner).get();
                end += 4;
            } while (end != 4000 && !stop.load(std::memory_order_relaxed));
            return end;
        });
        std::size_t last = 0;
        for (int i = 0; i != 10; ++i)
        {
            save(store, path);
            std::vector<session_part> const parts =
                load(where, path).parts("s").get();
            HPX_TEST(!parts.empty() && parts.back().header.to >= last);
            last = parts.empty() ? last : parts.back().header.to;
            HPX_TEST(hold(parts,
                std::vector<llama_token>(all.begin(), all.begin() + last)));
        }
        stop.store(true, std::memory_order_relaxed);
        std::uint32_t const end = model.get();
        save(store, path);
        HPX_TEST(hold(load(where, path).parts("s").get(),
            std::vector<llama_token>(all.begin(), all.begin() + end)));
    }

    // The next model gets the times that the one before it measured, also from
    // a checkpoint; those of a refused part don't count
    void test_costs(std::filesystem::path const& directory)
    {
        agents::kv_store const store = agents::create_kv_store();
        agents::kv_claim const first = store.claim().get();
        HPX_TEST(!first.costs.importing.known());
        HPX_TEST(!first.costs.computing.known());

        agents::kv_costs costs;
        costs.importing.add(10, 20);
        costs.computing.add(5, 30);
        std::vector<llama_token> const t = make_tokens(20, 100);
        store.add_part(make_part(t, 0, 10, "a"), first.owner, costs).get();
        HPX_TEST_THROW(
            store.add_part(make_part(t, 10, 20, "a"), first.owner + 1).get(),
            std::exception);

        std::filesystem::path const path = directory / "costs";
        save(store, path);
        for (agents::kv_store const& s : {store, load(hpx::find_here(), path)})
        {
            agents::kv_claim const next = s.claim().get();
            HPX_TEST_EQ(next.owner, first.owner + 1);
            HPX_TEST_EQ(next.costs.importing.expected_us(100), 200.);
            HPX_TEST_EQ(next.costs.computing.expected_us(100), 600.);
        }
    }

    // The model's link to the store: the next store may come from a
    // checkpoint, and forgets the conversations that have ended since
    void test_next_store()
    {
        agents::kv_store const first = agents::create_kv_store();
        agents::detail::kv_link link(first.get_id());
        link.end("a");

        agents::kv_store const next = agents::create_kv_store();
        std::uint64_t const owner = next.claim().get().owner;
        std::vector<llama_token> const t = make_tokens(10, 100);
        for (std::string const id : {"a", "b"})
            next.add_part(make_part(t, 0, 10, id), owner).get();
        link.replace(next.get_id(), 1);
        while (!next.parts("a").get().empty())    // or the time limit ends it
            hpx::this_thread::sleep_for(std::chrono::milliseconds(1));
        HPX_TEST(hold(next.parts("b").get(), t, "b"));

        link.end("b");
        HPX_TEST_EQ(next.stats().get().sessions, std::size_t(0));
    }
}    // namespace

int main()
{
    test_here();
    test_owners();
    test_next_store();
    std::filesystem::path const directory =
        std::filesystem::temp_directory_path() /
        hpx::util::format("accretix-kv-store-{}", ::getpid());
    for (hpx::id_type const& where : hpx::find_all_localities())
    {
        std::filesystem::create_directories(directory);
        test_layouts(where, directory);
        test_costs(directory);
        test_checkpoints(where, directory, "");
        test_checkpoints(where, directory, (directory / "parts").string());
        test_damaged_parts(where, directory);
        test_concurrent(where, directory);
        std::filesystem::remove_all(directory);
    }
    std::vector<hpx::id_type> const others = hpx::find_remote_localities();
    for (hpx::id_type const& there : others)
        test_moved(there);
    std::cout << "kv_store_test: moved to " << others.size()
              << " other localities\n";
    return hpx::util::report_errors();
}
