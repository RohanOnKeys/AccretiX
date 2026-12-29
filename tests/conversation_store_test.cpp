//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The checkpoints of the conversation store with HPX's functions for them:
// written, loaded as a new store, written while the hub goes on, and what isn't
// a checkpoint. The store lives on each locality in turn: the test conversation_store_moved runs this with
// hpxrun.py on 2.

#include <hpx/hpx.hpp>
#include <hpx/hpx_main.hpp>
#include <hpx/modules/checkpoint.hpp>
#include <hpx/modules/testing.hpp>

#include "agents/conversation.hpp"
#include "agents/conversation_store.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <string>
#include <vector>

#include <unistd.h>

namespace {

    agents::conversation make_conversation(
        std::uint64_t const number, std::size_t const steps)
    {
        agents::step const s = {
            .call = {.name = "read_value",
                .arguments = {10.5, 200},
                .texts = {"a rod"}},
            .result = 15.75,
            .error = "none",
            .locality = 3,
            .kernel = agents::kernel_side::cpus,
            .why = 2,
        };
        return {.kind = {.name = "rod", .version = 7},
            .question = hpx::util::format("question {}", number),
            .steps = std::vector<agents::step>(steps, s),
            .number = number};
    }

    void check_conversation(agents::conversation const& c,
        std::uint64_t const number, std::size_t const steps)
    {
        HPX_TEST_EQ(c.number, number);
        HPX_TEST_EQ(c.question, hpx::util::format("question {}", number));
        HPX_TEST_EQ(c.kind.name, std::string("rod"));
        HPX_TEST_EQ(c.kind.version, std::uint32_t(7));
        HPX_TEST_EQ(c.steps.size(), steps);
        for (agents::step const& s : c.steps)
        {
            HPX_TEST_EQ(s.call.name, std::string("read_value"));
            HPX_TEST(s.call.arguments == (std::vector<double>{10.5, 200}));
            HPX_TEST(s.call.texts == std::vector<std::string>{"a rod"});
            HPX_TEST_EQ(s.result, 15.75);
            HPX_TEST_EQ(s.error, std::string("none"));
            HPX_TEST_EQ(s.locality, std::uint32_t(3));
            HPX_TEST(s.kernel == agents::kernel_side::cpus);
            HPX_TEST_EQ(static_cast<int>(s.why), 2);
        }
    }

    agents::conversation_store new_store(hpx::id_type const& where)
    {
        return agents::conversation_store(
            agents::create_conversation_store(where));
    }

    void save(agents::conversation_store const& store, std::string const& path)
    {
        hpx::util::save_checkpoint_to_file(store, path).get();
    }

    agents::conversation_store load(
        hpx::id_type const& where, std::string const& path)
    {
        return hpx::util::restore_checkpoint_from_file<
            agents::conversation_store>(where, path)
            .get();
    }

    void test_save_and_load(
        hpx::id_type const& where, std::filesystem::path const& directory)
    {
        std::string const path = (directory / "conversations").string();
        agents::conversation_store const store = new_store(where);
        std::uint64_t const owner = store.claim().get();
        store.write(make_conversation(1, 0), owner).get();
        store.write(make_conversation(2, 3), owner).get();
        save(store, path);

        // later changes aren't in it
        store.write(make_conversation(2, 5), owner).get();
        store.erase(1, owner).get();

        agents::conversation_store const loaded = load(where, path);
        HPX_TEST(loaded.get_id() != store.get_id());
        HPX_TEST(hpx::get_colocation_id(loaded.get_id()).get() == where);
        HPX_TEST_EQ(loaded.stats().get().conversations, std::size_t(2));
        check_conversation(loaded.read(1).get(), 1, 0);
        check_conversation(loaded.read(2).get(), 2, 3);

        // the next owner of the loaded store isn't the one of the saved one
        std::uint64_t const next = loaded.claim().get();
        HPX_TEST(next > owner);
        HPX_TEST_THROW(
            loaded.write(make_conversation(2, 4), owner).get(), std::exception);
        loaded.write(make_conversation(2, 4), next).get();
        check_conversation(loaded.read(2).get(), 2, 4);
        check_conversation(store.read(2).get(), 2, 5);
    }

    // What can't be written, and what isn't a complete checkpoint
    void test_errors(
        hpx::id_type const& where, std::filesystem::path const& directory)
    {
        std::string const path = (directory / "errors").string();
        agents::conversation_store const store = new_store(where);
        std::uint64_t const owner = store.claim().get();
        store.write(make_conversation(1, 2), owner).get();
        HPX_TEST_THROW(save(store, (directory / "missing" / "file").string()),
            std::exception);
        save(store, path);

        HPX_TEST_THROW(
            load(where, (directory / "none").string()), std::exception);
        std::ifstream in(path, std::ios::binary);
        std::string const bytes(std::istreambuf_iterator<char>(in), {});
        std::string const broken = (directory / "broken").string();
        for (std::size_t n = 0; n < bytes.size(); n += 13)
        {
            std::ofstream(broken, std::ios::binary) << bytes.substr(0, n);
            HPX_TEST_THROW(load(where, broken), std::exception);
        }
    }

    // The hub writes and erases while checkpoints are taken: each is a state
    // the store was in
    void test_concurrent(
        hpx::id_type const& where, std::filesystem::path const& directory)
    {
        std::string const path = (directory / "concurrent").string();
        agents::conversation_store const store = new_store(where);
        std::uint64_t const owner = store.claim().get();
        store.write(make_conversation(1, 1), owner).get();

        // Question n + 1 is there before question n goes. Goes on until the
        // checkpoints are taken, returns the last question.
        std::atomic<bool> stop(false);
        hpx::future<std::uint64_t> hub = hpx::async([&store, &stop, owner]() {
            std::uint64_t n = 1;
            do
            {
                store.write(make_conversation(n + 1, n % 5), owner).get();
                store.erase(n, owner).get();
                ++n;
            } while (!stop.load(std::memory_order_relaxed));
            return n;
        });
        for (int i = 0; i != 10; ++i)
        {
            save(store, path);
            std::size_t const n = load(where, path).stats().get().conversations;
            HPX_TEST(n == 1 || n == 2);
        }
        stop.store(true, std::memory_order_relaxed);
        std::uint64_t const last = hub.get();

        save(store, path);
        agents::conversation_store const loaded = load(where, path);
        HPX_TEST_EQ(loaded.stats().get().conversations, std::size_t(1));
        check_conversation(loaded.read(last).get(), last, (last - 1) % 5);
    }
}    // namespace

int main()
{
    std::filesystem::path const directory =
        std::filesystem::temp_directory_path() /
        hpx::util::format("accretix-conversations-{}", ::getpid());
    for (hpx::id_type const& where : hpx::find_all_localities())
    {
        std::filesystem::create_directories(directory);
        test_save_and_load(where, directory);
        test_errors(where, directory);
        test_concurrent(where, directory);
        std::filesystem::remove_all(directory);
    }
    return hpx::util::report_errors();
}
