//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The stores that replace lost ones: with what the last checkpoint has, empty
// if it can't be read, and never with that of an earlier run. The localities
// that the test kills are started by it, and run this program as well.

#include <hpx/hpx.hpp>
#include <hpx/hpx_init.hpp>
#include <hpx/modules/checkpoint.hpp>
#include <hpx/modules/testing.hpp>

#include "agents/conversation.hpp"
#include "agents/conversation_store.hpp"
#include "agents/localities.hpp"
#include "agents/state_locality.hpp"

#if defined(ACCRETIX_HAVE_LLAMA)
#include "model/kv_store.hpp"
#include "model/kv_store_stats.hpp"

#include "synthetic_parts.hpp"
#endif

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <ios>
#include <string>
#include <vector>

#include <unistd.h>

namespace {

    constexpr std::chrono::milliseconds detect(2000);

    agents::conversation make_conversation(
        std::uint64_t const number, std::size_t const steps)
    {
        return {.kind = {},
            .question = hpx::util::format("question {}", number),
            .steps = std::vector<agents::step>(steps),
            .number = number};
    }

    // Until it holds, or the test's time limit ends the program
    void wait_until(std::function<bool()> const& holds)
    {
        while (!holds())
            hpx::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    // Whether the checkpoint has the conversation
    bool has_conversation(
        std::filesystem::path const& path, std::uint64_t const number)
    {
        try
        {
            return hpx::util::restore_checkpoint_from_file<
                       agents::conversation_store>(
                       hpx::find_here(), path.string())
                       .get()
                       .read(number)
                       .get()
                       .number == number;
        }
        catch (std::exception const&)
        {
            return false;    // not there yet
        }
    }

    std::size_t conversations(agents::state_locality::in_use const& stores)
    {
        return agents::conversation_store(stores.conversations)
            .stats()
            .get()
            .conversations;
    }

#if defined(ACCRETIX_HAVE_LLAMA)
    std::vector<llama_token> const tokens = synthetic::make_tokens(20, 100);

    void add_parts(agents::state_locality::in_use const& stores)
    {
        agents::kv_store const store(stores.kv_store);
        std::uint64_t const owner = store.claim().get().owner;
        store.add_part(synthetic::make_part(tokens, 0, 12, "a"), owner).get();
        store.add_part(synthetic::make_part(tokens, 12, 20, "a"), owner).get();
    }

    bool has_parts(hpx::id_type const& store)
    {
        return synthetic::hold(
            agents::kv_store(store).parts("a").get(), tokens, "a");
    }

    // Whether the checkpoint has all parts
    bool has_saved_parts(std::filesystem::path const& path)
    {
        try
        {
            return has_parts(
                agents::restore_kv_store_id(hpx::find_here(), path.string()));
        }
        catch (std::exception const&)
        {
            return false;    // not there yet
        }
    }
#endif

    void test_restored(agents::started_localities const& started,
        agents::checkpoint_options const& options)
    {
        std::filesystem::path const directory = options.directory;
        agents::state_locality state(
            started,
#if defined(ACCRETIX_HAVE_LLAMA)
            [parts = options.kv_parts_directory()](hpx::id_type const& where) {
                return agents::create_kv_store_id(where, parts);
            },
#else
            {},
#endif
            options);

        agents::state_locality::in_use const first = state.get();
        agents::conversation_store const lost(first.conversations);
        std::uint64_t const owner = lost.claim().get();
        lost.write(make_conversation(1, 2), owner).get();
        lost.write(make_conversation(2, 3), owner).get();
#if defined(ACCRETIX_HAVE_LLAMA)
        add_parts(first);
        wait_until([&]() { return has_saved_parts(directory / "kv-store"); });
#endif
        wait_until(
            [&]() { return has_conversation(directory / "conversations", 2); });

        HPX_TEST(state.kill());
        agents::state_locality::in_use const second = state.get();
        HPX_TEST_EQ(second.generation, std::uint64_t(1));
        HPX_TEST_EQ(conversations(second), std::size_t(2));
        agents::conversation_store const restored(second.conversations);
        HPX_TEST_EQ(restored.read(1).get().steps.size(), std::size_t(2));
        HPX_TEST_EQ(restored.read(2).get().steps.size(), std::size_t(3));
        HPX_TEST_EQ(restored.read(2).get().question, std::string("question 2"));
#if defined(ACCRETIX_HAVE_LLAMA)
        HPX_TEST(has_parts(second.kv_store));
#endif

        // The next checkpoint has the new store's changes. It is damaged, and
        // nothing changes any more that would write it again.
        std::uint64_t const next = restored.claim().get();
        restored.write(make_conversation(3, 1), next).get();
        wait_until(
            [&]() { return has_conversation(directory / "conversations", 3); });
        hpx::this_thread::sleep_for(3 * options.every);
        std::ofstream(directory / "conversations", std::ios::binary)
            << "damaged";

        HPX_TEST(state.kill());
        agents::state_locality::in_use const third = state.get();
        HPX_TEST_EQ(third.generation, std::uint64_t(2));
        HPX_TEST_EQ(conversations(third), std::size_t(0));
#if defined(ACCRETIX_HAVE_LLAMA)
        HPX_TEST(has_parts(third.kv_store));
#endif

        // for test_earlier_run
        agents::conversation_store const last(third.conversations);
        last.write(make_conversation(4, 1), last.claim().get()).get();
    }

    // The files of an earlier run in the same directory
    void test_earlier_run(agents::started_localities const& started,
        agents::checkpoint_options const& options)
    {
        HPX_TEST(has_conversation(
            std::filesystem::path(options.directory) / "conversations", 4));
        agents::state_locality state(started, {}, options);
        HPX_TEST_EQ(conversations(state.get()), std::size_t(0));
        HPX_TEST(state.kill());
        HPX_TEST_EQ(conversations(state.get()), std::size_t(0));
    }
}    // namespace

int hpx_main()
{
    if (hpx::get_locality_id() != 0)
        return agents::run_started_locality(detect);

    std::filesystem::path const directory =
        std::filesystem::temp_directory_path() /
        hpx::util::format("accretix-state-{}", ::getpid());
    agents::checkpoint_options const options{
        directory.string(), std::chrono::milliseconds(20)};
    {
        agents::locality_options how;
        how.threads = 2;
        how.detect = detect;
        agents::started_localities const started =
            agents::create_started_localities(how);
        test_restored(started, options);
        test_earlier_run(started, options);
        started.finish().get();
    }
    std::filesystem::remove_all(directory);
    return hpx::finalize();
}

int main(int argc, char* argv[])
{
    hpx::init_params params;
    // as in the program (main.cpp)
    params.cfg = {"hpx.agas.max_pending_refcnt_requests!=1",
        "hpx.expect_connecting_localities=1"};
    HPX_TEST_EQ(hpx::init(argc, argv, params), 0);
    return hpx::util::report_errors();
}
