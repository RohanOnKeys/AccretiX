//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Starts a locality, and one of the two is lost while no supervision runs that
// would notice it. The first two cases need lost_root_test.py: the started
// locality kills this one (locality 0).
//
//     lost_root --when=joining|leaving|connecting
//
// joining: right before the started locality starts its supervision
// leaving: once its shutdown has begun, which has stopped its supervision
// connecting: the started locality never runs, though it has registered. It
//     ends itself, and locality 0 has to give it up, and end normally.

#include <hpx/hpx.hpp>
#include <hpx/hpx_init.hpp>
#include <hpx/modules/testing.hpp>

#include "agents/localities.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdio>
#include <string>
#include <string_view>

namespace {

    using namespace std::chrono_literals;

    // The value of --when, also before HPX runs
    std::string when;

    void kill_this()
    {
        std::raise(SIGKILL);
    }
}    // namespace

HPX_PLAIN_ACTION(kill_this, kill_this_action)

namespace {

    void kill_root()
    {
        hpx::post<kill_this_action>(hpx::find_root_locality());
        // it is gone when this returns
        hpx::this_thread::sleep_for(500ms);
    }

    // A startup function. The locality has registered by then.
    void never_connect()
    {
        // (not forever, should nothing end it)
        if (when == "connecting" && hpx::get_locality_id() != 0)
            hpx::this_thread::sleep_for(60s);
    }
}    // namespace

int hpx_main()
{
    std::chrono::milliseconds const detect = 1s;

    if (hpx::get_locality_id() != 0)
    {
        if (when == "joining")
            kill_root();
        int const result = agents::run_started_locality(detect);
        if (when == "leaving")
            hpx::register_pre_shutdown_function(&kill_root);
        return result;
    }

    agents::locality_options options;
    options.threads = 2;
    options.detect = detect;
    // long enough to register on a slow machine
    options.start_timeout = when == "connecting" ? 20s : 8s;
    options.leave_timeout = 4s;
    options.arguments.push_back("--when=" + when);
    agents::started_localities const started =
        agents::create_started_localities(options);
    // whether the started locality has registered
    std::atomic<bool> done = false;
    hpx::future<bool> registered = hpx::async([&done] {
        while (!done.load(std::memory_order_relaxed))
        {
            if (hpx::find_all_localities().size() == 2)
                return true;
            hpx::this_thread::sleep_for(50ms);
        }
        return false;
    });

    bool failed = false;
    try
    {
        started.start(agents::locality_use::agents);
    }
    catch (hpx::exception const& e)
    {
        std::fprintf(stderr, "starting failed: %s\n", e.what());
        failed = true;
    }
    done.store(true, std::memory_order_relaxed);
    HPX_TEST(registered.get());
    HPX_TEST_EQ(failed, when == "connecting");
    HPX_TEST_EQ(hpx::find_all_localities().size(),
        static_cast<std::size_t>(failed ? 1 : 2));

    // without letting the locality leave first
    return hpx::finalize();
}

int main(int argc, char* argv[])
{
    hpx::program_options::options_description options;
    options.add_options()("when", hpx::program_options::value<std::string>());

    constexpr std::string_view option = "--when=";
    for (int i = 1; i != argc; ++i)
    {
        if (std::string_view const arg = argv[i]; arg.starts_with(option))
            when = arg.substr(option.size());
    }

    hpx::init_params params;
    params.desc_cmdline = options;
    params.startup = &never_connect;
    // as in the program (main.cpp)
    params.cfg = {"hpx.agas.max_pending_refcnt_requests!=1",
        "hpx.expect_connecting_localities=1"};
    HPX_TEST_EQ(hpx::init(argc, argv, params), 0);
    return hpx::util::report_errors();
}
