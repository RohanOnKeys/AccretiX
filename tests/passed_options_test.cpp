//  Copyright (c) 2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The localities that locality 0 starts get the settings of HPX on its command
// line (see tests/CMakeLists.txt), but for those that belong to one process,
// and, where a model will live, for those of the scheduler. The started
// localities run this program as well.

#include <hpx/hpx.hpp>
#include <hpx/hpx_init.hpp>
#include <hpx/modules/program_options.hpp>
#include <hpx/modules/testing.hpp>

#include "agents/localities.hpp"
#include "agents/passed_options.hpp"

#include <chrono>
#include <filesystem>
#include <string>
#include <vector>

namespace {

    constexpr std::chrono::milliseconds detect(2000);

    std::string setting(std::string const& entry)
    {
        return hpx::get_config_entry(entry, "none");
    }
}    // namespace

HPX_PLAIN_ACTION(setting, setting_action)

namespace {

    std::string setting_on(hpx::id_type const& locality, char const* entry)
    {
        return hpx::async<setting_action>(locality, std::string(entry)).get();
    }

    void test_scheduler_options()
    {
        using agents::is_scheduler_option;
        HPX_TEST(is_scheduler_option("--hpx:queuing=static"));
        HPX_TEST(is_scheduler_option("--hpx:ini=hpx.scheduler=static"));
        HPX_TEST(is_scheduler_option(
            "--hpx:ini=hpx.scheduler_tuner.adaptive-spin.tune_sentinel!=1"));
        HPX_TEST(is_scheduler_option("--hpx:ini=hpx.max_idle_loop_count=10"));
        HPX_TEST(is_scheduler_option("--hpx:ini= hpx.scheduler = static"));
        HPX_TEST(is_scheduler_option("--hpx:ini=hpx.max_background_threads=1"));
        HPX_TEST(is_scheduler_option(
            "--hpx:ini=hpx.thread_queue.max_terminated_threads=10"));
        HPX_TEST(is_scheduler_option(
            "--hpx:ini=hpx.sentinel_idle_backoff_time=100"));
        HPX_TEST(!is_scheduler_option("--hpx:ini=hpx.tracing.enabled=0"));
        HPX_TEST(!is_scheduler_option("--detect-ms=2000"));
    }

    // what is passed on of these settings
    std::vector<std::string> passed(std::vector<std::string> const& settings)
    {
        hpx::program_options::variables_map vm;
        vm.insert({"hpx:ini",
            hpx::program_options::variable_value(
                hpx::any_nonser(settings), false)});
        return agents::options_to_pass_on(vm);
    }

    void test_single_settings()
    {
        // these belong to one process
        for (char const* name : {"hpx.os_threads", "hpx.force_min_os_threads",
                 "hpx.first_used_core", "hpx.thread_queue.high_priority_queues",
                 "hpx.locality", "hpx.agas.address", "hpx.agas.port",
                 "hpx.agas.service_mode", "hpx.parcel.port",
                 "hpx.parcel.bootstrap", "hpx.parcel.mpi.enable",
                 "hpx.parcel.mpi.priority", "hpx.parcel.mpi.rank",
                 "hpx.parcel.blackhole.nodes", "hpx.print_counter.interval",
                 "hpx.logging.agas.destination"})
        {
            std::string const entry(name);
            HPX_TEST(passed({entry + "=1"}).empty());
            HPX_TEST(passed({" " + entry + " != 1"}).empty());
        }

        using settings = std::vector<std::string>;
        HPX_TEST(passed({"hpx.agas.local_cache_size=128"}) ==
            settings{"--hpx:ini=hpx.agas.local_cache_size=128"});
        HPX_TEST(passed({"hpx.parcel.tcp.zero_copy_optimization=0"}) ==
            settings{"--hpx:ini=hpx.parcel.tcp.zero_copy_optimization=0"});
    }

    // Each process has a recording of its own, if this one records. Setting the
    // entries now doesn't start a recording here any more.
    void test_recording()
    {
        using settings = std::vector<std::string>;
        HPX_TEST(passed({"hpx.scheduler_tuner.record="}) ==
            settings{"--hpx:ini=hpx.scheduler_tuner.record="});

        hpx::set_config_entry("hpx.scheduler_tuner.record", "a");
        settings const named = {"--hpx:ini=hpx.scheduler_tuner.record=a",
            "--hpx:ini=hpx.scheduler_tuner.record!=a-$[system.pid]"};
        HPX_TEST(passed({"hpx.scheduler_tuner.record=a"}) == named);

        // the started processes run in another directory
        hpx::set_config_entry("hpx.scheduler_tuner.record", "out/a");
        HPX_TEST(passed({}) ==
            settings{"--hpx:ini=hpx.scheduler_tuner.record!=" +
                std::filesystem::absolute("out/a").string() +
                "-$[system.pid]"});
        hpx::set_config_entry("hpx.scheduler_tuner.record", "");

        // without a name
        std::string const tuner =
            hpx::get_config_entry("hpx.scheduler_tuner", "");
        hpx::set_config_entry("hpx.scheduler_tuner", "adaptive-spin,record");
        HPX_TEST(passed({}) ==
            settings{"--hpx:ini=hpx.scheduler_tuner.record!="
                     "scheduler-tuning-$[system.pid]"});
        hpx::set_config_entry("hpx.scheduler_tuner", tuner);
    }

    // what belongs to one process isn't passed on, the rest is, in its order
    void test_what_is_passed(hpx::program_options::variables_map const& vm)
    {
        std::vector<std::string> const expected = {
            "--hpx:queuing=!local-priority-tuned-fifo",
            "--hpx:ini=accretix.test.first!=a value with spaces",
            "--hpx:ini=hpx.max_idle_backoff_time!=500",
            "--hpx:ini=accretix.test.first!=replaced"};
        HPX_TEST(agents::options_to_pass_on(vm) == expected);
    }
}    // namespace

int hpx_main(hpx::program_options::variables_map& vm)
{
    if (hpx::get_locality_id() != 0)
        return agents::run_started_locality(detect);

    test_scheduler_options();
    test_single_settings();
    test_recording();
    test_what_is_passed(vm);
    {
        agents::locality_options how;
        how.threads = 2;
        how.detect = detect;
        how.hpx_options = agents::options_to_pass_on(vm);
        how.model.threads = 2;
        how.model.gets_model = true;
        agents::started_localities started =
            agents::create_started_localities(how);

        hpx::id_type const agents = started.start().target;
        hpx::id_type const model =
            started.start(agents::locality_use::model).target;

        // the last of two values counts, as here
        HPX_TEST_EQ(setting("accretix.test.first"), "replaced");
        HPX_TEST_EQ(setting_on(agents, "accretix.test.first"), "replaced");
        HPX_TEST_EQ(setting_on(model, "accretix.test.first"), "replaced");

        HPX_TEST_EQ(
            setting_on(agents, "hpx.scheduler"), "local-priority-tuned-fifo");
        HPX_TEST_EQ(setting_on(agents, "hpx.max_idle_backoff_time"), "500");
        HPX_TEST_NEQ(
            setting_on(model, "hpx.scheduler"), "local-priority-tuned-fifo");
        HPX_TEST_NEQ(setting_on(model, "hpx.max_idle_backoff_time"), "500");

        // belongs to this process
        HPX_TEST_EQ(setting("hpx.logging.application.destination"), "cerr");
        HPX_TEST_NEQ(
            setting_on(agents, "hpx.logging.application.destination"), "cerr");

        started.finish().get();
    }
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
