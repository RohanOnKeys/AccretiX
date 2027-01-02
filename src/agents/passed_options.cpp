//  Copyright (c) 2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "agents/passed_options.hpp"

#include <hpx/modules/format.hpp>
#include <hpx/modules/program_options.hpp>
#include <hpx/modules/runtime_local.hpp>

#include <algorithm>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace agents {

    namespace {

        constexpr std::string_view ini_option = "--hpx:ini=";
        constexpr std::string_view queuing_option = "--hpx:queuing=";

        // The entries of HPX's configuration that belong to one process. One
        // that ends with a dot stands for a whole section.
        constexpr std::string_view of_one_process[] = {
            // its threads and cores, and what depends on their number
            "hpx.os_threads", "hpx.force_min_os_threads", "hpx.cores",
            "hpx.first_used_core", "hpx.pu_offset", "hpx.pu_step",
            "hpx.affinity", "hpx.bind", "hpx.bind-provided",
            "hpx.use_process_mask", "hpx.numa_sensitive",
            "hpx.thread_queue.high_priority_queues",
            // its place among the localities
            "hpx.localities", "hpx.locality", "hpx.locality_name", "hpx.node",
            "hpx.nodes", "hpx.nodefile", "hpx.runtime_mode",
            "hpx.expect_connecting_localities", "hpx.agas.address",
            "hpx.agas.port", "hpx.agas.service_mode",
            // where others reach it. The Blackhole parcelport opens a card.
            "hpx.parcel.address", "hpx.parcel.port", "hpx.parcel.bootstrap",
            "hpx.parcel.blackhole.",
            // what it prints
            "hpx.print_counter."};

        // The name in "name=value" or "name!=value". HPX ignores blanks around
        // it.
        std::string_view name_of(std::string_view const setting)
        {
            std::string_view name =
                setting.substr(0, setting.find_first_of("!:="));
            name.remove_prefix(
                (std::min) (name.find_first_not_of(" \t"), name.size()));
            return name.substr(0, name.find_last_not_of(" \t") + 1);
        }

        bool belongs_to_one_process(std::string_view const setting)
        {
            std::string_view const name = name_of(setting);

            // the files of the logs, for instance hpx.logging.agas.destination
            if (name.starts_with("hpx.logging.") &&
                name.ends_with("destination"))
                return true;

            // Which parcelports a locality uses, for instance
            // hpx.parcel.mpi.enable: the launcher of HPX chooses TCP for those
            // that connect.
            if (name.starts_with("hpx.parcel.") &&
                (name.ends_with(".enable") || name.ends_with(".priority") ||
                    name.ends_with(".rank")))
                return true;

            return std::ranges::any_of(
                of_one_process, [&](std::string_view const entry) {
                    return entry.ends_with('.') ? name.starts_with(entry) :
                                                  name == entry;
                });
        }
    }    // namespace

    std::vector<std::string> options_to_pass_on(
        hpx::program_options::variables_map const& vm)
    {
        std::vector<std::string> options;
        if (vm.count("hpx:queuing") != 0)
        {
            // With the '!' it replaces one that the locality may find in its
            // environment (HPX_COMMANDLINE_OPTIONS). Without, giving the option
            // twice is an error.
            std::string const queuing = vm["hpx:queuing"].as<std::string>();
            options.push_back(std::string(queuing_option) +
                (queuing.starts_with('!') ? "" : "!") + queuing);
        }
        if (vm.count("hpx:ini") != 0)
        {
            for (std::string const& setting :
                vm["hpx:ini"].as<std::vector<std::string>>())
            {
                if (!belongs_to_one_process(setting))
                    options.push_back(std::string(ini_option) + setting);
            }
        }

        // If the scheduler tuner records here, each of the localities gets a
        // file of its own: HPX puts in the number of the process. This comes
        // after a name from the command line, and replaces it. They run in the
        // directory of the program, so a directory in the name is made
        // absolute. A plain name isn't: on another host, this directory may not
        // exist.
        std::string record =
            hpx::get_config_entry("hpx.scheduler_tuner.record", "");
        if (record.empty() &&
            hpx::get_config_entry("hpx.scheduler_tuner", "").find("record") !=
                std::string::npos)
        {
            record = "scheduler-tuning";    // as HPX calls it without a name
        }
        if (!record.empty())
        {
            if (std::filesystem::path(record).has_parent_path())
                record = std::filesystem::absolute(record).string();
            options.push_back(hpx::util::format(
                "{}hpx.scheduler_tuner.record!={}-$[system.pid]", ini_option,
                record));
        }
        return options;
    }

    bool is_scheduler_option(std::string_view const option)
    {
        if (option.starts_with(queuing_option))
            return true;
        if (!option.starts_with(ini_option))
            return false;
        std::string_view const name = name_of(option.substr(ini_option.size()));

        // hpx.scheduler, hpx.scheduler_tuner and what belongs to it, the
        // queues, and how long idle worker threads look for work and sleep
        constexpr std::string_view beginnings[] = {"hpx.scheduler",
            "hpx.default_scheduler_mode", "hpx.fast_idle_", "hpx.idle_",
            "hpx.min_idle_", "hpx.max_idle_", "hpx.max_busy_", "hpx.polling_",
            "hpx.thread_queue.", "hpx.max_background_threads", "hpx.sentinel_"};
        return std::ranges::any_of(
            beginnings, [&](std::string_view const beginning) {
                return name.starts_with(beginning);
            });
    }
}    // namespace agents
