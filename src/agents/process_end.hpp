//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Ends a process for certain, on this machine or on another host. There, ending
// the ssh that started it isn't enough: the process goes on.

#pragma once

#include <hpx/modules/process_local.hpp>
#include <hpx/modules/serialization.hpp>

#include "agents/export_definitions.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace agents::detail {

    // Tells one process from all others: a pid alone may belong to another
    // process later, and means something else on another host or in another
    // container.
    struct process_identity
    {
        std::string boot;                // the host's boot id
        std::string namespaces;          // those its pid and time belong to
        std::uint64_t start_time = 0;    // in clock ticks since the host's boot
        std::int32_t pid = 0;            // 0: not known

        template <typename Archive>
        void serialize(Archive& ar, unsigned)
        {
            // clang-format off
            ar & boot & namespaces & start_time & pid;
            // clang-format on
        }
    };

    // Reads the identity of this process from /proc. If it can't, the pid is 0,
    // and end_process() never tells that the process has ended.
    ACCRETIX_EXPORT process_identity this_process();

    // What is known about a process that had to end
    enum class process_end : std::uint8_t
    {
        ended,      // nothing of it runs any more
        running,    // it still runs, after end_process() though it was killed
        unknown     // it may still run: its host gave no answer, was started
                    // again, or doesn't know the process
    };

    // Kills the given process if it still runs, and waits until it has ended.
    // Kills no other process. Call it on an HPX thread.
    //
    // \param on       runs a command on the host of the process, as the same
    //                 user; without it, the process is on this machine
    // \param timeout  of the whole call, or 1 s more. The process gets half of
    //                 it to end.
    ACCRETIX_EXPORT process_end end_process(
        process_identity const& which, std::chrono::seconds timeout);
    ACCRETIX_EXPORT process_end end_process(
        hpx::process::initializers::on_host_ const& on,
        process_identity const& which, std::chrono::seconds timeout);

    // Tells whether the given process has ended, and leaves it alone if not.
    // The parameters are those of end_process().
    ACCRETIX_EXPORT process_end look_at_process(
        process_identity const& which, std::chrono::seconds timeout);
    ACCRETIX_EXPORT process_end look_at_process(
        hpx::process::initializers::on_host_ const& on,
        process_identity const& which, std::chrono::seconds timeout);

    // Runs a script of sh on another host, with its arguments $1 and so on, and
    // writes what it prints to a file here. Returns its exit code, or that of
    // ssh (255); empty if it doesn't end within the time. Call it on an HPX
    // thread.
    ACCRETIX_EXPORT std::optional<int> run_script_on(
        hpx::process::initializers::on_host_ const& on, char const* script,
        std::vector<std::string> const& arguments, std::chrono::seconds timeout,
        std::string const& output_file);

    // The processes that an instance of AccretiX has started are listed in a
    // file, so that somebody else can end them if the instance fails: they
    // can't join another one, and would take part in what belongs to that.
    struct listed_process
    {
        process_identity identity;
        std::string host{};    // empty for this machine
        std::vector<std::string> ssh_options{};
    };

    // Creates the file if needed, for this user only: its ssh options can run
    // commands. Throws std::runtime_error if it can't.
    ACCRETIX_EXPORT void create_list(std::string const& file);

    // Whether the open file is still the one with this name: not after it was
    // renamed or removed, also if there is a new one
    ACCRETIX_EXPORT bool is_file(int open_file, std::string const& name);

    // Adds a process to the file. Several processes may do that at the same
    // time. Throws std::runtime_error if it can't.
    //
    // Whoever ends the processes in the list renames or removes the file
    // first. If that has happened, this returns false: the process may have
    // been added too late, and has to end itself.
    ACCRETIX_EXPORT bool add_to_list(
        std::string const& file, listed_process const& process);

    // Ends all processes in the file, at the same time, as end_process() does.
    // Those that have ended already are left alone, also if their pid belongs
    // to another process now. Returns how many may still run, with the lines
    // that can't be read. Throws std::runtime_error if there is no such file.
    // Call it on an HPX thread.
    ACCRETIX_EXPORT std::size_t end_listed(
        std::string const& file, std::chrono::seconds timeout);
}    // namespace agents::detail
