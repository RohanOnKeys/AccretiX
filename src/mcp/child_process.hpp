//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// A program that the MCP server starts, see server.cpp

#pragma once

#include <chrono>
#include <optional>
#include <string>
#include <vector>

#include <sys/types.h>

namespace accretix {

    // Runs a program whose standard input is a pipe from here. The pipe
    // carries nothing: its end tells the program to end, also if this process
    // is killed. What the program prints goes to the standard error, as the
    // standard output belongs to the protocol.
    class child_process
    {
    public:
        // \param command    the path of the program, and its arguments
        // \param variable   "NAME=value", added to its environment
        // \param own_group  starts it in a process group of its own, so that
        //                   Ctrl-C in a terminal reaches only this process
        //
        // Throws std::system_error if the program can't be started
        child_process(std::vector<std::string> command,
            std::string const& variable, bool own_group = false);

        // Ends the program and waits for it
        ~child_process();

        child_process(child_process const&) = delete;
        child_process& operator=(child_process const&) = delete;

        bool is_running();

        // Asks the program to end now, if it still runs
        void terminate();

        // Closes the pipe and waits until the program has ended. Returns its
        // exit code, or 128 plus the signal that has ended it.
        int finish();

        // The same, but kills the program if it needs longer than that
        int finish(std::chrono::seconds timeout);

    private:
        pid_t pid_ = -1;
        int input_ = -1;               // the end of the pipe that writes
        std::optional<int> status_;    // once it has ended
    };
}    // namespace accretix
