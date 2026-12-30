//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "mcp/child_process.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <iterator>
#include <optional>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

namespace accretix {

    namespace {

        // The pointers that posix_spawn needs, with nullptr at the end. The
        // texts have to exist as long as they do.
        std::vector<char*> pointers_to(std::vector<std::string>& texts)
        {
            std::vector<char*> pointers;
            pointers.reserve(texts.size() + 1);
            std::ranges::transform(texts, std::back_inserter(pointers),
                [](std::string& text) { return text.data(); });
            pointers.push_back(nullptr);
            return pointers;
        }

        // Asks whether the process pid has ended, or waits for that without
        // WNOHANG. Returns its exit code then, or 128 plus the signal that
        // has ended it.
        std::optional<int> wait_for(pid_t const pid, int const options)
        {
            int status = 0;
            pid_t ended = -1;
            do
            {
                ended = ::waitpid(pid, &status, options);
            } while (ended == -1 && errno == EINTR);

            if (ended == 0)
                return std::nullopt;
            if (ended == -1)
                return 1;    // it is gone, and nobody knows its exit code
            return WIFSIGNALED(status) ? 128 + WTERMSIG(status) :
                                         WEXITSTATUS(status);
        }
    }    // namespace

    child_process::child_process(std::vector<std::string> command,
        std::string const& variable, bool own_group)
    {
        std::vector<std::string> variables{variable};
        for (char** v = environ; *v != nullptr; ++v)
            variables.emplace_back(*v);

        // no other program may inherit the end that writes: the child would
        // then never see the end of its input
        std::array<int, 2> ends{};
        if (::pipe2(ends.data(), O_CLOEXEC) != 0)
            throw std::system_error(errno, std::generic_category(), "pipe2");

        posix_spawn_file_actions_t actions;
        ::posix_spawn_file_actions_init(&actions);
        ::posix_spawn_file_actions_adddup2(&actions, ends[0], STDIN_FILENO);
        ::posix_spawn_file_actions_adddup2(
            &actions, STDERR_FILENO, STDOUT_FILENO);

        // the server ignores SIGPIPE, which the program would inherit
        sigset_t defaults;
        ::sigemptyset(&defaults);
        ::sigaddset(&defaults, SIGPIPE);
        posix_spawnattr_t attributes;
        ::posix_spawnattr_init(&attributes);
        ::posix_spawnattr_setsigdefault(&attributes, &defaults);
        int flags = POSIX_SPAWN_SETSIGDEF;
        if (own_group)
        {
            // 0: the group gets the number of the program's process
            ::posix_spawnattr_setpgroup(&attributes, 0);
            flags |= POSIX_SPAWN_SETPGROUP;
            // That group is in the background of a terminal, where writing to
            // it stops a program if the terminal says so (stty tostop). The
            // program inherits the signal ignored, as in HPX's process groups;
            // this process doesn't need it either.
            ::signal(SIGTTOU, SIG_IGN);
        }
        ::posix_spawnattr_setflags(&attributes, static_cast<short>(flags));

        int const error =
            ::posix_spawn(&pid_, command.front().c_str(), &actions, &attributes,
                pointers_to(command).data(), pointers_to(variables).data());
        ::posix_spawnattr_destroy(&attributes);
        ::posix_spawn_file_actions_destroy(&actions);
        ::close(ends[0]);
        input_ = ends[1];
        if (error != 0)
        {
            ::close(input_);
            throw std::system_error(
                error, std::generic_category(), command.front());
        }
    }

    child_process::~child_process()
    {
        finish();
    }

    bool child_process::is_running()
    {
        if (!status_)
            status_ = wait_for(pid_, WNOHANG);
        return !status_;
    }

    void child_process::terminate()
    {
        if (is_running())
            ::kill(pid_, SIGTERM);
    }

    int child_process::finish()
    {
        if (int const input = std::exchange(input_, -1); input != -1)
            ::close(input);
        if (!status_)
            status_ = wait_for(pid_, 0);
        return *status_;
    }

    int child_process::finish(std::chrono::seconds const timeout)
    {
        if (int const input = std::exchange(input_, -1); input != -1)
            ::close(input);
        auto const deadline = std::chrono::steady_clock::now() + timeout;
        while (is_running() && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        if (is_running())
            ::kill(pid_, SIGKILL);
        return finish();
    }
}    // namespace accretix
