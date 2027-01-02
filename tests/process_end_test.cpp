//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Ends processes with agents::detail::end_process(). The "other host" is this
// one: a shell stands in for ssh, and runs the command here. The processes are
// this program as well, started with --wait: it only waits to be killed.

#include <hpx/hpx_init.hpp>
#include <hpx/modules/format.hpp>
#include <hpx/modules/process_local.hpp>
#include <hpx/modules/testing.hpp>
#include <hpx/modules/util.hpp>

#include "agents/process_end.hpp"

#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <ios>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <pthread.h>
#include <sys/prctl.h>
#include <unistd.h>

namespace {

    namespace process = hpx::process;
    using namespace std::chrono_literals;
    using agents::detail::process_end;
    using agents::detail::process_identity;

    // The process: writes its identity to the file, and waits. With
    // first_thread_ends, its first thread ends, and another one waits.
    [[noreturn]] void wait_here(std::string const& file, char const* const name,
        bool const first_thread_ends)
    {
        ::alarm(60);    // in case nobody ends it
        ::prctl(PR_SET_NAME, name);
        process_identity const self = agents::detail::this_process();
        std::ofstream(file + ".new")
            << self.pid << ' ' << self.start_time << ' ' << self.boot << ' '
            << self.namespaces << '\n';
        std::filesystem::rename(file + ".new", file);

        auto const wait = [] {
            while (true)
                ::pause();
        };
        if (first_thread_ends)
        {
            std::thread(wait).detach();
            ::pthread_exit(nullptr);
        }
        wait();
        std::abort();    // never reached
    }

    // Such a process, with its identity
    struct waiting_process
    {
        process_identity identity;
        process::process_handle child;
        mutable std::optional<int> collected;

        // name: as /proc/<pid>/stat has it
        explicit waiting_process(char const* const name = "waiting",
            bool const first_thread_ends = false)
          : child(start(name, first_thread_ends))
        {
            while (!std::filesystem::exists(file()) && runs())
                ;
            std::ifstream(file()) >> identity.pid >> identity.start_time >>
                identity.boot >> identity.namespaces;
            std::filesystem::remove(file());

            // The tests send signals to it: 0 would be this program as well
            if (identity.pid <= 0)
                throw std::runtime_error("the process to end didn't start");
        }

        ~waiting_process()
        {
            if (runs())
                process::terminate(child);
        }

        waiting_process(waiting_process const&) = delete;
        waiting_process& operator=(waiting_process const&) = delete;

        static std::string file()
        {
            return (std::filesystem::temp_directory_path() /
                ("accretix_process_end_" + std::to_string(::getpid())))
                .string();
        }

        static process::process_handle start(
            char const* const name, bool const first_thread_ends)
        {
            std::string const program = hpx::util::get_executable_filename();
            std::vector<std::string> const arguments = {program, "--wait",
                file(), name, first_thread_ends ? "ends" : "waits"};
            return process::execute(process::initializers::run_exe(program),
                process::initializers::set_args(arguments),
                process::initializers::inherit_env(),
                process::initializers::throw_on_error());
        }

        // Whether it still runs a moment later
        bool runs() const
        {
            return !exit_code(100ms).has_value();
        }

        // Whether it was killed
        bool was_killed() const
        {
            return exit_code(5s) == 128 + SIGKILL;
        }

        // The exit code, which can be collected only once
        std::optional<int> exit_code(std::chrono::milliseconds timeout) const
        {
            if (!collected)
                collected = process::wait_for_exit_for(child, timeout);
            return collected;
        }

        void end() const
        {
            process::terminate(child);
            HPX_TEST(was_killed());
        }
    };

    // Runs the script, which finds the command in $1
    hpx::process::initializers::on_host_ on(std::string const& script)
    {
        return hpx::process::initializers::on_host("host",
            hpx::process::remote_launcher({"/bin/sh", "-c", script, "{host}"}));
    }

    process_end end(process_identity const& which,
        std::string const& script = R"(eval "$1")",
        std::chrono::seconds const timeout = 10s)
    {
        return agents::detail::end_process(on(script), which, timeout);
    }

    // Ends processes that run, also one whose name looks like the fields
    // behind it, one that is stopped, and one whose first thread has ended,
    // which is a zombie, but still runs
    void test_ends()
    {
        for (char const* const name : {"waiting", "a) Z 1 (b) c"})
        {
            waiting_process const p(name);
            HPX_TEST(p.runs());
            HPX_TEST(end(p.identity) == process_end::ended);
            HPX_TEST(p.was_killed());

            // there is nothing left to end
            HPX_TEST(end(p.identity) == process_end::ended);
        }

        waiting_process const here;
        HPX_TEST(agents::detail::end_process(here.identity, 10s) ==
            process_end::ended);
        HPX_TEST(here.was_killed());

        waiting_process const stopped;
        ::kill(stopped.identity.pid, SIGSTOP);
        HPX_TEST(end(stopped.identity) == process_end::ended);
        HPX_TEST(stopped.was_killed());

        waiting_process const zombie("waiting", true);
        HPX_TEST(zombie.runs());
        HPX_TEST(end(zombie.identity) == process_end::ended);
        HPX_TEST(zombie.was_killed());
    }

    // Looks at processes, and leaves them alone
    void test_look()
    {
        using agents::detail::look_at_process;
        auto const on_host = on(R"(eval "$1")");

        waiting_process const p;
        HPX_TEST(look_at_process(p.identity, 10s) == process_end::running);
        HPX_TEST(
            look_at_process(on_host, p.identity, 10s) == process_end::running);
        HPX_TEST(p.runs());

        // it has ended, but nobody has collected its exit code
        process::terminate(p.child);
        HPX_TEST(end(p.identity) == process_end::ended);
        HPX_TEST(look_at_process(p.identity, 10s) == process_end::ended);
        HPX_TEST(
            look_at_process(on_host, p.identity, 10s) == process_end::ended);
        HPX_TEST(p.was_killed());

        HPX_TEST(look_at_process(on("exit 255"), p.identity, 10s) ==
            process_end::unknown);
    }

    void test_other_process()
    {
        // The pid belongs to another process: the one to end has ended already
        waiting_process const p;
        process_identity other = p.identity;
        --other.start_time;
        HPX_TEST(end(other) == process_end::ended);

        // On another machine, or in another container, nothing is known about
        // it
        other = p.identity;
        other.boot = "another";
        HPX_TEST(end(other) == process_end::unknown);
        other = p.identity;
        other.namespaces = "another";
        HPX_TEST(end(other) == process_end::unknown);

        HPX_TEST(p.runs());
        p.end();
    }

    // Runs the script with a part of it replaced (a sed command)
    process_end end_with(process_identity const& which, std::string const& sed)
    {
        return end(which,
            hpx::util::format(
                R"sh(eval "$(printf %s "$1" | sed '{}')")sh", sed),
            6s);
    }

    void test_still_runs()
    {
        waiting_process const p;

        // the process can't be killed
        HPX_TEST(
            end_with(p.identity, "s/kill -9/true/") == process_end::running);

        // Nothing is known about a process that can't be seen, although it
        // takes signals, or whose state can't be read. It isn't killed then:
        // its pid may belong to another one, here with another start time.
        HPX_TEST(end_with(p.identity, R"(s#-d "/proc/$pid"#-d /none#)") ==
            process_end::unknown);
        process_identity other = p.identity;
        --other.start_time;
        for (process_identity const& which : {p.identity, other})
        {
            HPX_TEST(end_with(which, R"(s#cat "/proc/$pid/stat"#false#)") ==
                process_end::unknown);
        }

        // /proc shows other processes than those the shell numbers
        HPX_TEST(end_with(p.identity, "s#readlink /proc/self;*#echo 1#") ==
            process_end::unknown);

        // the process hasn't told its identity
        HPX_TEST(end({}) == process_end::unknown);

        HPX_TEST(p.runs());
        p.end();
    }

    // ssh can't reach the host, or the host doesn't answer: then this gives up
    // in time
    void test_no_answer()
    {
        waiting_process const p;
        HPX_TEST(end(p.identity, "exit 255") == process_end::unknown);

        auto const start = std::chrono::steady_clock::now();
        HPX_TEST(end(p.identity, "exec sleep 60", 2s) == process_end::unknown);
        HPX_TEST(std::chrono::steady_clock::now() - start < 10s);

        HPX_TEST(p.runs());
        p.end();
    }

    // What tells a process that adds itself to a list too late
    void test_is_file()
    {
        using agents::detail::is_file;

        std::string const name = waiting_process::file() + ".named";
        std::string const renamed = name + ".renamed";
        agents::detail::create_list(name);
        int const file = ::open(name.c_str(), O_RDONLY | O_CLOEXEC);
        HPX_TEST(file != -1);
        HPX_TEST(is_file(file, name));

        std::filesystem::rename(name, renamed);
        HPX_TEST(!is_file(file, name));
        HPX_TEST(is_file(file, renamed));

        agents::detail::create_list(name);    // another one with this name
        HPX_TEST(!is_file(file, name));

        ::close(file);
        std::filesystem::remove(name);
        std::filesystem::remove(renamed);
    }

    // The list of processes: all of them are ended, those that have ended
    // already do no harm, and a last line that isn't complete is told
    void test_list()
    {
        using agents::detail::add_to_list;
        using agents::detail::create_list;
        using agents::detail::end_listed;

        std::string const list = waiting_process::file() + ".list";
        std::filesystem::remove(list);
        HPX_TEST_THROW(end_listed(list, 10s), std::runtime_error);    // no file

        waiting_process const first, second, other;

        // without a list, nobody ends a process that is added
        HPX_TEST(!add_to_list(list, {.identity = other.identity}));
        HPX_TEST(!std::filesystem::exists(list));

        create_list(list);
        HPX_TEST(add_to_list(list, {.identity = first.identity}));
        create_list(list);    // keeps what is there
        HPX_TEST(add_to_list(list, {.identity = second.identity}));

        // its pid belongs to another process now
        process_identity ended = other.identity;
        --ended.start_time;
        HPX_TEST(add_to_list(list, {.identity = ended}));

        // nobody else can read or write it
        HPX_TEST(std::filesystem::status(list).permissions() ==
            (std::filesystem::perms::owner_read |
                std::filesystem::perms::owner_write));

        std::ofstream(list, std::ios::app)
            << other.identity.pid << ' ' << other.identity.start_time;

        HPX_TEST_EQ(end_listed(list, 10s), std::size_t(1));
        HPX_TEST(first.was_killed());
        HPX_TEST(second.was_killed());
        HPX_TEST(other.runs());

        // A process on another host, with options that contain spaces and
        // quotes: ssh gets them as they are, and fails here. So the process may
        // still run.
        std::filesystem::remove(list);
        create_list(list);
        HPX_TEST(add_to_list(list,
            {.identity = other.identity,
                .host = "host.invalid",
                .ssh_options = {"-o", "BatchMode=yes", "-o",
                    R"(ProxyCommand=sh -c "exit 1")"}}));
        HPX_TEST_EQ(end_listed(list, 10s), std::size_t(1));
        HPX_TEST(other.runs());
        other.end();

        std::filesystem::remove(list);
        HPX_TEST_THROW(create_list("/none/list"), std::runtime_error);

        // a directory can't be written
        HPX_TEST_THROW(add_to_list("/", {}), std::runtime_error);
    }
}    // namespace

int hpx_main()
{
    test_ends();
    test_look();
    test_other_process();
    test_still_runs();
    test_no_answer();
    test_is_file();
    test_list();
    return hpx::finalize();
}

int main(int argc, char* argv[])
{
    if (argc == 5 && std::string_view(argv[1]) == "--wait")
        wait_here(argv[2], argv[3], std::string_view(argv[4]) == "ends");

    HPX_TEST_EQ(hpx::init(argc, argv), 0);
    return hpx::util::report_errors();
}
