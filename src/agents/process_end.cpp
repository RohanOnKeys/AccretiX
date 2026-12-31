//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/functional.hpp>
#include <hpx/future.hpp>
#include <hpx/modules/errors.hpp>
#include <hpx/modules/process_local.hpp>
#include <hpx/modules/threading.hpp>

#include "agents/process_end.hpp"

#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace agents::detail {

    namespace {

        // The answers of the script, which are its exit codes: none that the
        // shell, ssh (255) or a signal causes
        constexpr int script_ended = 40;
        constexpr int script_running = 41;

        // Runs on the machine of the process. Its arguments: the pid, the start
        // time, the boot id, the namespaces, how many seconds the process may
        // take to end, and "kill", or "look" to leave it alone. Its exit code
        // is the answer, see above. Another one: it can't tell, for instance as
        // this isn't the machine or the container of the process.
        //
        // The fields of /proc/<pid>/stat are counted from behind the program's
        // name, which may contain spaces: the state is the first, the number of
        // threads the 18th, the start time the 20th. A process whose first
        // thread has ended is a zombie (Z), but it has ended only once it has
        // no other threads. The script kills the process only while it finds
        // the right start time there, right after it has looked: a shell can't
        // do both in one step, but the pid would have to be given to another
        // process in between, after all other pids. A process that can't be
        // seen in /proc may be hidden: it has ended only if there is nothing to
        // send a signal to.
        //
        // One line, as some login shells (csh) don't take more
        constexpr char const* end_script =
            "set -f; "
            "pid=$1; start=$2; boot=$3; spaces=$4; seconds=$5; what=$6; "
            // whether /proc shows the processes as this shell numbers them
            "set -- $(/bin/sh -c 'echo $$; exec readlink /proc/self'); "
            R"sh([ $# -eq 2 ] && [ "$1" = "$2" ] || exit 42; )sh"
            R"sh([ "$(cat /proc/sys/kernel/random/boot_id)" = "$boot" ] || )sh"
            "exit 42; "
            R"sh([ "$(readlink /proc/self/ns/pid),)sh"
            R"sh($(readlink /proc/self/ns/time)" = "$spaces" ] || exit 42; )sh"
            "look() { "
            R"sh(if [ ! -d "/proc/$pid" ]; then )sh"
            R"sh(if kill -0 "$pid" 2>/dev/null; then state=unclear; )sh"
            "else state=ended; fi; return; fi; "
            R"sh(stat=$(cat "/proc/$pid/stat" 2>/dev/null); )sh"
            "set -- ${stat##*) }; "
            "if [ $# -lt 20 ]; then state=unclear; "
            R"sh(elif [ "${20}" != "$start" ]; then state=ended; )sh"
            R"sh(elif [ "$1 ${18}" = "Z 1" ]; then state=ended; )sh"
            "else state=runs; fi; }; "
            "now=$(date +%s) || exit 42; end=$((now + seconds)); "
            R"sh(while look; [ "$state $what" = "runs kill" ] && )sh"
            R"sh(kill -9 "$pid" 2>/dev/null; )sh"
            "[ $state != ended ]; do "
            "now=$(date +%s) || exit 42; "
            R"sh(if [ "$now" -ge "$end" ]; then )sh"
            "[ $state = runs ] && exit 41; exit 42; fi; "
            "sleep 0.1 2>/dev/null || sleep 1; "
            "done; exit 40";

        // Waits until the process has ended, for the given time at most. This
        // looks for its end from time to time, instead of waiting on one of
        // HPX's IO threads (hpx::run_as_os_thread, which the process component
        // uses as well): such a wait can be stuck behind another one that
        // doesn't end, for instance the MCP server's.
        std::optional<int> wait_for_exit(
            hpx::process::process_handle const& process,
            std::chrono::seconds const timeout)
        {
            auto const deadline = std::chrono::steady_clock::now() + timeout;
            std::optional<int> code;
            while (!(code = hpx::process::wait_for_exit_for(
                         process, std::chrono::milliseconds(0))) &&
                std::chrono::steady_clock::now() < deadline)
            {
                hpx::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            return code;
        }

        // Returns the exit code, empty if the script doesn't end in time. how:
        // further initializers, for instance an on_host for another host
        template <typename... How>
        std::optional<int> run_script(char const* text,
            std::vector<std::string> const& arguments,
            std::chrono::seconds const timeout, How const&... how)
        {
            namespace process = hpx::process;

            std::vector<std::string> all = {
                "/bin/sh", "-c", text, "accretix-script"};
            all.insert(all.end(), arguments.begin(), arguments.end());
            process::process_handle const script =
                process::execute(process::initializers::run_exe("/bin/sh"),
                    process::initializers::set_args(all),
                    process::initializers::inherit_env(), how...,
                    process::initializers::throw_on_error());

            std::optional<int> const code = wait_for_exit(script, timeout);
            if (!code)
            {
                // The host doesn't answer: ends what runs on this machine
                hpx::error_code ec(hpx::throwmode::lightweight);
                process::terminate(script, ec);
                wait_for_exit(script, std::chrono::seconds(1));
            }
            return code;
        }

        // to_end: how long the process may take to end
        template <typename... Where>
        process_end run_end_script(process_identity const& which,
            char const* const what, std::chrono::seconds const to_end,
            std::chrono::seconds const timeout, Where const&... where)
        {
            if (which.pid <= 0)
                return process_end::unknown;    // see this_process()

            std::optional<int> const code = run_script(end_script,
                {std::to_string(which.pid), std::to_string(which.start_time),
                    which.boot, which.namespaces,
                    std::to_string(to_end.count()), what},
                timeout, where...);
            return code == script_ended ? process_end::ended :
                code == script_running  ? process_end::running :
                                          process_end::unknown;
        }

        std::string read_file(char const* path)
        {
            std::ifstream file(path);
            std::string content;
            std::getline(file, content);
            return content;
        }

        // empty if there is no such link
        std::string read_link(char const* path)
        {
            std::error_code ec;
            return std::filesystem::read_symlink(path, ec).string();
        }

        // One line for each process: its identity, the host, the number of
        // options and the options. The host and the options are quoted, as
        // they may be empty or contain spaces.
        std::string to_line(listed_process const& process)
        {
            process_identity const& id = process.identity;
            std::ostringstream line;
            line << id.pid << ' ' << id.start_time << ' ' << id.boot << ' '
                 << id.namespaces << ' ' << std::quoted(process.host) << ' '
                 << process.ssh_options.size();
            for (std::string const& option : process.ssh_options)
                line << ' ' << std::quoted(option);
            line << '\n';
            return line.str();
        }

        // Empty for a line that isn't complete: the instance may have been
        // killed while it wrote the last one
        std::optional<listed_process> from_line(std::string const& text)
        {
            listed_process result;
            process_identity& id = result.identity;
            std::size_t options = 0;
            std::istringstream line(text);
            line >> id.pid >> id.start_time >> id.boot >> id.namespaces >>
                std::quoted(result.host) >> options;
            for (std::size_t i = 0; line && i != options; ++i)
                line >> std::quoted(result.ssh_options.emplace_back());
            if (!line)
                return std::nullopt;
            return result;
        }

        // Whether the process has ended for certain
        bool end_one(
            listed_process const& process, std::chrono::seconds const timeout)
        {
            process_end result = process_end::unknown;
            try
            {
                result = process.host.empty() ?
                    end_process(process.identity, timeout) :
                    end_process(
                        hpx::process::initializers::on_host(process.host,
                            hpx::process::ssh(process.ssh_options)),
                        process.identity, timeout);
            }
            catch (std::exception const& e)
            {
                std::fprintf(stderr, "ending a process failed: %s\n", e.what());
            }
            if (result != process_end::ended)
            {
                std::fprintf(stderr, "process %d on %s %s\n",
                    static_cast<int>(process.identity.pid),
                    process.host.empty() ? "this machine" :
                                           process.host.c_str(),
                    result == process_end::running ? "still runs" :
                                                     "may still run");
            }
            return result == process_end::ended;
        }
    }    // namespace

    process_identity this_process()
    {
        process_identity result;
        result.boot = read_file("/proc/sys/kernel/random/boot_id");
        result.namespaces = read_link("/proc/self/ns/pid") + ',' +
            read_link("/proc/self/ns/time");

        // See end_script for the fields
        std::string const stat = read_file("/proc/self/stat");
        std::size_t const name_end = stat.rfind(") ");
        if (name_end != std::string::npos)
        {
            std::istringstream fields(stat.substr(name_end + 2));
            std::vector<std::string> const values(
                std::istream_iterator<std::string>(fields), {});
            if (values.size() >= 20)
                result.start_time = std::stoull(values[19]);
        }

        // /proc may be that of another pid namespace
        if (!result.boot.empty() && result.start_time != 0 &&
            read_link("/proc/self") == std::to_string(::getpid()))
            result.pid = ::getpid();
        return result;
    }

    process_end end_process(
        process_identity const& which, std::chrono::seconds const timeout)
    {
        return run_end_script(which, "kill", timeout / 2, timeout);
    }

    process_end end_process(hpx::process::initializers::on_host_ const& on,
        process_identity const& which, std::chrono::seconds const timeout)
    {
        return run_end_script(which, "kill", timeout / 2, timeout, on);
    }

    process_end look_at_process(
        process_identity const& which, std::chrono::seconds const timeout)
    {
        return run_end_script(which, "look", std::chrono::seconds(0), timeout);
    }

    process_end look_at_process(hpx::process::initializers::on_host_ const& on,
        process_identity const& which, std::chrono::seconds const timeout)
    {
        return run_end_script(
            which, "look", std::chrono::seconds(0), timeout, on);
    }

    std::optional<int> run_script_on(
        hpx::process::initializers::on_host_ const& on, char const* script,
        std::vector<std::string> const& arguments,
        std::chrono::seconds const timeout, std::string const& output_file)
    {
        // closes the file at its end
        hpx::iostream::file_descriptor_sink const output(output_file);
        return run_script(script, arguments, timeout, on,
            hpx::process::initializers::bind_stdout(output));
    }

    void create_list(std::string const& file)
    {
        int const list =
            ::open(file.c_str(), O_WRONLY | O_CREAT | O_CLOEXEC, 0600);
        if (list == -1)
            throw std::runtime_error("can't create " + file);
        ::close(list);
    }

    bool is_file(int const open_file, std::string const& name)
    {
        struct ::stat opened = {};
        struct ::stat named = {};
        return ::fstat(open_file, &opened) == 0 &&
            ::stat(name.c_str(), &named) == 0 &&
            opened.st_dev == named.st_dev && opened.st_ino == named.st_ino;
    }

    bool add_to_list(std::string const& file, listed_process const& process)
    {
        int const list = ::open(file.c_str(), O_WRONLY | O_APPEND | O_CLOEXEC);
        if (list == -1)
        {
            if (errno == ENOENT)
                return false;
            throw std::runtime_error("can't open " + file);
        }

        // at once, so that no other line gets in between
        std::string const line = to_line(process);
        ssize_t const written = ::write(list, line.data(), line.size());

        // Looked at after the line is there: a list that is renamed later is
        // read with it
        bool const in_use = is_file(list, file);
        ::close(list);

        if (in_use && written != static_cast<ssize_t>(line.size()))
            throw std::runtime_error("can't write " + file);
        return in_use;
    }

    std::size_t end_listed(
        std::string const& file, std::chrono::seconds const timeout)
    {
        std::size_t left = 0;
        std::vector<hpx::future<bool>> ended;
        std::ifstream list(file);
        if (!list)
            throw std::runtime_error("can't read " + file);
        for (std::string line; std::getline(list, line);)
        {
            if (std::optional<listed_process> process = from_line(line))
            {
                ended.push_back(hpx::async(hpx::annotated_function(
                    [process = std::move(*process), timeout] {
                        return end_one(process, timeout);
                    },
                    "end listed process")));
            }
            else
            {
                std::fprintf(stderr,
                    "%s has a line that isn't complete, a process may still "
                    "run\n",
                    file.c_str());
                ++left;
            }
        }

        for (hpx::future<bool>& f : ended)
            left += f.get() ? 0 : 1;
        return left;
    }
}    // namespace agents::detail
