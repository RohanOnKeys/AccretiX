//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "model/held_device.hpp"

#include <hpx/modules/actions_base.hpp>
#include <hpx/modules/async_distributed.hpp>
#include <hpx/modules/errors.hpp>
#include <hpx/modules/format.hpp>
#include <hpx/modules/futures.hpp>
#include <hpx/modules/process_local.hpp>
#include <hpx/modules/threading.hpp>

#include "agents/process_end.hpp"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <stdlib.h>
#include <unistd.h>

namespace agents::detail {

    namespace {

        // Writes a new file, whatever others put there under its name: they
        // may write to the directory as well. Returns whether that worked.
        bool write_new_file(std::string const& path, std::string_view rest)
        {
            std::filesystem::remove(path);
            int const file = ::open(path.c_str(),
                O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
            if (file < 0)
                return false;
            while (!rest.empty())
            {
                ssize_t const written = ::write(file, rest.data(), rest.size());
                if (written < 0 && errno == EINTR)
                    continue;
                if (written <= 0)
                    break;
                rest.remove_prefix(static_cast<std::size_t>(written));
            }
            return ::close(file) == 0 && rest.empty();
        }

        // Whoever sees the file sees all of it
        void write_file(std::string const& path, std::string const& content)
        {
            std::string const part = path + ".part";
            if (!write_new_file(part, content))
            {
                HPX_THROW_EXCEPTION(hpx::error::filesystem_error,
                    "agents::use_device_queue", "can't write {}", part);
            }
            std::filesystem::rename(part, path);
        }
    }    // namespace

    std::string given_back_file(std::string const& file)
    {
        return file + ".given-back";
    }

    void use_device_queue(device_queue const& queue)
    {
        // Only counts, it publishes nothing
        static std::atomic<bool> used{false};
        if (used.exchange(true, std::memory_order_relaxed))
        {
            HPX_THROW_EXCEPTION(hpx::error::invalid_status,
                "agents::use_device_queue",
                "this process has had a queue of the device already");
        }

        // The engine splits its options at the commas
        if (queue.file.empty() || queue.file.find(',') != std::string::npos)
        {
            HPX_THROW_EXCEPTION(hpx::error::bad_parameter,
                "agents::use_device_queue",
                "'{}' can't be the name of the queue's file", queue.file);
        }

        // The engine renames the file when it takes the queue, so that nobody
        // uses it twice. One that takes it over looks for the other name, and
        // refuses if one of these is there.
        std::string const given_back = given_back_file(queue.file);
        std::filesystem::remove(queue.file);
        std::filesystem::remove(given_back);
        write_file(queue.take_over ? queue.file + ".used" : queue.file,
            queue.handover);

        std::string options = hpx::util::format("handover={},handover-out={}{}",
            queue.file, given_back, queue.take_over ? ",take-over=yes" : "");
        constexpr char const* variable = "GGML_TENSIX_CHIP_OPTIONS";
        if (char const* const others = std::getenv(variable);
            others != nullptr && *others != '\0')
        {
            options = hpx::util::format("{},{}", options, others);
        }
        ::setenv(variable, options.c_str(), 1);
    }
}    // namespace agents::detail

HPX_PLAIN_ACTION(
    agents::detail::use_device_queue, agents_use_device_queue_action)

namespace agents {

    namespace {

        // How long a script on the model's host may take, and how often it is
        // tried: the host may be slow to answer
        constexpr std::chrono::seconds script_timeout{20};
        constexpr int script_tries = 3;

        // $1 is the directory
        constexpr char const* check_script =
            R"sh([ -d "$1" ] && [ -w "$1" ] && [ -x "$1" ] && exit 40; )sh"
            "exit 41";

        // $1 is the file, $2 its directory
        constexpr char const* fetch_script =
            R"sh([ -d "$2" ] || exit 42; [ -e "$1" ] || exit 41; )sh"
            R"sh(cat -- "$1" || exit 42; exit 40)sh";
        constexpr int script_yes = 40;
        constexpr int script_no = 41;

        // Returns the exit code of the script on the model's host, one of the
        // two above if that has answered
        std::optional<int> ask_host(held_device_options const& options,
            char const* script, std::vector<std::string> const& arguments,
            std::string const& output_file)
        {
            std::optional<int> code;
            for (int i = 0;
                i != script_tries && code != script_yes && code != script_no;
                ++i)
            {
                code = detail::run_script_on(
                    hpx::process::initializers::on_host(
                        options.host, hpx::process::ssh(options.ssh_options)),
                    script, arguments, script_timeout, output_file);
            }
            return code;
        }

        // A model that can't write its files would leave the device open for
        // nothing. The holder's directory is created here, so this is about
        // the other host.
        held_device_options check_directory(held_device_options options)
        {
            if (options.host.empty())
                return options;

            std::string const directory =
                std::filesystem::absolute(options.holder.directory).string();
            std::optional<int> const code =
                ask_host(options, check_script, {directory}, "/dev/null");
            if (code != script_yes)
            {
                HPX_THROW_EXCEPTION(hpx::error::bad_parameter,
                    "agents::held_device::held_device",
                    "the directory {} for the device's queue {} {}", directory,
                    code == script_no ? "isn't there or can't be written on" :
                                        "can't be checked on",
                    options.host);
            }
            return options;
        }

        std::string read_file(std::string const& path)
        {
            std::ifstream file(path, std::ios::binary);
            return std::string(std::istreambuf_iterator<char>(file), {});
        }
    }    // namespace

    held_device::held_device(
        held_device_options options, started_localities const& started)
      : options_(check_directory(std::move(options)))
      , started_(started)
      , power_(options_.power_of.empty() ? power_reader() :
                                           power_reader(options_.power_of))
      , holder_(options_.holder)
    {
        power_.start();
    }

    // The holder may close the device once nobody asks it any more
    held_device::~held_device()
    {
        power_.stop();
    }

    // What the engine wrote when it gave the queue back. Nothing if it didn't,
    // or if its host doesn't tell: then the queue counts as not given back.
    // The holder and the next engine look at the device themselves, so that
    // is never wrong, but the device may stay open.
    std::optional<std::string> held_device::fetch(std::string const& file) const
    {
        std::string const given_back = detail::given_back_file(file);
        if (options_.host.empty())
        {
            if (!std::filesystem::exists(given_back))
                return {};
            return read_file(given_back);
        }

        // in the holder's directory, where nobody else can write
        std::string const local = holder_.directory() + "/fetched";
        std::optional<int> const code = ask_host(options_, fetch_script,
            {given_back,
                std::filesystem::path(given_back).parent_path().string()},
            local);
        if (code == script_yes)
            return read_file(local);
        if (code != script_no)
        {
            std::fprintf(stderr,
                "%s doesn't tell whether the last model gave the device's "
                "queue back\n",
                options_.host.c_str());
        }
        return {};
    }

    // The caller holds mtx_
    void held_device::take_back()
    {
        if (!used_by_)
            return;

        // Until then it may still write to the device
        std::optional<std::chrono::milliseconds> const ended_for =
            started_.end_process(used_by_->where);
        if (!ended_for)
        {
            HPX_THROW_EXCEPTION(hpx::error::invalid_status,
                "agents::held_device::take_back",
                "the last model's process may still run and use the device");
        }

        // Whatever the holder says to it, the lease has ended then
        std::optional<std::string> const handover = fetch(used_by_->file);
        user const last = *std::exchange(used_by_, std::nullopt);
        if (handover)
            holder_.returned(last.lease, *handover);
        else
        {
            holder_.ended(last.lease);

            // Single writes of the lost process may still be on their way to
            // the device: nobody else gets it before they must have arrived
            constexpr std::chrono::milliseconds writes_arrive{5000};
            if (*ended_for < writes_arrive)
                hpx::this_thread::sleep_for(writes_arrive - *ended_for);
        }
    }

    device_queue held_device::next_queue(hpx::id_type const& where)
    {
        std::lock_guard<hpx::mutex> l(mtx_);
        power_.stop();
        take_back();

        device_lease lease = holder_.lease();
        device_queue result{.file = hpx::util::format("{}-{}.queue",
                                holder_.directory(), lease.session),
            .handover = lease.handover,
            .take_over = lease.take_over};
        std::printf("the model gets the device's queue%s\n",
            result.take_over ? ", which it takes over from a lost one" : "");
        std::fflush(stdout);
        used_by_ = user{
            .where = where, .lease = std::move(lease), .file = result.file};
        power_.start();
        return result;
    }

    model_maker held_device::with_queue(model_maker make)
    {
        return [this, make = std::move(make)](hpx::id_type const& where) {
            // shared, as when_any() takes other futures over
            hpx::shared_future<void> const ready =
                hpx::async<agents_use_device_queue_action>(
                    where, next_queue(where));

            // The call to a locality that is lost may never complete
            hpx::shared_future<hpx::id_type> const gone =
                started_.when_gone(where);
            hpx::when_any(gone, ready).wait();

            // The model is one that couldn't be created then, which is not
            // the same as an exception here: if its locality was lost, there
            // will be another one (see kept_model)
            std::exception_ptr failed;
            if (!ready.is_ready())
            {
                failed = std::make_exception_ptr(std::runtime_error(
                    "the model's locality was lost before it got the queue"));
            }
            else if (ready.has_exception())
            {
                failed = ready.get_exception_ptr();
            }
            if (failed)
                return model(
                    hpx::make_exceptional_future<hpx::id_type>(failed));
            return make(where);
        };
    }

    bool held_device::close()
    {
        std::string why;
        try
        {
            std::lock_guard<hpx::mutex> l(mtx_);
            power_.stop();

            // The engine gives the queue back when its process exits
            if (used_by_)
                started_.leave(used_by_->where).get();
            take_back();
            holder_.close();
            std::printf("the device is closed\n");
            return true;
        }
        catch (std::exception const& e)
        {
            why = e.what();
        }

        std::fprintf(stderr, "the device wasn't closed: %s\n", why.c_str());
        if (holder_.runs())
        {
            std::fprintf(stderr,
                "Its holder still runs, don't kill it. It ends without closing "
                "the device once there is a file %s/give-up. Before anything "
                "else opens the device, that has to finish what it does.\n",
                holder_.directory().c_str());
        }
        else
        {
            std::fprintf(stderr,
                "Its holder has ended. Look at %s.log before anything else "
                "opens the device.\n",
                holder_.directory().c_str());
        }
        return false;
    }
}    // namespace agents
