//  Copyright (c) 2026-2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/modules/errors.hpp>
#include <hpx/modules/format.hpp>
#include <hpx/modules/process_local.hpp>
#include <hpx/modules/threading.hpp>

#include "model/device_holder.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <pthread.h>
#include <stdlib.h>
#include <unistd.h>

// The program's environment, which has no declaration in a header
extern char** environ;

namespace agents {

    namespace {

        namespace process = hpx::process;
        using clock = std::chrono::steady_clock;

        // the version of the questions and answers that this knows
        constexpr std::string_view format_version = "1";

        // marks the card as in use, for all programs on its machine
        constexpr char const* in_use_file = "/var/tmp/hand_over_card.in-use";

        constexpr std::chrono::milliseconds look_every(5);
        constexpr std::chrono::minutes report_every(2);

        [[noreturn]] void fail(std::string const& what)
        {
            HPX_THROW_EXCEPTION(hpx::error::invalid_status,
                "agents::device_holder", "the card's holder: {}", what);
        }

        // The holder may still answer later
        struct no_answer : std::runtime_error
        {
            no_answer()
              : std::runtime_error("the card's holder doesn't answer in time")
            {
            }
        };

        // Closes a file descriptor
        class descriptor
        {
        public:
            explicit descriptor(int const fd) noexcept
              : fd_(fd)
            {
            }
            descriptor(descriptor const&) = delete;
            descriptor& operator=(descriptor const&) = delete;
            ~descriptor()
            {
                ::close(fd_);
            }

            int get() const noexcept
            {
                return fd_;
            }

        private:
            int fd_;
        };

        // Takes the first word and the space behind it off the text
        std::string_view next_word(std::string_view& text)
        {
            std::size_t const end = text.find(' ');
            std::string_view const word = text.substr(0, end);
            text = end == std::string_view::npos ? std::string_view() :
                                                   text.substr(end + 1);
            return word;
        }

        std::optional<std::uint64_t> number(std::string_view const text)
        {
            std::uint64_t n = 0;
            char const* const last = text.data() + text.size();
            auto const [end, error] = std::from_chars(text.data(), last, n);
            if (error != std::errc() || end != last)
                return {};
            return n;
        }

        // Writes the line as a whole. If the holder has ended, write() would
        // end this program with SIGPIPE: the signal is blocked meanwhile, and
        // taken back. Doesn't suspend, the mask belongs to the OS thread.
        bool write_line(int const fd, std::string const& line)
        {
            sigset_t pipe_signal;
            sigset_t before;
            sigset_t pending;
            ::sigemptyset(&pipe_signal);
            ::sigaddset(&pipe_signal, SIGPIPE);
            ::sigpending(&pending);
            bool const was_pending = ::sigismember(&pending, SIGPIPE) == 1;
            ::pthread_sigmask(SIG_BLOCK, &pipe_signal, &before);

            ssize_t written = 0;
            do
            {
                written = ::write(fd, line.data(), line.size());
            } while (written < 0 && errno == EINTR);

            if (written < 0 && errno == EPIPE && !was_pending)
            {
                timespec const no_wait{};
                while (::sigtimedwait(&pipe_signal, nullptr, &no_wait) < 0 &&
                    errno == EINTR)
                    ;
            }
            ::pthread_sigmask(SIG_SETMASK, &before, nullptr);

            // shorter than PIPE_BUF: written as a whole or not at all
            return written == static_cast<ssize_t>(line.size());
        }

        // What a holder from before tt-metal#5 says to the question for weights
        constexpr std::string_view unknown_question = "unknown question";

        // Whether the holder's refusal to write weights leaves the device as it
        // should be: it has written nothing, or all of that has arrived.
        // Everything it says in these cases is here, so that a reason that
        // isn't known counts as one where writes may still be on their way.
        bool nothing_under_way(std::string_view const why)
        {
            constexpr std::array<std::string_view, 10> known = {
                "the queue has been used", "too slow, wrote only",
                "the list of the weights", "a file can't be read", "can't open",
                "the device's memory isn't known", "the command queue is in no",
                "a DRAM with offsets", "this lease", unknown_question};
            // "; and" is followed by why it isn't known what has arrived
            if (why.find("; and ") != std::string_view::npos)
                return false;
            return why.ends_with(" is no regular file") ||    // after its path
                std::ranges::any_of(known, [why](std::string_view const k) {
                    return why.starts_with(k);
                });
        }

        // The format is described in tt-metal, in tools/hold_card of the fork
        // (weights_list.hpp)
        std::string weights_list(std::string const& session,
            std::string const& file, device_weights const& weights)
        {
            std::string list =
                hpx::util::format("weights 1 {}\nfree {} {}\nfile {}\n",
                    session, weights.free_begin, weights.free_end, file);
            for (device_weights::tensor const& t : weights.tensors)
            {
                list += hpx::util::format(
                    "{} {} {}", t.offset, t.page_size, t.pages);
                for (std::uint32_t bank = 0; bank != weights.banks; ++bank)
                    list += hpx::util::format(" {}", t.address);
                list += '\n';
            }
            return list + "end\n";
        }

        std::string read_all(std::string const& path)
        {
            std::ifstream file(path, std::ios::binary);
            std::string content(std::istreambuf_iterator<char>(file), {});
            if (!file.good() && !file.eof())
                fail("can't read " + path);
            if (content.empty())
                fail(path + " is empty or missing");
            return content;
        }

        // A new directory in the given one
        std::string new_directory(std::string const& parent)
        {
            std::string path =
                (std::filesystem::absolute(parent) / "holder-XXXXXX").string();
            if (::mkdtemp(path.data()) == nullptr)
            {
                fail(hpx::util::format("can't create a directory in {}: {}",
                    parent, std::generic_category().message(errno)));
            }
            return path;
        }

        // Runs in the holder's process before its program. That may outlive
        // this one: it gets a session of its own, so that nothing sent to this
        // program's terminal or process group reaches it, and none of the open
        // files, among them the sockets of HPX, whose port the next AccretiX
        // needs. Only calls what is allowed after a fork.
        void detach_holder()
        {
            ::setsid();
            int const files =
                static_cast<int>((std::min) (::sysconf(_SC_OPEN_MAX), 65536L));
            for (int fd = 3; fd < files; ++fd)
                ::fcntl(fd, F_SETFD, FD_CLOEXEC);
        }

        // tt-metal would make the holder a part of an MPI job if it found
        // these variables of the job that this program may belong to
        std::vector<std::string> holder_environment()
        {
            std::vector<std::string> result;
            for (char** e = environ; *e != nullptr; ++e)
                result.emplace_back(*e);
            std::erase_if(result, [](std::string const& e) {
                return e.starts_with("OMPI_COMM_WORLD_SIZE=") ||
                    e.starts_with("PMIX_RANK=");
            });
            return result;
        }
    }    // namespace

    // The holder's process, with the pipes of its input and output. Both are
    // closed when a program is executed, so no other child keeps them open.
    struct device_holder::connection
    {
        connection(std::unique_ptr<descriptor> to,
            std::unique_ptr<descriptor> from,
            process::process_handle const& holder)
          : questions(std::move(to))
          , answers(std::move(from))
          , child(holder)
        {
        }

        // The exit code of the holder, empty if it doesn't end in time
        std::optional<int> wait_for_end(std::chrono::seconds const limit)
        {
            // it can be asked for only once
            auto const deadline = clock::now() + limit;
            while (!code &&
                !(code = process::wait_for_exit_for(
                      child, std::chrono::milliseconds(0))) &&
                clock::now() < deadline)
            {
                hpx::this_thread::sleep_for(look_every);
            }
            return code;
        }

        // The holder has closed its output: what that means for the card
        std::string end_without_answer()
        {
            if (!wait_for_end(std::chrono::seconds(5)))
                return "gives no answers any more, but still runs";
            if (*code == 0)
                return "has ended, and has closed the device";
            if (*code == 1)
            {
                return hpx::util::format(
                    "has ended with exit code 1: if {} exists, nobody knows "
                    "the state of the card",
                    in_use_file);
            }
            return hpx::util::format("has ended with {}: it has left the "
                                     "device open, don't start another one",
                *code);
        }

        // Returns the next line. Throws no_answer if none comes in time.
        std::string read_line(std::chrono::seconds const limit)
        {
            auto const deadline = clock::now() + limit;
            while (true)
            {
                std::size_t const end = received.find('\n');
                if (end != std::string::npos)
                {
                    std::string line = received.substr(0, end);
                    received.erase(0, end + 1);
                    return line;
                }

                // Doesn't wait in read_pipe, that would block a worker thread
                char buffer[4096];
                std::optional<std::size_t> const size =
                    process::read_pipe(answers->get(), buffer, sizeof(buffer),
                        std::chrono::milliseconds(0));
                if (size && *size == 0)
                    fail(end_without_answer());
                if (size)
                {
                    received.append(buffer, *size);
                    continue;
                }
                if (clock::now() >= deadline)
                    throw no_answer();
                hpx::this_thread::sleep_for(look_every);
            }
        }

        std::unique_ptr<descriptor> questions;
        std::unique_ptr<descriptor> answers;
        process::process_handle child;
        std::string received;       // not yet a whole line
        std::optional<int> code;    // once it has ended: its exit code
    };

    device_holder::device_holder(device_holder_options const& options)
      : answer_timeout_(options.answer_timeout)
    {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(options.program, ec) ||
            ::access(options.program.c_str(), X_OK) != 0)
        {
            fail(options.program + " isn't a program on this machine");
        }
        std::string const program =
            std::filesystem::absolute(options.program).string();
        directory_ = new_directory(options.directory);

        // Beside the directory, which has to be empty for the holder
        std::string const log_path = directory_ + ".log";
        int const log_file = ::open(log_path.c_str(),
            O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
        if (log_file < 0)
            fail("can't write " + log_path);
        descriptor const log(log_file);

        process::pipe const to_holder = process::create_pipe();
        auto input = std::make_unique<descriptor>(to_holder.source);
        auto questions = std::make_unique<descriptor>(to_holder.sink);
        process::pipe const from_holder = process::create_pipe();
        auto output = std::make_unique<descriptor>(from_holder.sink);
        auto answers = std::make_unique<descriptor>(from_holder.source);

        namespace init = process::initializers;
        using source = hpx::iostream::file_descriptor_source;
        using sink = hpx::iostream::file_descriptor_sink;
        constexpr auto keep =
            hpx::iostream::file_descriptor::flags::never_close_handle;
        std::vector<std::string> const arguments = {program, directory_};
        process::process_handle const child =
            process::execute(init::run_exe(program), init::set_args(arguments),
                init::set_env(holder_environment()),
                init::bind_stdin(source(input->get(), keep)),
                init::bind_stdout(sink(output->get(), keep)),
                init::bind_stderr(sink(log.get(), keep)),
                init::on_exec_setup([](auto&) { detach_holder(); }),
                init::throw_on_error());
        connection_ = std::make_unique<connection>(
            std::move(questions), std::move(answers), child);

        // The holder has its own copies. With these open, nobody would see
        // that it has ended and closed them.
        input.reset();
        output.reset();

        // Opening the device may take long, and must not be interrupted
        auto const begin = clock::now();
        while (true)
        {
            try
            {
                std::string const first =
                    answer(std::chrono::seconds(report_every));
                (void) first;
                return;
            }
            catch (no_answer const&)
            {
            }
            std::fprintf(stderr,
                "the card's holder is still opening the device after %.0f s "
                "(%s)\n",
                std::chrono::duration<double>(clock::now() - begin).count(),
                log_path.c_str());
        }
    }

    device_holder::~device_holder() = default;

    bool device_holder::runs() const
    {
        return !connection_->wait_for_end(std::chrono::seconds(0));
    }

    // Waits for the answer to the open question, takes over what it changes,
    // and returns what follows the number. Throws no_answer after the limit:
    // the question stays open. Throws as well if the holder refuses.
    std::string device_holder::answer(std::chrono::seconds const limit)
    {
        std::string const line = connection_->read_line(limit);
        std::string_view rest = line;
        std::optional<std::uint64_t> const n = number(next_word(rest));
        if (n != asked_)
            fail("an answer that doesn't fit the question: " + line);

        question const what = std::exchange(open_, question::none);
        std::string const text(rest);
        std::string_view const first = next_word(rest);
        if (what == question::start)
        {
            if (first != "ready")
                fail(text);
            if (next_word(rest) != format_version || rest.empty())
                fail("speaks another version: " + line);
            session_ = rest;
            return text;
        }
        if (first == "no" && what == question::weights &&
            !nothing_under_way(rest))
        {
            unusable_ = hpx::util::format(
                "nobody knows whether writes to the device are still under "
                "way, look at it before anything else uses it: {}",
                rest);
            fail(unusable_);
        }
        if (first == "no" && what == question::weights)
            return std::string(rest);
        if (first == "no")
            fail("refuses: " + std::string(rest));

        switch (what)
        {
        case question::promise:
        {
            std::optional<std::uint64_t> const l = number(next_word(rest));
            if (first != "yes" || !l || *l == 0)
                fail("an unknown answer: " + line);
            unused_ = *l;    // until lease() has returned it
            break;
        }
        case question::hand_over:
            if (first != "ready" || rest.empty())
                fail("an unknown answer: " + line);
            session_ = rest;
            break;
        case question::returned:
            if (text != "ok")
                fail("an unknown answer: " + line);
            session_.clear();
            break;
        case question::weights:
            if (text != "ok")
                fail("an unknown answer: " + line);
            return {};
        default:
            if (text != "ok")
                fail("an unknown answer: " + line);
        }
        return text;
    }

    // Reads the answer to a question that came too late for whoever asked it,
    // and ends a lease that nobody got
    void device_holder::settle()
    {
        if (open_ != question::none)
        {
            try
            {
                answer(answer_timeout_);
            }
            catch (no_answer const&)
            {
                throw;
            }
            catch (hpx::exception const& e)
            {
                // whoever asked has already failed
                std::fprintf(stderr, "a late answer: %s\n", e.what());
            }
        }
        if (unused_ != 0 && unusable_.empty())    // see end_lease
        {
            std::uint64_t const l = std::exchange(unused_, 0);
            ask(question::ended, hpx::util::format("ended {}", l));
        }
    }

    // The same for a lease that ends now. If the holder still doesn't answer,
    // the next question tells it of that end.
    void device_holder::settle_before_end(device_lease const& lease)
    {
        try
        {
            settle();
        }
        catch (no_answer const&)
        {
            unused_ = lease.number;
            throw;
        }
    }

    std::string device_holder::ask(question const what, std::string const& text)
    {
        if (!write_line(connection_->questions->get(),
                hpx::util::format("{} {}\n", asked_ + 1, text)))
            fail(connection_->end_without_answer());
        ++asked_;
        open_ = what;
        return answer(answer_timeout_);
    }

    device_lease device_holder::lease()
    {
        std::lock_guard<hpx::mutex> l(mtx_);
        settle();
        if (!unusable_.empty())
            fail(unusable_);
        if (session_.empty())
            ask(question::hand_over, "hand-over");

        // "yes LEASE fresh|take-over PATH"
        std::string const text = ask(question::promise, "promise " + session_);
        std::string_view rest = text;
        next_word(rest);
        next_word(rest);
        std::string_view const how = next_word(rest);
        if (how != "fresh" && how != "take-over")
            fail("an unknown answer: " + text);

        device_lease result{.handover = read_all(std::string(rest)),
            .session = session_,
            .number = unused_,
            .take_over = how == "take-over"};
        unused_ = 0;
        return result;
    }

    std::string device_holder::write_weights(device_lease const& lease,
        std::string const& file, device_weights const& weights)
    {
        std::lock_guard<hpx::mutex> l(mtx_);
        bool const writes = std::exchange(writes_weights_, false);
        if (!writes)
            return "an earlier question for weights has failed";
        settle();

        std::string const path =
            hpx::util::format("{}/weights-{}", directory_, lease.number);
        std::ofstream list(path, std::ios::binary);
        list << weights_list(lease.session, file, weights);
        list.close();
        if (!list)
        {
            writes_weights_ = true;
            return "can't write " + path;
        }

        std::string why = ask(question::weights,
            hpx::util::format("weights {} {}", lease.number, path));
        writes_weights_ = !why.starts_with(unknown_question);
        return why;
    }

    bool device_holder::writes_weights() const
    {
        std::lock_guard<hpx::mutex> l(mtx_);
        return writes_weights_;
    }

    void device_holder::returned(
        device_lease const& lease, std::string const& handover)
    {
        std::lock_guard<hpx::mutex> l(mtx_);
        settle_before_end(lease);
        if (!unusable_.empty())
            return;    // see end_lease

        // The holder compares the file with the device
        std::string const path =
            hpx::util::format("{}/returned-{}", directory_, lease.number);
        {
            std::ofstream file(path, std::ios::binary);
            file.write(
                handover.data(), static_cast<std::streamsize>(handover.size()));
            if (!file.flush())
            {
                end_lease(lease);
                fail("can't write " + path);
            }
        }
        ask(question::returned,
            hpx::util::format("returned {} {}", lease.number, path));
    }

    void device_holder::ended(device_lease const& lease)
    {
        std::lock_guard<hpx::mutex> l(mtx_);
        settle_before_end(lease);
        end_lease(lease);
    }

    // The caller holds mtx_. If the device is unusable, the lease never ends:
    // the holder doesn't close the device then, also when this program has
    // ended, and no other program opens it.
    void device_holder::end_lease(device_lease const& lease)
    {
        if (!unusable_.empty())
            return;
        ask(question::ended, hpx::util::format("ended {}", lease.number));
    }

    void device_holder::close()
    {
        std::lock_guard<hpx::mutex> l(mtx_);
        settle();
        if (!unusable_.empty())
            fail(unusable_);
        ask(question::close, "close");

        // The next holder can open the device only after this one's end
        std::optional<int> const code =
            connection_->wait_for_end(answer_timeout_);
        if (!code)
            fail("has closed the device, but doesn't end");
        if (*code != 0)
            fail(hpx::util::format("ended with exit code {}", *code));
    }
}    // namespace agents
