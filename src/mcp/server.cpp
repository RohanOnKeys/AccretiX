//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The MCP server: lets programs that speak MCP (the Model Context Protocol)
// ask AccretiX's agents. The program that uses it starts it, and talks to it
// over its standard input and output:
//
//     accretix_mcp [options of accretix]
//
// It starts AccretiX (the program accretix next to it) with these options, and
// offers the tools of AccretiX's endpoint (endpoint.hpp) to its client. It is
// a program of its own without HPX, so that it is still there if AccretiX
// fails.
//
// Its standard output belongs to the protocol. AccretiX writes to the standard
// error instead.

#include "mcp/child_process.hpp"

#include <boost/asio.hpp>
#include <mcp/core/async.hpp>
#include <mcp/mcp.hpp>
#include <mcp/transport/http_client.hpp>
#include <mcp/transport/stdio.hpp>

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

    namespace asio = boost::asio;
    namespace fs = std::filesystem;

    // A new directory that only this user can read, removed at the end
    class private_directory
    {
    public:
        private_directory()
        {
            std::string name = fs::temp_directory_path() / "accretix-XXXXXX";
            if (::mkdtemp(name.data()) == nullptr)
                throw std::runtime_error("can't create a directory in " +
                    fs::temp_directory_path().string());
            path_ = name;
        }

        ~private_directory()
        {
            std::error_code ignored;
            fs::remove_all(path_, ignored);
        }

        private_directory(private_directory const&) = delete;
        private_directory& operator=(private_directory const&) = delete;

        fs::path const& path() const
        {
            return path_;
        }

    private:
        fs::path path_;
    };

    // 256 random bits as a text
    std::string make_token()
    {
        constexpr char digits[] = "0123456789abcdef";
        std::random_device random;
        std::uniform_int_distribution<int> digit(0, 15);
        std::string token(64, '0');
        std::ranges::generate(token, [&] { return digits[digit(random)]; });
        return token;
    }

    // Offers a tool of AccretiX to the client of this server. If AccretiX is
    // gone, the call has an error as its result, which a model can read.
    void pass_on(
        mcp::Server& server, mcp::Client& instance, mcp::Tool const& tool)
    {
        server.add_raw_tool(tool,
            [&instance, name = tool.name](
                nlohmann::json const& arguments) -> mcp::Task<nlohmann::json> {
                std::string error;
                try
                {
                    co_return co_await instance.call_tool(name, arguments);
                }
                catch (std::exception const& e)
                {
                    error = e.what();
                }
                co_return mcp::make_tool_error_result(
                    "AccretiX didn't answer: " + error);
            });
    }

    // The MCP server, with the AccretiX that it starts
    class bridge
    {
    public:
        explicit bridge(std::vector<std::string> const& options)
          : signals_(context_, SIGINT, SIGTERM, SIGCHLD)
          , instance_(command(options), "ACCRETIX_MCP_TOKEN=" + token_)
          , to_client_(mcp::StdioTransport::create_owning_stdout(
                context_.get_executor()))
        {
        }

        // Serves the client until it closes the standard input, or a signal
        // asks this program to end. Returns AccretiX's exit code.
        int run()
        {
            std::exception_ptr error;
            asio::co_spawn(context_, watch(), asio::detached);
            asio::co_spawn(context_, serve(), [&](std::exception_ptr const& e) {
                error = e;
                served_ = true;
                signals_.cancel();
                close_instance();
            });
            context_.run();

            // From here on, a signal ends this program at once. AccretiX ends
            // when its standard input is closed and its open questions are
            // answered, or it was asked to end already.
            signals_.clear();
            int const status = instance_.finish();
            if (status != 0)
                end_left_behind();
            if (error)
                std::rethrow_exception(error);
            return status;
        }

    private:
        std::vector<std::string> command(
            std::vector<std::string> const& options) const
        {
            std::vector<std::string> result{program_,
                "--serve-mcp=" + url_file_.string(),
                "--processes-file=" + processes_file_.string()};
            result.insert(result.end(), options.begin(), options.end());
            return result;
        }

        // AccretiX has failed. Ends the processes of the localities that it
        // has started, also those on other hosts: they notice the failure only
        // after a while, or never if they hang, and would be in the way of the
        // next instance. AccretiX does it, as it knows how. Only those that it
        // has listed: hold_card has to go on, as the card can hang if it is
        // killed, and so does bh-host-keeper, which looks like AccretiX.
        void end_left_behind()
        {
            std::error_code ec;
            if (fs::file_size(processes_file_, ec) == 0 || ec)
                return;    // it hasn't started any
            try
            {
                accretix::child_process ending(
                    {program_, "--end-processes=" + processes_file_.string(),
                        "--hpx:threads=1"},
                    "ACCRETIX_MCP_TOKEN=");
                // (each process gets 11 s, all at the same time)
                if (ending.finish(std::chrono::seconds(30)) != 0)
                {
                    std::fprintf(stderr,
                        "accretix_mcp: some processes of AccretiX may still "
                        "run, see above\n");
                }
            }
            catch (std::exception const& e)
            {
                std::fprintf(stderr,
                    "accretix_mcp: can't end what AccretiX has left behind: "
                    "%s\n",
                    e.what());
            }
        }

        // Reacts to signals, until serve has ended. Cancelling them isn't
        // enough: it has no effect on a signal that has arrived already.
        mcp::Task<void> watch()
        {
            while (!served_)
            {
                auto const [error, signal] = co_await signals_.async_wait(
                    asio::as_tuple(asio::use_awaitable));
                if (error)
                    co_return;
                if (signal != SIGCHLD)
                {
                    instance_.terminate();
                    to_client_->close();
                    close_instance();
                }
                else if (!instance_.is_running())
                {
                    // The connections may stay open: localities that AccretiX
                    // has started have inherited them
                    close_instance();
                }
            }
        }

        // Ends the calls that AccretiX hasn't answered with an error
        void close_instance()
        {
            if (to_instance_)
                to_instance_->close();
        }

        mcp::Task<void> serve()
        {
            to_instance_.emplace(co_await connect_to_instance(),
                context_.get_executor(), client_options());
            co_await to_instance_->connect("accretix_mcp", "1.0.0");

            mcp::Server server("accretix", "1.0.0");
            std::optional<std::string> next;
            do
            {
                mcp::ListToolsResult const tools =
                    co_await to_instance_->list_tools(next);
                for (mcp::Tool const& tool : tools.tools)
                    pass_on(server, *to_instance_, tool);
                next = tools.nextCursor;
            } while (next);

            co_await server.run(to_client_, context_.get_executor());
        }

        // Waits until AccretiX has written its URL. It may load a large
        // language model before, so there is no limit but its end.
        mcp::Task<std::shared_ptr<mcp::ITransport>> connect_to_instance()
        {
            asio::steady_timer timer(context_);
            while (!fs::exists(url_file_))
            {
                if (!instance_.is_running())
                    throw std::runtime_error(
                        "AccretiX ended before it was ready");
                timer.expires_after(std::chrono::milliseconds(20));
                co_await timer.async_wait(asio::use_awaitable);
            }

            std::string url;
            std::getline(std::ifstream(url_file_), url);
            auto transport = std::make_shared<mcp::HttpClientTransport>(
                context_.get_executor(), url);
            transport->set_bearer_token_provider([this] { return token_; });
            co_return transport;
        }

        static mcp::ClientOptions client_options()
        {
            mcp::ClientOptions options;
            // An agent takes as long as its model needs. AccretiX gives up a
            // question itself (--max-steps, --step-timeout).
            options.request_timeout = std::chrono::hours(24);
            // both ends are built with the same library
            options.protocol = mcp::ClientProtocol::pinned("2026-07-28");
            return options;
        }

        private_directory const directory_;
        fs::path const url_file_ = directory_.path() / "url";
        fs::path const processes_file_ = directory_.path() / "processes";
        std::string const program_ =
            fs::read_symlink("/proc/self/exe").parent_path() / "accretix";
        std::string const token_ = make_token();
        asio::io_context context_{1};
        // before AccretiX starts, to notice its end in any case
        asio::signal_set signals_;
        accretix::child_process instance_;
        std::shared_ptr<mcp::ITransport> const to_client_;
        std::optional<mcp::Client> to_instance_;
        bool served_ = false;
    };
}    // namespace

int main(int argc, char* argv[])
{
    // writing to a client that is gone fails instead
    std::signal(SIGPIPE, SIG_IGN);
    // the program that has started this one may have ignored it, and AccretiX's
    // exit code would then be lost
    std::signal(SIGCHLD, SIG_DFL);
    try
    {
        return bridge({argv + 1, argv + argc}).run();
    }
    catch (std::exception const& e)
    {
        std::fprintf(stderr, "accretix_mcp: %s\n", e.what());
        return 1;
    }
}
