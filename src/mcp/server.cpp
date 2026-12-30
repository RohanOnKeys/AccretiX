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
// Or it runs on its own, and programs on the same machine talk to it over
// HTTP, several at the same time. Each request has to carry the token that is
// in ACCRETIX_MCP_CLIENT_TOKEN:
//
//     accretix_mcp --http=<port> [--http-url-file=<file>] [options of accretix]
//
// It starts AccretiX (the program accretix next to it) with the options that
// aren't its own, and offers the tools of AccretiX's endpoint (endpoint.hpp)
// to its clients. It is a program of its own without HPX, so that it is still
// there if AccretiX fails.
//
// Over standard input and output, its standard output belongs to the
// protocol. AccretiX writes to the standard error instead.

#include "mcp/child_process.hpp"

#include <boost/asio.hpp>
#include <mcp/core/async.hpp>
#include <mcp/mcp.hpp>
#include <mcp/transport/http_client.hpp>
#include <mcp/transport/http_session_manager.hpp>
#include <mcp/transport/stdio.hpp>
#include <openssl/crypto.h>

#include <algorithm>
#include <charconv>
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
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace {

    namespace asio = boost::asio;
    namespace fs = std::filesystem;

    // The variable with the token that the clients over HTTP have to send: the
    // other users of this machine can reach the server, too. It isn't an
    // option of the command line, which they can read.
    constexpr char client_token_variable[] = "ACCRETIX_MCP_CLIENT_TOKEN";

    // How the clients reach this server over HTTP
    struct http_options
    {
        unsigned short port = 0;    // 0: one that the system chooses
        std::string url_file;       // gets the URL once the server listens
        std::string token;          // that each request has to carry
    };

    unsigned short to_port(std::string const& text)
    {
        unsigned port = 0;
        char const* const end = text.data() + text.size();
        auto const [last, error] = std::from_chars(text.data(), end, port);
        if (error != std::errc() || last != end || port > 65535)
        {
            throw std::invalid_argument(
                "--http needs a port from 0 to 65535, not '" + text + "'");
        }
        return static_cast<unsigned short>(port);
    }

    // Takes the options of this program out of the arguments; the rest are
    // AccretiX's. Returns how to serve over HTTP, if it does.
    std::optional<http_options> take_own_options(
        std::vector<std::string>& arguments)
    {
        constexpr std::string_view port_option = "--http=";
        constexpr std::string_view url_file_option = "--http-url-file=";
        std::optional<std::string> port;
        std::optional<std::string> url_file;
        std::erase_if(arguments, [&](std::string const& argument) {
            if (argument.starts_with(port_option))
                port = argument.substr(port_option.size());
            else if (argument.starts_with(url_file_option))
                url_file = argument.substr(url_file_option.size());
            else
                return false;
            return true;
        });
        if (!port)
        {
            if (url_file)
                throw std::invalid_argument("--http-url-file needs --http");
            return std::nullopt;
        }

        char const* const token = std::getenv(client_token_variable);
        if (token == nullptr || *token == '\0')
        {
            throw std::invalid_argument(
                std::string("--http needs the token of the clients in ") +
                client_token_variable);
        }
        http_options http{to_port(*port), url_file.value_or(""), token};
        // AccretiX and the localities that it starts have no use for it
        ::unsetenv(client_token_variable);
        return http;
    }

    // Writes the file at once: whoever waits for it never sees a part
    void write_file(fs::path const& name, std::string const& text)
    {
        fs::path unfinished = name;
        unfinished += ".new";
        std::ofstream file(unfinished);
        file << text << '\n';
        file.close();
        if (!file)
            throw std::runtime_error("can't write " + unfinished.string());
        fs::rename(unfinished, name);
    }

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
        bridge(std::vector<std::string> const& options,
            std::optional<http_options> http)
          : http_(std::move(http))
          , signals_(context_, SIGINT, SIGTERM, SIGCHLD)
          , endpoint_(take_port())
          // over HTTP, Ctrl-C in a terminal reaches only this program,
          // which then lets the open calls end
          , instance_(command(options), "ACCRETIX_MCP_TOKEN=" + token_,
                http_.has_value())
          , to_client_(http_ ? nullptr :
                               mcp::StdioTransport::create_owning_stdout(
                                   context_.get_executor()))
        {
        }

        // Serves the client until it closes the standard input, or a signal
        // asks this program to end; over HTTP, until a signal or the end of
        // AccretiX. Returns AccretiX's exit code.
        int run()
        {
            std::exception_ptr error;
            asio::co_spawn(context_, watch(), asio::detached);
            asio::co_spawn(context_, serve(), [&](std::exception_ptr const& e) {
                error = e;
                served_ = true;
                signals_.cancel();
                close_instance();
                // over HTTP, also if AccretiX hasn't become ready: clients
                // that wait are refused now, not once AccretiX has ended
                if (endpoint_)
                    endpoint_->close();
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
                if (signal == SIGCHLD)
                {
                    if (!instance_.is_running())
                    {
                        // The connections may stay open: localities that
                        // AccretiX has started have inherited them
                        close_instance();
                        // Over HTTP, nothing else would end this program:
                        // the open calls get their error, and it ends
                        stop_listening();
                    }
                }
                else if (listening_ && !stopping_)
                {
                    // Over HTTP, the first signal lets the open calls end
                    stop_listening();
                }
                else
                {
                    instance_.terminate();
                    close_clients();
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

        // Ends the connections to the clients, and their open calls
        void close_clients()
        {
            if (to_client_)
                to_client_->close();
            if (endpoint_)
                endpoint_->close();
        }

        // Over HTTP: takes no more calls from now on, and closes the endpoint
        // once the open ones are answered. The wait looks at the endpoint and
        // at server_, which both live as long as this.
        void stop_listening()
        {
            if (!listening_ || stopping_)
                return;
            stopping_ = true;
            // as long as a call may take, see client_options
            asio::co_spawn(context_, endpoint_->drain(std::chrono::hours(24)),
                [this](std::exception_ptr const&) { close_clients(); });
        }

        mcp::Task<void> serve()
        {
            to_instance_.emplace(co_await connect_to_instance(),
                context_.get_executor(), client_options());
            co_await to_instance_->connect("accretix_mcp", "1.0.0");

            std::optional<std::string> next;
            do
            {
                mcp::ListToolsResult const tools =
                    co_await to_instance_->list_tools(next);
                for (mcp::Tool const& tool : tools.tools)
                    pass_on(server_, *to_instance_, tool);
                next = tools.nextCursor;
            } while (next);

            if (http_)
                co_await serve_http();
            else
                co_await server_.run(to_client_, context_.get_executor());
        }

        // Over HTTP: removes the URL file of an earlier run, and takes the
        // port on this machine before AccretiX starts, so that a port in use
        // is noticed at once, and not after a model has been loaded. Clients
        // that connect before AccretiX is ready wait.
        std::unique_ptr<mcp::StreamableHttpSessionManager> take_port()
        {
            if (!http_)
                return nullptr;
            // whoever waits for the file mustn't read the URL of an earlier run
            if (!http_->url_file.empty())
                fs::remove(http_->url_file);

            auto endpoint = std::make_unique<mcp::StreamableHttpSessionManager>(
                context_.get_executor(), "127.0.0.1", http_->port, server_);
            endpoint->set_bearer_token_validator(
                [&token = http_->token](std::string_view given) {
                    return given.size() == token.size() &&
                        CRYPTO_memcmp(
                            given.data(), token.data(), token.size()) == 0;
                });

            // AccretiX, and what it starts, mustn't inherit the socket: the
            // port would stay in use after this program has ended, and
            // connects would still succeed with nobody to accept them. The
            // library doesn't give out the socket, so all files are marked;
            // nothing that this program starts needs one of them.
            int const files =
                static_cast<int>((std::min) (::sysconf(_SC_OPEN_MAX), 65536L));
            for (int fd = 3; fd < files; ++fd)
                ::fcntl(fd, F_SETFD, FD_CLOEXEC);
            return endpoint;
        }

        // Takes calls until the endpoint is closed. The clients share the
        // connection to AccretiX; those of protocol 2025-11-25 get a session
        // each.
        mcp::Task<void> serve_http()
        {
            // AccretiX may have ended while its tools were listed, and
            // nothing would notice it then
            if (!instance_.is_running())
                throw std::runtime_error("AccretiX ended before it was ready");

            std::string const url =
                "http://127.0.0.1:" + std::to_string(endpoint_->port()) +
                "/mcp";
            if (!http_->url_file.empty())
                write_file(http_->url_file, url);
            std::fprintf(
                stderr, "accretix_mcp: listening on %s\n", url.c_str());

            listening_ = true;
            std::exception_ptr error;
            try
            {
                co_await endpoint_->listen();
            }
            catch (...)
            {
                error = std::current_exception();
            }
            listening_ = false;
            if (error)
                std::rethrow_exception(error);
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

        std::optional<http_options> const http_;
        private_directory const directory_;
        fs::path const url_file_ = directory_.path() / "url";
        fs::path const processes_file_ = directory_.path() / "processes";
        std::string const program_ =
            fs::read_symlink("/proc/self/exe").parent_path() / "accretix";
        std::string const token_ = make_token();
        asio::io_context context_{1};
        // before AccretiX starts, to notice its end in any case
        asio::signal_set signals_;
        std::optional<mcp::Client> to_instance_;
        // Passes the calls on to to_instance_. Over HTTP, the endpoint serves
        // it, and the wait for the open calls looks at it.
        mcp::Server server_{"accretix", "1.0.0"};
        // over HTTP, with the port taken before AccretiX starts
        std::unique_ptr<mcp::StreamableHttpSessionManager> const endpoint_;
        accretix::child_process instance_;
        std::shared_ptr<mcp::ITransport> const to_client_;
        bool listening_ = false;    // over HTTP, while it takes calls
        bool stopping_ = false;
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
        std::vector<std::string> options(argv + 1, argv + argc);
        std::optional<http_options> http = take_own_options(options);
        return bridge(options, std::move(http)).run();
    }
    catch (std::exception const& e)
    {
        std::fprintf(stderr, "accretix_mcp: %s\n", e.what());
        return 1;
    }
}
