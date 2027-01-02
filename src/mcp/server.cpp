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
// With a certificate and its key, it talks HTTPS instead. Then it can also
// listen on an address other than 127.0.0.1, for programs on other machines:
//
//     accretix_mcp --http=<port> --http-certificate=<file> --http-key=<file>
//         [--http-address=<address>] [options of accretix]
//
// It starts AccretiX (the program accretix next to it) with the options that
// aren't its own, and offers the tools of AccretiX's endpoint (endpoint.hpp)
// to its clients. It is a program of its own without HPX, so that it is still
// there if AccretiX fails. Then it ends what AccretiX has left behind, starts
// it again, and repeats the calls that have no answer yet:
//
//     --restarts=<n>  at most n times without an answered call in between, 3 by
//                     default; 0: never. On a card, it doesn't do that yet.
//
// Over standard input and output, its standard output belongs to the
// protocol. AccretiX writes to the standard error instead.

#include "mcp/instance.hpp"

#include <boost/asio.hpp>
#include <mcp/core/async.hpp>
#include <mcp/mcp.hpp>
#include <mcp/transport/http_session_manager.hpp>
#include <mcp/transport/stdio.hpp>
#include <mcp/transport/tls.hpp>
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
#include <initializer_list>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <stdlib.h>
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
        std::string address = "127.0.0.1";    // another one only with HTTPS
        // PEM files: with them, the server talks HTTPS
        std::string certificate;    // followed by those it was issued by
        std::string key;            // the certificate's, without passphrase
    };

    // The options for HTTP, as they were given
    struct http_arguments
    {
        std::optional<std::string> port;
        std::optional<std::string> url_file;
        std::optional<std::string> address;
        std::optional<std::string> certificate;
        std::optional<std::string> key;
    };

    // The options of this program
    struct own_options
    {
        std::optional<http_options> http;    // without: standard input, output
        unsigned restarts = 0;    // in a row, without an answered call
    };

    // The value of an option that is a number from 0 to most
    unsigned to_number(std::string_view const option, std::string const& text,
        unsigned const most)
    {
        unsigned number = 0;
        char const* const end = text.data() + text.size();
        auto const [last, error] = std::from_chars(text.data(), end, number);
        if (error != std::errc() || last != end || number > most)
        {
            throw std::invalid_argument(std::string(option) +
                " needs a number from 0 to " + std::to_string(most) +
                ", not '" + text + "'");
        }
        return number;
    }

    // Whether the text contains one of the parts
    bool has_any(std::string_view const text,
        std::initializer_list<std::string_view> const parts)
    {
        return std::ranges::any_of(parts, [&](std::string_view const part) {
            return text.find(part) != std::string_view::npos;
        });
    }

    // Whether AccretiX may use a Tenstorrent card, as far as this program can
    // tell. After a failure, the card can still be open, and its nodes can
    // write into the memory of the lost process: opening the card once more can
    // hang it. So when in doubt, it does: not starting AccretiX again is the
    // smaller harm.
    bool uses_card(std::vector<std::string> const& arguments)
    {
#if defined(__riscv)
        // the card's own nodes: --tensix=card is the default there
        (void) arguments;
        return true;
#else
        for (std::string const& argument : arguments)
        {
            // an option can have its value in the next argument, and files with
            // more options can contain anything
            if (has_any(
                    argument, {"--hold-card", "--tensix=card", "blackhole"}) ||
                argument.starts_with("card") || argument.starts_with("@") ||
                argument.starts_with("-p") ||
                // HPX takes shortened names as well
                argument.starts_with("--hpx:o") ||
                argument.starts_with("--hpx:conf") ||
                argument.starts_with("--hpx:app"))
            {
                return true;
            }
        }

        // AccretiX inherits the environment. The variables of the parcelport
        // for the card and of the engine for it count with any value.
        for (char const* const* v = environ; *v != nullptr; ++v)
        {
            std::string_view const variable = *v;
            std::string_view const name =
                variable.substr(0, variable.find('='));
            if (has_any(name, {"BLACKHOLE", "GGML_TENSIX_ENGINE"}) ||
                (name == "HPX_COMMANDLINE_OPTIONS" &&
                    has_any(variable,
                        {"card", "blackhole", "-p", "--hpx:o", "--hpx:conf",
                            "--hpx:app", "@"})))
            {
                return true;
            }
        }
        return false;
#endif
    }

    std::optional<http_options> to_http_options(http_arguments const& given);

    // Takes the options of this program out of the arguments; the rest are
    // AccretiX's.
    own_options take_own_options(std::vector<std::string>& arguments)
    {
        constexpr std::string_view port_option = "--http=";
        constexpr std::string_view url_file_option = "--http-url-file=";
        constexpr std::string_view address_option = "--http-address=";
        constexpr std::string_view certificate_option = "--http-certificate=";
        constexpr std::string_view key_option = "--http-key=";
        constexpr std::string_view restarts_option = "--restarts=";
        constexpr std::string_view list_early_option = "--list-early";
        http_arguments http;
        std::optional<std::string> restarts;
        std::erase_if(arguments, [&](std::string const& argument) {
            if (argument.starts_with(port_option))
                http.port = argument.substr(port_option.size());
            else if (argument.starts_with(url_file_option))
                http.url_file = argument.substr(url_file_option.size());
            else if (argument.starts_with(address_option))
                http.address = argument.substr(address_option.size());
            else if (argument.starts_with(certificate_option))
                http.certificate = argument.substr(certificate_option.size());
            else if (argument.starts_with(key_option))
                http.key = argument.substr(key_option.size());
            else if (argument.starts_with(restarts_option))
                restarts = argument.substr(restarts_option.size());
            else if (!argument.starts_with(list_early_option))
                return false;    // (that one is decided below)
            return true;
        });

        bool const card = uses_card(arguments);
        own_options own;
        own.restarts = restarts ? to_number("--restarts", *restarts, 1000) :
            card                ? 0 :
                                  3;
        if (card && own.restarts != 0)
        {
            throw std::invalid_argument(
                "--restarts doesn't work with a card yet, and the options or "
                "the environment may name one");
        }
        if (card && !restarts)
        {
            std::fprintf(stderr,
                "accretix_mcp: AccretiX may use a card, so it won't be started "
                "again after a failure\n");
        }
        // A locality that is still starting would be in the way of the next
        // AccretiX, so it has to be known. Not without restarts: there may be a
        // card that uses_card() doesn't see, and a locality that is opening it
        // shouldn't be killed. It ends itself later.
        if (own.restarts != 0)
            arguments.insert(arguments.begin(), std::string(list_early_option));
        own.http = to_http_options(http);
        return own;
    }

    std::optional<http_options> to_http_options(http_arguments const& given)
    {
        if (!given.port)
        {
            if (given.url_file || given.address || given.certificate ||
                given.key)
            {
                throw std::invalid_argument(
                    "the options that begin with --http- need --http");
            }
            return std::nullopt;
        }
        if (given.certificate.has_value() != given.key.has_value())
        {
            throw std::invalid_argument(
                "--http-certificate and --http-key go together");
        }
        // Empty names, as from variables that aren't set, would let the
        // server go on without HTTPS
        if (given.certificate &&
            (given.certificate->empty() || given.key->empty()))
        {
            throw std::invalid_argument(
                "--http-certificate and --http-key need a file each");
        }

        http_options http;
        http.port = static_cast<unsigned short>(
            to_number("--http", *given.port, 65535));
        http.url_file = given.url_file.value_or("");
        http.address = given.address.value_or(http.address);
        http.certificate = given.certificate.value_or("");
        http.key = given.key.value_or("");

        boost::system::error_code error;
        asio::ip::address const address =
            asio::ip::make_address(http.address, error);
        if (error)
        {
            throw std::invalid_argument(
                "--http-address needs an IP address, not '" + http.address +
                "'");
        }
        // Over plain HTTP, the token would cross the network as it is
        if (!address.is_loopback() && http.certificate.empty())
        {
            throw std::invalid_argument("--http-address=" + http.address +
                " needs --http-certificate and --http-key: an address that "
                "isn't a loopback one takes HTTPS");
        }

        char const* const token = std::getenv(client_token_variable);
        if (token == nullptr || *token == '\0')
        {
            throw std::invalid_argument(
                std::string("--http needs the token of the clients in ") +
                client_token_variable);
        }
        http.token = token;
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

    // The MCP server, with the AccretiX that it starts. All of it runs on one
    // thread, the one that calls run().
    class bridge
    {
    public:
        bridge(std::vector<std::string> options, own_options own)
          : options_(std::move(options))
          , http_(std::move(own.http))
          , restarts_(own.restarts)
          , signals_(context_, SIGINT, SIGTERM, SIGCHLD)
          , changed_(context_, asio::steady_timer::time_point::max())
          , endpoint_(take_port())
          , instance_(start_instance())
          , to_client_(http_ ? nullptr :
                               mcp::StdioTransport::create_owning_stdout(
                                   context_.get_executor()))
        {
        }

        // Serves the client until it closes the standard input, or a signal
        // asks this program to end; over HTTP, until a signal, or until
        // AccretiX has ended and isn't started again. Returns the exit code of
        // the last AccretiX.
        int run()
        {
            std::exception_ptr error;
            asio::co_spawn(context_, watch(), asio::detached);
            asio::co_spawn(context_, serve(), [&](std::exception_ptr const& e) {
                error = e;
                served_ = true;
                signals_.cancel();
                instance_->close();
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
            int const status = instance_->finish();
            if (status != 0)
            {
                context_.restart();
                asio::co_spawn(
                    context_, instance_->end_left_behind(), asio::detached);
                context_.run();
            }
            if (error)
                std::rethrow_exception(error);
            return status;
        }

    private:
        // What the calls can expect of instance_
        enum class state
        {
            starting,    // or being started again: the calls wait
            ready,
            gone    // it has ended, and there will be no other one
        };

        std::shared_ptr<accretix::instance> start_instance()
        {
            // over HTTP, Ctrl-C in a terminal reaches only this program, which
            // then lets the open calls end
            return std::make_shared<accretix::instance>(
                context_, options_, http_.has_value());
        }

        void change_to(state const next)
        {
            state_ = next;
            changed_.cancel();    // wakes up all that wait for it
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
                    // or it was the program that ends what is left behind
                    if (!instance_->is_running())
                        on_end();
                }
                else if (listening_ && !stopping_)
                {
                    // Over HTTP, the first signal lets the open calls end
                    stop_listening();
                }
                else
                {
                    ending_ = true;
                    instance_->terminate();
                    close_clients();
                    instance_->close();
                }
            }
        }

        // AccretiX has ended
        void on_end()
        {
            // The connections may stay open: localities that AccretiX has
            // started have inherited them
            instance_->close();
            if (state_ != state::ready)
                return;    // whoever starts it notices it, or it is known

            // After an orderly end, or if it was asked to end, it isn't missed
            int const status = instance_->finish();
            if (status != 0 && !ending_ && !served_ && failures_ < restarts_)
            {
                ++failures_;
                std::fprintf(stderr,
                    "accretix_mcp: AccretiX ended with exit code %d, starting "
                    "it again\n",
                    status);
                change_to(state::starting);
                asio::co_spawn(context_, restart(), asio::detached);
            }
            else
            {
                give_up();
            }
        }

        // No AccretiX any more: the open and all later calls get an error.
        // Over HTTP, nothing else would end this program.
        void give_up()
        {
            change_to(state::gone);
            stop_listening();
        }

        // Replaces an AccretiX that has failed. Nothing of the lost one may be
        // left: its localities can't join the next one, and hold the ports.
        mcp::Task<void> restart()
        {
            try
            {
                // (what is left is tried once more at the end of this program)
                bool const none_left = co_await instance_->end_left_behind();
                if (!none_left || ending_ || served_)
                {
                    give_up();
                    co_return;
                }

                // It offers the same tools, as it has the same options
                instance_ = start_instance();
                co_await instance_->connect();
                change_to(state::ready);
                // it may have ended before, which nobody has handled then
                if (!instance_->is_running())
                    on_end();
            }
            catch (std::exception const& e)
            {
                if (!ending_ && !served_)
                {
                    std::fprintf(stderr,
                        "accretix_mcp: can't start AccretiX again: %s\n",
                        e.what());
                }
                // it is of no use, also if it still runs
                instance_->terminate();
                give_up();
            }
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
            // as long as a call may take, see instance.cpp
            asio::co_spawn(context_, endpoint_->drain(std::chrono::hours(24)),
                [this](std::exception_ptr const&) { close_clients(); });
        }

        mcp::Task<void> serve()
        {
            co_await instance_->connect();
            mcp::Client& client = instance_->client();
            std::optional<std::string> next;
            do
            {
                mcp::ListToolsResult const tools =
                    co_await client.list_tools(next);
                for (mcp::Tool const& tool : tools.tools)
                    offer(tool);
                next = tools.nextCursor;
            } while (next);

            // AccretiX may have ended while its tools were listed, and
            // nothing would notice it then
            if (!instance_->is_running())
                throw std::runtime_error("AccretiX ended before it was ready");
            change_to(state::ready);

            if (http_)
                co_await serve_http();
            else
                co_await server_.run(to_client_, context_.get_executor());
        }

        // Offers a tool of AccretiX to the clients
        void offer(mcp::Tool const& tool)
        {
            server_.add_raw_tool(tool,
                [this, name = tool.name](nlohmann::json const& arguments) {
                    return call(name, arguments);
                });
        }

        // Passes a call on to AccretiX, and once more to the next one if
        // AccretiX fails meanwhile: agents of AccretiX itself only compute, so
        // nothing happens twice. If there is none any more, the call has an
        // error as its result, which a model can read.
        mcp::Task<nlohmann::json> call(
            std::string const name, nlohmann::json const arguments)
        {
            // A question that makes AccretiX fail each time must not use up all
            // restarts. The ones that are open together with it both times get
            // an error as well: nobody knows which one it was.
            constexpr int most_attempts = 2;

            std::string error = "AccretiX didn't answer: it has ended";
            for (int i = 0; i != most_attempts; ++i)
            {
                while (state_ == state::starting)
                {
                    co_await changed_.async_wait(
                        asio::as_tuple(asio::use_awaitable));
                }
                if (state_ == state::gone)
                    break;

                // the one that gets the call, also once there is another one
                std::shared_ptr<accretix::instance> const used = instance_;
                try
                {
                    nlohmann::json result =
                        co_await used->client().call_tool(name, arguments);
                    failures_ = 0;
                    co_return result;
                }
                catch (mcp::McpError const& e)
                {
                    if (e.code() !=
                        mcp::constants::jsonrpc::g_CONNECTION_CLOSED)
                    {
                        // AccretiX has answered, with an error
                        error = std::string("AccretiX refused: ") + e.what();
                        break;
                    }
                    error = std::string("AccretiX didn't answer: ") + e.what();
                }
                catch (std::exception const& e)
                {
                    error = std::string("AccretiX didn't answer: ") + e.what();
                }
                if (!co_await has_failed(used))
                    break;
            }
            co_return mcp::make_tool_error_result(error);
        }

        // Whether a call has failed because AccretiX has ended. A connection
        // can break a moment before the end is known.
        mcp::Task<bool> has_failed(
            std::shared_ptr<accretix::instance> const used)
        {
            asio::steady_timer timer(context_);
            for (int i = 0; i != 100; ++i)
            {
                // The state changes when the signal is handled
                if (used != instance_ || state_ != state::ready)
                    co_return true;
                timer.expires_after(std::chrono::milliseconds(20));
                co_await timer.async_wait(asio::use_awaitable);
            }
            co_return false;
        }

        // Over HTTP: removes the URL file of an earlier run, and takes the
        // port before AccretiX starts, so that a port in use is noticed at
        // once, and not after a model has been loaded; the same for the
        // certificate of HTTPS. Clients that connect before AccretiX is ready
        // wait.
        std::unique_ptr<mcp::StreamableHttpSessionManager> take_port()
        {
            if (!http_)
                return nullptr;
            // whoever waits for the file mustn't read the URL of an earlier run
            if (!http_->url_file.empty())
                fs::remove(http_->url_file);

            auto endpoint = std::make_unique<mcp::StreamableHttpSessionManager>(
                context_.get_executor(), http_->address, http_->port, server_);
            if (!http_->certificate.empty())
            {
                mcp::TlsServerOptions tls;
                tls.certificate_chain_file = http_->certificate;
                tls.private_key_file = http_->key;
                // A key with a passphrase is refused: without a callback,
                // OpenSSL would ask for it on the terminal. The library takes
                // the exception as no passphrase, and says only that it can't
                // load the key, so this says why.
                bool asked = false;
                tls.key_password = [&asked]() -> std::string {
                    asked = true;
                    throw std::invalid_argument("no passphrase");
                };
                try
                {
                    endpoint->set_tls(tls);
                }
                catch (std::exception const&)
                {
                    if (!asked)
                        throw;
                    throw std::invalid_argument("--http-key=" + http_->key +
                        " has a passphrase; give a key without one");
                }
            }
            endpoint->set_bearer_token_validator(
                [&token = http_->token](std::string_view given) {
                    return given.size() == token.size() &&
                        CRYPTO_memcmp(
                            given.data(), token.data(), token.size()) == 0;
                });
            return endpoint;
        }

        // The host in the URL. The URL file is read on this machine, so a
        // server on all addresses is named by the loopback one: a request
        // that comes that way has to name a loopback host as well.
        std::string url_host() const
        {
            asio::ip::address const address =
                asio::ip::make_address(http_->address);
            if (address.is_unspecified())
                return address.is_v6() ? "[::1]" : "127.0.0.1";
            return address.is_v6() ? "[" + http_->address + "]" :
                                     http_->address;
        }

        // Takes calls until the endpoint is closed. The clients share the
        // connection to AccretiX; those of protocol 2025-11-25 get a session
        // each.
        mcp::Task<void> serve_http()
        {
            std::string const url =
                (http_->certificate.empty() ? "http://" : "https://") +
                url_host() + ":" + std::to_string(endpoint_->port()) + "/mcp";
            if (!http_->url_file.empty())
                write_file(http_->url_file, url);
            bool const everywhere =
                asio::ip::make_address(http_->address).is_unspecified();
            std::fprintf(stderr, "accretix_mcp: listening on %s%s\n",
                url.c_str(), everywhere ? ", and on all other addresses" : "");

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

        std::vector<std::string> const options_;    // of AccretiX
        std::optional<http_options> const http_;
        unsigned const restarts_;
        asio::io_context context_{1};
        // before AccretiX starts, to notice its end in any case
        asio::signal_set signals_;
        asio::steady_timer changed_;    // never expires, see change_to()
        // Passes the calls on to instance_. Over HTTP, the endpoint serves it,
        // and the wait for the open calls looks at it.
        mcp::Server server_{"accretix", "1.0.0"};
        // over HTTP, with the port taken before AccretiX starts
        std::unique_ptr<mcp::StreamableHttpSessionManager> const endpoint_;
        std::shared_ptr<accretix::instance> instance_;
        std::shared_ptr<mcp::ITransport> const to_client_;
        state state_ = state::starting;
        unsigned failures_ = 0;     // since the last answered call
        bool ending_ = false;       // asked to end at once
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
        own_options own = take_own_options(options);
        return bridge(std::move(options), std::move(own)).run();
    }
    catch (std::exception const& e)
    {
        std::fprintf(stderr, "accretix_mcp: %s\n", e.what());
        return 1;
    }
}
