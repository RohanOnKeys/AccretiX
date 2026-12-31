//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "mcp/instance.hpp"

#include <boost/asio.hpp>
#include <mcp/core/async.hpp>
#include <mcp/mcp.hpp>
#include <mcp/transport/http_client.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <stdlib.h>
#include <unistd.h>

namespace accretix {

    namespace asio = boost::asio;
    namespace fs = std::filesystem;

    namespace {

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

        // the program next to this one
        std::string program()
        {
            return fs::read_symlink("/proc/self/exe").parent_path() /
                "accretix";
        }

        // AccretiX, and what it starts, mustn't inherit the sockets of the
        // clients, or the one that takes them: the port would stay in use after
        // this program has ended, and connects would still succeed with nobody
        // to accept them. The library doesn't give out its sockets, so all
        // files are marked; nothing that this program starts needs one of them.
        void close_files_on_exec()
        {
            int const files =
                static_cast<int>((std::min) (::sysconf(_SC_OPEN_MAX), 65536L));
            for (int fd = 3; fd < files; ++fd)
                ::fcntl(fd, F_SETFD, FD_CLOEXEC);
        }

        mcp::ClientOptions client_options()
        {
            mcp::ClientOptions options;
            // An agent takes as long as its model needs. AccretiX gives up a
            // question itself (--max-steps, --step-timeout).
            options.request_timeout = std::chrono::hours(24);
            // both ends are built with the same library
            options.protocol = mcp::ClientProtocol::pinned("2026-07-28");
            return options;
        }
    }    // namespace

    private_directory::private_directory()
    {
        std::string name = fs::temp_directory_path() / "accretix-XXXXXX";
        if (::mkdtemp(name.data()) == nullptr)
            throw std::runtime_error("can't create a directory in " +
                fs::temp_directory_path().string());
        path_ = name;
    }

    private_directory::~private_directory()
    {
        std::error_code ignored;
        fs::remove_all(path_, ignored);
    }

    instance::instance(asio::io_context& context,
        std::vector<std::string> const& options, bool const own_group)
      : context_(context)
      , token_(make_token())
      , process_((close_files_on_exec(), command(options)),
            "ACCRETIX_MCP_TOKEN=" + token_, own_group)
    {
    }

    std::vector<std::string> instance::command(
        std::vector<std::string> const& options) const
    {
        std::vector<std::string> result{program(),
            "--serve-mcp=" + url_file_.string(),
            "--processes-file=" + processes_file_.string()};
        result.insert(result.end(), options.begin(), options.end());
        return result;
    }

    mcp::Task<void> instance::wait_a_moment()
    {
        asio::steady_timer timer(context_, std::chrono::milliseconds(20));
        co_await timer.async_wait(asio::use_awaitable);
    }

    mcp::Task<void> instance::connect()
    {
        // AccretiX writes its URL once it is ready
        while (!fs::exists(url_file_))
        {
            if (closed_ || !is_running())
                throw std::runtime_error("AccretiX ended before it was ready");
            co_await wait_a_moment();
        }
        // or during the last wait: nothing would close the client below
        if (closed_)
            throw std::runtime_error("the connection was closed");

        std::string url;
        std::getline(std::ifstream(url_file_), url);
        auto transport = std::make_shared<mcp::HttpClientTransport>(
            context_.get_executor(), url);
        transport->set_bearer_token_provider(
            [token = token_] { return token; });
        client_.emplace(
            std::move(transport), context_.get_executor(), client_options());
        co_await client_->connect("accretix_mcp", "1.0.0");
    }

    void instance::close()
    {
        closed_ = true;
        if (client_)
            client_->close();
    }

    mcp::Task<bool> instance::end_left_behind()
    {
        // From here on, a locality that is just starting finds no list any
        // more, and ends itself. (The second time, there is no such file.)
        std::error_code ec;
        fs::rename(processes_file_, to_end_file_, ec);
        if (ec && ec != std::errc::no_such_file_or_directory)
        {
            std::fprintf(stderr,
                "accretix_mcp: can't end what AccretiX has left behind: %s\n",
                ec.message().c_str());
            co_return false;
        }
        if (fs::file_size(to_end_file_, ec) == 0 || ec)
            co_return true;    // it hasn't started any
        try
        {
            // AccretiX does it, as it knows how. Only those that it has listed:
            // hold_card has to go on, as the card can hang if it is killed, and
            // so does bh-host-keeper, which looks like AccretiX.
            close_files_on_exec();
            child_process ending(
                {program(), "--end-processes=" + to_end_file_.string(),
                    "--hpx:threads=1"},
                "ACCRETIX_MCP_TOKEN=");

            // (each process gets 11 s, all at the same time)
            auto const deadline =
                std::chrono::steady_clock::now() + std::chrono::seconds(30);
            while (ending.is_running() &&
                std::chrono::steady_clock::now() < deadline)
            {
                co_await wait_a_moment();
            }
            // kills it if it still runs
            if (ending.finish(std::chrono::seconds(0)) == 0)
            {
                fs::remove(to_end_file_, ec);
                co_return true;
            }
            std::fprintf(stderr,
                "accretix_mcp: some processes of AccretiX may still run, see "
                "above\n");
        }
        catch (std::exception const& e)
        {
            std::fprintf(stderr,
                "accretix_mcp: can't end what AccretiX has left behind: %s\n",
                e.what());
        }
        co_return false;
    }
}    // namespace accretix
