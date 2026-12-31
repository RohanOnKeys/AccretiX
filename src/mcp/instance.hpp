//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The AccretiX that the MCP server has started, see server.cpp

#pragma once

#include "mcp/child_process.hpp"

#include <boost/asio.hpp>
#include <mcp/core/async.hpp>
#include <mcp/mcp.hpp>

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace accretix {

    // A new directory that only this user can read, removed at the end
    class private_directory
    {
    public:
        private_directory();
        ~private_directory();

        private_directory(private_directory const&) = delete;
        private_directory& operator=(private_directory const&) = delete;

        std::filesystem::path const& path() const
        {
            return path_;
        }

    private:
        std::filesystem::path path_;
    };

    // One run of AccretiX, and the connection to its endpoint (endpoint.hpp).
    // Each has a token and files of its own, so that nothing of an earlier run
    // can be mistaken for it. To be used on the thread of the context only.
    class instance
    {
    public:
        // Starts AccretiX with these options. For own_group, see child_process.
        //
        // Throws std::system_error if it can't be started
        instance(boost::asio::io_context& context,
            std::vector<std::string> const& options, bool own_group);

        // Connects to the endpoint once AccretiX is ready. It may load a large
        // language model before, so there is no limit but its end.
        //
        // Throws std::runtime_error if AccretiX or close() was first
        mcp::Task<void> connect();

        // once connected
        mcp::Client& client()
        {
            return *client_;
        }

        bool is_running()
        {
            return process_.is_running();
        }

        // Asks AccretiX to end now
        void terminate()
        {
            process_.terminate();
        }

        // Ends the connection, or the wait for it. The open calls fail.
        void close();

        // Waits until AccretiX has ended, which it does once its open questions
        // are answered. Returns its exit code, see child_process::finish().
        int finish()
        {
            return process_.finish();
        }

        // After AccretiX has failed. Ends the processes of the localities that
        // it has started, also those on other hosts: they notice the failure
        // only after a while, or never if they hang, and would be in the way of
        // the next instance. Returns whether none is left; if so, it does
        // nothing the second time.
        mcp::Task<bool> end_left_behind();

    private:
        std::vector<std::string> command(
            std::vector<std::string> const& options) const;

        mcp::Task<void> wait_a_moment();

        boost::asio::io_context& context_;
        private_directory const directory_;
        std::filesystem::path const url_file_ = directory_.path() / "url";
        std::filesystem::path const processes_file_ =
            directory_.path() / "processes";
        // what end_left_behind() has made of it
        std::filesystem::path const to_end_file_ =
            directory_.path() / "processes-to-end";
        std::string const token_;
        child_process process_;
        std::optional<mcp::Client> client_;
        bool closed_ = false;
    };
}    // namespace accretix
