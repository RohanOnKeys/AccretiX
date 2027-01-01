//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "model/power_reader.hpp"

#include <hpx/modules/errors.hpp>
#include <hpx/modules/format.hpp>
#include <hpx/modules/performance_counters.hpp>
#include <hpx/modules/runtime_local.hpp>
#include <hpx/modules/synchronization.hpp>
#include <hpx/modules/threading.hpp>
#include <hpx/modules/tracing.hpp>

#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <mutex>
#include <string>

namespace agents {

    namespace {

        // Not more often: each value is a request to the device
        constexpr std::chrono::seconds interval{1};

        // A value that takes longer is a missing one for HPX's counter
        constexpr std::chrono::milliseconds longest_read{100};

        // The counter ends for good at a value of the device above this one, in
        // watts. Without a limit, it goes on reading a card that has failed,
        // which shows 4294 W. HPX has a limit of its own for some devices only,
        // and the reader has to know it. Returns the limit, 0 if somebody has
        // turned it off.
        std::int64_t set_limit(std::string const& device)
        {
            std::string const key = "hpx.sensors.max_power." + device;
            constexpr std::int64_t default_limit = 600;
            std::string const watts = hpx::get_config_entry(key, "");
            if (watts.empty())
            {
                hpx::set_config_entry(key, std::to_string(default_limit));
                return default_limit;
            }
            std::int64_t limit = 0;
            std::from_chars(watts.data(), watts.data() + watts.size(), limit);
            return limit;
        }

        // The full name, as HPX prints it for its own counters
        std::string counter_name(std::string const& device)
        {
            return hpx::util::format("/sensors{{locality#{}/total}}/power@{}",
                hpx::get_locality_id(), device);
        }
    }    // namespace

    power_reader::power_reader(std::string const& device)
      : name_(counter_name(device))
      , limit_(set_limit(device))
    {
        if (limit_ <= 0)
        {
            HPX_THROW_EXCEPTION(hpx::error::bad_parameter,
                "agents::power_reader::power_reader",
                "the power of {} is read only with a limit, "
                "hpx.sensors.max_power.{}",
                device, device);
        }

        counter_ = hpx::performance_counters::performance_counter(name_);
        counter_.get();    // throws if there is no such device
        hpx::tracing::create_counter(name_, name_);
    }

    power_reader::~power_reader()
    {
        stop();
    }

    void power_reader::start()
    {
        if (name_.empty() || thread_.joinable() || ended_)
            return;
        try
        {
            thread_ = hpx::jthread(
                [this](hpx::stop_token const& stopped) { run(stopped); });
        }
        catch (std::exception const& e)
        {
            ended_ = true;
            std::fprintf(
                stderr, "%s isn't read: %s\n", name_.c_str(), e.what());
        }
    }

    void power_reader::stop()
    {
        if (!thread_.joinable())
            return;
        thread_.request_stop();    // wakes the thread up
        thread_.join();
    }

    // An exception that leaves this function would end the program, and leave
    // the card open
    void power_reader::run(hpx::stop_token const& stopped) noexcept
    {
        try
        {
            read_until(stopped);
        }
        catch (std::exception const& e)
        {
            ended_ = true;
            std::fprintf(stderr, "%s isn't read any more: %s\n", name_.c_str(),
                e.what());
        }
    }

    void power_reader::read_until(hpx::stop_token const& stopped)
    {
        hpx::mutex mtx;
        hpx::condition_variable_any wakeup;
        while (true)
        {
            {
                // only a stop ends the wait early
                std::unique_lock<hpx::mutex> l(mtx);
                wakeup.wait_until(l, stopped, next_read_, [] { return false; });
            }
            if (stopped.stop_requested())
                return;

            if (!print_value())
            {
                ended_ = true;
                return;
            }
            // From the end of the read: HPX reads up to 0.1 s after it is asked
            next_read_ = std::chrono::steady_clock::now() + interval;
        }
    }

    // Returns false if there was no value
    bool power_reader::print_value()
    {
        auto const asked = std::chrono::steady_clock::now();
        hpx::error_code ec(hpx::throwmode::lightweight);
        hpx::performance_counters::counter_value const value =
            counter_.get_counter_value(hpx::launch::sync, ec);
        double const power = ec ? 0. : value.get_value<double>(ec);
        // HPX checks both as well, but an older one doesn't know this limit
        if (ec || power < 0. || power > static_cast<double>(limit_) * 1e6)
        {
            // The counter doesn't say why it has no value
            bool const late =
                ec && std::chrono::steady_clock::now() - asked >= longest_read;
            std::fprintf(stderr, "%s isn't read any more: the last value %s\n",
                name_.c_str(),
                late ? "didn't come within 0.1 s" :
                       "was impossible, or couldn't be read");
            return false;
        }

        hpx::tracing::sample_counter(name_, name_, power);
        std::printf("%s,%lld,%.6f,[s],%.0f,[uW]\n", name_.c_str(),
            static_cast<long long>(value.count_),
            static_cast<double>(value.time_) * 1e-9, power);
        std::fflush(stdout);
        return true;
    }
}    // namespace agents
