//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include <hpx/modules/performance_counters.hpp>
#include <hpx/modules/threading.hpp>

#include "agents/export_definitions.hpp"

#include <chrono>
#include <cstdint>
#include <string>

namespace agents {

    // Reads the power of a device once a second, with HPX's counter
    // /sensors/power, and prints it like HPX prints its counters. With Tracy,
    // it is a curve in the recording.
    //
    // HPX's own --hpx:print-counter reads from the start of the program to its
    // end. The driver of a card asks the card each time, so this one reads only
    // between start() and stop(), while the card isn't opened, closed or reset.
    //
    // At the first value that is missing or impossible the reading ends for
    // good, as the card may have failed. HPX's counter does that if there is a
    // limit, hpx.sensors.max_power.<device>: 600 W unless it is set to
    // something else.
    class ACCRETIX_EXPORT power_reader
    {
    public:
        // Reads nothing
        power_reader() = default;

        // device: its name in /sys/class/hwmon. Throws if there is none, or if
        // the limit was turned off. Finds the device's file, but doesn't read
        // the power yet.
        explicit power_reader(std::string const& device);

        power_reader(power_reader const&) = delete;
        power_reader& operator=(power_reader const&) = delete;

        // Stops
        ~power_reader();

        // Does nothing if this reads already, or has ended for good. Never
        // throws: whoever wants to know the power can do without it.
        void start();

        // Waits for a value that is being read. After that nobody asks the
        // device any more, with one exception: a read that takes longer than
        // 0.1 s counts as a missing value, and may still go on.
        void stop();

    private:
        void run(hpx::stop_token const& stopped) noexcept;
        void read_until(hpx::stop_token const& stopped);
        bool print_value();

        std::string name_;    // of the counter; empty: there is none
        hpx::performance_counters::performance_counter counter_;

        // In watts. The counter checks it as well, but only if it was created
        // after the limit was set: --hpx:print-counter creates it earlier.
        std::int64_t limit_ = 0;

        // Written by thread_, read by others only after they have joined it.
        // The next read isn't earlier than next_read_, also after a restart.
        std::chrono::steady_clock::time_point next_read_;
        bool ended_ = false;
        hpx::jthread thread_;
    };
}    // namespace agents
