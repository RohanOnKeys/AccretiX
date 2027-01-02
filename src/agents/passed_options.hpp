//  Copyright (c) 2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include <hpx/modules/program_options.hpp>

#include <string>
#include <string_view>
#include <vector>

namespace agents {

    // The options of HPX on the command line of locality 0 that the localities
    // it starts get as well: those don't get its command line. That is all
    // settings of --hpx:ini, and --hpx:queuing. Not those that belong to one
    // process: its threads and the cores they run on, its place among the
    // localities, its parcelports, addresses and access to a card, the
    // performance counters it prints, and its log files. If HPX's scheduler
    // tuner records here, they get a file name with the number of their
    // process. To be called on an HPX thread.
    std::vector<std::string> options_to_pass_on(
        hpx::program_options::variables_map const& vm);

    // Whether such an option is about HPX's scheduler. The locality of a model
    // doesn't get these: its compute threads wait for each other all the time,
    // so what suits the other localities need not suit this one.
    bool is_scheduler_option(std::string_view option);
}    // namespace agents
