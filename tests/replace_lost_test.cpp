//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// A new locality follows a lost one at once if the lost one's process has
// ended. If a card is held for the models, it waits as long as HPX does for the
// goodbye of the lost one. The localities that the test kills are started by
// it, and run this program as well.

#include <hpx/hpx.hpp>
#include <hpx/hpx_init.hpp>
#include <hpx/modules/testing.hpp>

#include "agents/localities.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>

namespace {

    constexpr std::chrono::milliseconds detect(2000);

    // How long it takes from the loss of a locality until there is another one,
    // in seconds
    double time_to_replace(bool const holds_card)
    {
        agents::locality_options how;
        how.threads = 2;
        how.detect = detect;
        how.holds_card = holds_card;
        agents::started_localities const started =
            agents::create_started_localities(how);

        hpx::id_type const lost = started.start().target;
        HPX_TEST(started.kill(lost));
        started.when_gone(lost).wait();

        hpx::chrono::high_resolution_timer const timer;
        started.start();
        double const elapsed = timer.elapsed();
        std::printf("%s: another locality after %.3f s\n",
            holds_card ? "with a held card" : "without a card", elapsed);

        started.finish().get();
        return elapsed;
    }
}    // namespace

int hpx_main()
{
    if (hpx::get_locality_id() != 0)
        return agents::run_started_locality(detect);

    double const with_card = time_to_replace(true);
    double const without_card = time_to_replace(false);

    // HPX waits 5 s for the goodbye
    HPX_TEST_LT(4.5, with_card);
    if (!std::filesystem::exists("/dev/tenstorrent"))
        HPX_TEST_LT(without_card + 2.5, with_card);
    return hpx::finalize();
}

int main(int argc, char* argv[])
{
    hpx::init_params params;
    // as in the program (main.cpp)
    params.cfg = {"hpx.agas.max_pending_refcnt_requests!=1",
        "hpx.expect_connecting_localities=1"};
    HPX_TEST_EQ(hpx::init(argc, argv, params), 0);
    return hpx::util::report_errors();
}
