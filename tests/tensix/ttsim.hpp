//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// What the tests of the Tensix cores share: the pool of simulated cores, the
// main function with the option --ttsim, the choice of the Tensix side, and the
// counts of the calls.

#pragma once

#include <hpx/hpx_init.hpp>
#include <hpx/modules/async_tensix.hpp>
#include <hpx/modules/program_options.hpp>
#include <hpx/modules/testing.hpp>

#include "tensix/kernel_statistics.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace agents::test {

    namespace htx = hpx::tensix::experimental;

    // The pool of this locality, with the given cores of a card simulated by
    // ttsim. The end of its scope, on an HPX thread, stops the cores.
    class ttsim_pool
    {
    public:
        ttsim_pool(std::string const& library,
            std::vector<std::pair<unsigned, unsigned>> share)
        {
            htx::pool_options options;
            options.where = htx::pool_options::kind::ttsim;
            options.ttsim_library = library;
            options.share = std::move(share);
            pool_ = std::make_shared<htx::core_pool>(options);
            htx::set_local_pool(pool_);
        }

        ~ttsim_pool()
        {
            htx::set_local_pool(nullptr);
        }

        ttsim_pool(ttsim_pool const&) = delete;
        ttsim_pool(ttsim_pool&&) = delete;
        ttsim_pool& operator=(ttsim_pool const&) = delete;
        ttsim_pool& operator=(ttsim_pool&&) = delete;

        htx::core_pool* operator->() const noexcept
        {
            return pool_.get();
        }

    private:
        std::shared_ptr<htx::core_pool> pool_;
    };

    // Always the Tensix side
    struct tensix_hint
    {
        tensix::choice operator()(tensix::kernel_statistics::times const&) const
        {
            return {tensix::side::tensix, tensix::reason::measured};
        }
    };

    // Counts the calls of kernels on this locality since it was created, those
    // on one side for one reason
    class call_counter
    {
    public:
        std::size_t operator()(
            tensix::side const where, tensix::reason const why) const
        {
            auto const i = static_cast<std::size_t>(where);
            auto const k = static_cast<std::size_t>(why);
            return tensix::this_locality_statistics().counts()[i][k] -
                before_[i][k];
        }

    private:
        tensix::kernel_statistics::counts_type const before_ =
            tensix::this_locality_statistics().counts();
    };

    // The main function of a test: runs it on an HPX thread, with the option
    // --ttsim=<libttsim_bh.so> and the given ones. Returns the exit code.
    inline int run_ttsim_test(int argc, char* argv[],
        std::function<void(hpx::program_options::variables_map const&)> test,
        hpx::program_options::options_description const& more =
            hpx::program_options::options_description())
    {
        hpx::program_options::options_description desc;
        desc.add_options()("ttsim",
            hpx::program_options::value<std::string>()->required(),
            "libttsim_bh.so");
        desc.add(more);

        hpx::init_params params;
        params.desc_cmdline = desc;
        auto const run = [&](hpx::program_options::variables_map& vm) {
            test(vm);
            return hpx::finalize();
        };
        HPX_TEST_EQ(hpx::init(run, argc, argv, params), 0);
        return hpx::util::report_errors();
    }
}    // namespace agents::test
