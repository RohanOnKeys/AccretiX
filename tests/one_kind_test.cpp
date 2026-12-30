//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// With only one kind of agents there is nothing to split a question for: there
// is no coordinator. CTest disables the plugin of the plate for this test. The
// test definitions has two kinds, and a coordinator.

#include <hpx/hpx.hpp>
#include <hpx/hpx_main.hpp>
#include <hpx/modules/testing.hpp>

#include "agents/coordinator.hpp"
#include "agents/definition.hpp"

#include <cstddef>
#include <string>

int main()
{
    auto const& all = agents::all_definitions();
    HPX_TEST_EQ(all.size(), std::size_t(1));
    if (!all.empty())
        HPX_TEST_EQ(std::string(all.front()->name), std::string("rod"));
    HPX_TEST(agents::find_definition(agents::coordinator_name) == nullptr);

    return hpx::util::report_errors();
}
