//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The choice between importing a conversation from the KV store and computing
// it again, from given times

#include <hpx/modules/testing.hpp>

#include "model/kv_costs.hpp"

namespace {

    agents::kv_costs costs(double const import_us, double const compute_us)
    {
        agents::kv_costs c;
        c.importing.add(600, 600 * import_us);
        c.computing.add(600, 600 * compute_us);
        return c;
    }

    void test_choice()
    {
        // an import as long as a time is missing
        agents::kv_costs c;
        HPX_TEST(!c.compute_again(600, 0));
        c.importing.add(600, 1e6);
        HPX_TEST(!c.compute_again(600, 0));
        c = {};
        c.computing.add(600, 1);
        HPX_TEST(!c.compute_again(600, 0));

        HPX_TEST(costs(2, 1).compute_again(600, 0));
        HPX_TEST(!costs(1, 2).compute_again(600, 0));

        // the shared tokens are imported, but not computed
        HPX_TEST(!costs(1, 2).compute_again(600, 200));
        HPX_TEST(costs(1, 2).compute_again(600, 400));
        HPX_TEST(costs(1, 2).compute_again(600, 600));
    }

    // After a change of the speed, the new one counts soon
    void test_changed_speed()
    {
        agents::kv_costs c = costs(1, 2);
        for (int i = 0; i != 100; ++i)
            c.importing.add(600, 600);
        HPX_TEST(!c.compute_again(600, 0));

        int conversations = 0;
        for (; !c.compute_again(600, 0) && conversations != 100;
            ++conversations)
            c.importing.add(600, 600 * 4);
        HPX_TEST_LT(conversations, 5);
    }

    // An import is tried again, sooner if the times are close
    int conversations_until_import(agents::kv_costs c)
    {
        int n = 0;
        for (; c.compute_again(600, 0) && n != 1000; ++n)
            c.expect_faster_import();
        return n;
    }
    void test_tried_again()
    {
        HPX_TEST_EQ(conversations_until_import(costs(1, 2)), 0);
        HPX_TEST_EQ(conversations_until_import(costs(2, 1)), 14);
        HPX_TEST_EQ(conversations_until_import(costs(10, 1)), 45);
    }
}    // namespace

int main()
{
    test_choice();
    test_changed_speed();
    test_tried_again();
    return hpx::util::report_errors();
}
