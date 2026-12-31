//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// trace_from_creation (model/model.hpp): a model that is created turns the
// recording on, where it lives and where it was asked for; one that can't be
// created leaves it off. With two localities, the model lives on the other one,
// and only then does the test tell what the two do apart: here, both turn on the
// same recording.
// Without Tracy, HPX says that it always records, and only the calls are tested.

#include <hpx/hpx.hpp>
#include <hpx/hpx_main.hpp>
#include <hpx/modules/testing.hpp>
#include <hpx/modules/tracing.hpp>

#include "model/language_model_options.hpp"
#include "model/model.hpp"

#include <cstddef>
#include <cstdint>
#include <exception>

namespace {

    void enable(bool const on)
    {
        hpx::tracing::enable_tracing(on);
    }

    bool is_enabled()
    {
        return hpx::tracing::is_tracing_enabled();
    }

    // whether this HPX can leave anything out
    bool can_disable()
    {
        enable(false);
        return !is_enabled();
    }
}    // namespace

HPX_PLAIN_ACTION(enable, enable_action)
HPX_PLAIN_ACTION(is_enabled, is_enabled_action)

namespace {

    void test_model(hpx::id_type const& where)
    {
        bool const recorded = !can_disable();
        hpx::async<enable_action>(where, false).get();

        // no language model has this file, nor can one be created without
        // llama.cpp
        agents::language_model_options nowhere;
        nowhere.path = "/nowhere/model.gguf";
        agents::model failed = hpx::new_<agents::model>(
            hpx::named_target(where, hpx::find_root_locality()), nowhere);
        agents::trace_from_creation(failed);
        bool thrown = false;
        try
        {
            failed.get_id();
        }
        catch (std::exception const&)
        {
            thrown = true;
        }
        HPX_TEST(thrown);
        HPX_TEST_EQ(is_enabled(), recorded);
        HPX_TEST_EQ(hpx::async<is_enabled_action>(where).get(), recorded);

        agents::model const created = hpx::new_<agents::model>(
            hpx::named_target(where, hpx::find_root_locality()), std::size_t(1),
            std::int64_t(0));
        agents::trace_from_creation(created);
        created.wait();
        HPX_TEST(hpx::async<is_enabled_action>(where).get());

        // The continuation may run a little after the end of the wait above
        while (!is_enabled())
            hpx::this_thread::yield();
        created.stop().get();
    }
}    // namespace

int main()
{
    test_model(hpx::find_all_localities().back());
    return hpx::util::report_errors();
}
