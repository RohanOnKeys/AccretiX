//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// HPX performance counters for the model: how soon it answers, and how fast.
// README.md lists them.
//
// The model may live on a locality that starts after --hpx:print-counter has
// looked for its counters, and that is replaced if it is lost. So the counters
// are on locality 0, which creates all models: when one is read, it asks the
// model there is now, and adds what the models before it have done. Nothing is
// sent while nobody reads them.

#pragma once

#include "agents/export_definitions.hpp"
#include "model/model.hpp"

namespace agents {

    // Registers the counters, on locality 0. For
    // hpx::register_pre_startup_function, as HPX creates the counters of its
    // command line before hpx_main runs.
    ACCRETIX_EXPORT void install_model_counters();

    // From now on, the counters are those of this model, and the last known
    // numbers of the one before it. Doesn't wait until the model is there.
    ACCRETIX_EXPORT void count_model(model const& m);

    // Asks the model for its numbers a last time, and lets go of it: HPX prints
    // counters after the locality of the model has ended. Once no other model
    // is created any more, before that locality ends and a device is closed.
    ACCRETIX_EXPORT void finish_model_counts();
}    // namespace agents
