//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Small helpers for HPX futures

#pragma once

#include <hpx/modules/futures.hpp>

namespace agents {

    // A future of the value of a shared future, for instance to return it
    // from an action, which can't return a shared future
    template <typename T>
    hpx::future<T> unshare(hpx::shared_future<T> const& f)
    {
        return f.then(hpx::launch::sync,
            [](hpx::shared_future<T> const& ready) { return ready.get(); });
    }
}    // namespace agents
