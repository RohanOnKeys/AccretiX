//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "model/device_times.hpp"

#include "model/model_counts.hpp"

// llama.cpp
#include "ggml-backend.h"
#include "ggml-tensix.h"

namespace agents::detail {

    device_times::device_times()
      : device_(ggml_backend_dev_by_name("Tensix"))
    {
        if (device_ != nullptr)
        {
            get_times_ = reinterpret_cast<ggml_backend_tensix_get_times_t>(
                ggml_backend_reg_get_proc_address(
                    ggml_backend_dev_backend_reg(device_),
                    "ggml_backend_tensix_get_times"));
        }
        before_ = now();
    }

    device_counts device_times::get() const
    {
        ggml_backend_tensix_times const t = now();
        return {.preparing_ns = t.preparing_ns - before_.preparing_ns,
            .sending_ns = t.sending_ns - before_.sending_ns,
            .waiting_ns = t.waiting_ns - before_.waiting_ns,
            .reading_ns = t.reading_ns - before_.reading_ns,
            .on_host_ns = t.on_host_ns - before_.on_host_ns,
            .copying_ns = t.copying_ns - before_.copying_ns,
            .lists = t.lists - before_.lists,
            .singles = t.singles - before_.singles,
            .on_host = t.on_host - before_.on_host};
    }

    ggml_backend_tensix_times device_times::now() const
    {
        ggml_backend_tensix_times t = {};
        if (get_times_ != nullptr)
            get_times_(device_, &t);
        return t;
    }
}    // namespace agents::detail
