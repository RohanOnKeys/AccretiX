//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include "model/model_counts.hpp"

// llama.cpp
#include "ggml-backend.h"
#include "ggml-tensix.h"

namespace agents::detail {

    // What llama.cpp's backend for the Tensix cores has done since this object
    // was made, without the loading of the weights if that came before. All
    // zeros without that backend.
    class device_times
    {
    public:
        device_times();

        // At any time, also while the backend computes
        device_counts get() const;

    private:
        // see ggml-tensix.h. All zeros without the backend
        ggml_backend_tensix_times now() const;

        ggml_backend_dev_t device_;
        ggml_backend_tensix_get_times_t get_times_ = nullptr;
        ggml_backend_tensix_times before_;
    };
}    // namespace agents::detail
