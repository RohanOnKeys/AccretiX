//  Copyright (c) 2026-2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include "model/weights_source.hpp"

// llama.cpp: the model
#include "ggml.h"
#include "llama-cpp.h"
#include "llama.h"

#include "model/device_holder.hpp"

#include <cstddef>
#include <functional>
#include <vector>

namespace agents::detail {

    // How a device takes weights as the tiles it keeps them in. The functions
    // are those of llama.cpp's Tensix backend, see ggml-tensix.h.
    struct tile_functions
    {
        // the size of a tensor's tiles, and of one of them in *page_size; 0 if
        // the device doesn't keep the tensor so
        std::function<std::size_t(ggml_tensor const*, std::size_t* page_size)>
            size;

        // Copy whole tiles to the device, and back from it; false if that isn't
        // possible. Called from one thread at a time. Without get, all tiles
        // are sent.
        std::function<bool(ggml_tensor const*, std::size_t offset,
            std::size_t size, void const* data)>
            set;
        std::function<bool(ggml_tensor const*, std::size_t offset,
            std::size_t size, void* data)>
            get;

        // All tensors of the same buffer, in the order in which load_model is
        // asked for them, and where the tiles of one of them are in the
        // device's memory, as a list with one entry or none. Empty functions:
        // nobody else can write the tiles there.
        std::function<std::vector<ggml_tensor const*>(ggml_tensor const*)>
            of_buffer = {};
        std::function<device_weights(ggml_tensor const*)> place = {};
    };

    // Has another program write tiles into the device's memory, see
    // held_device.hpp. Returns whether all of them are there.
    using tile_writer = std::function<bool(device_weights const&)>;

    // Those of the device in this process; empty if it has none
    tile_functions device_tile_functions();

    // How many bytes of the weights went to the model, and in which form
    struct loaded_weights
    {
        std::size_t tiles = 0;
        std::size_t values = 0;
        std::size_t kept = 0;       // not sent: the device had these tiles
        std::size_t written = 0;    // not sent: see tile_writer
    };

    // Makes a model whose weights come from the source: as tiles, if the
    // device takes them and the source has them, otherwise as ggml's values,
    // which the device converts if it has to. Throws if that fails.
    //
    // A device that stays open when a model ends still has its tiles, and the
    // next model of the same file gets the same places for them. Those whose
    // checksums are right aren't sent again.
    //
    // If others are needed, write is asked once for all that are left of the
    // tensor's buffer. What it has written is checked in the same way.
    llama_model_ptr load_model(weights_source const& source,
        llama_model_params params, tile_functions const& tiles,
        loaded_weights* loaded = nullptr, tile_writer write = {});
}    // namespace agents::detail
