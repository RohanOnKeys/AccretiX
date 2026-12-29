//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include "agents/buffer.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace agents {

    // A tensor's tiles in a file of converted weights
    struct converted_tensor
    {
        std::string name;
        std::uint64_t rows = 0;       // ne[0]
        std::uint64_t columns = 0;    // ne[1]
        std::uint64_t offset = 0;     // in the file
        std::uint64_t size = 0;
        std::uint64_t checksum = 0;    // weights_checksum() of the tiles
        std::uint32_t type = 0;        // in the GGUF file, a ggml_type
        std::uint32_t form = 0;        // of the tiles
    };

    // What a model's locality needs before it asks for the weights
    struct weights_info
    {
        // the GGUF file up to its data: the metadata and the list of tensors
        buffer<char> metadata;
        // the tensors in the converted file, none without one
        std::vector<converted_tensor> converted;
    };

    // FNV-1a 64 over 8 bytes at a time, in the way of llama.cpp's tool
    // llama-tensix-weights. All pieces of the data but the last have to be
    // multiples of 8 bytes.
    class weights_checksum
    {
    public:
        void add(void const* data, std::size_t size) noexcept;

        std::uint64_t value() const noexcept
        {
            return value_;
        }

    private:
        std::uint64_t value_ = 0xcbf29ce484222325ull;
    };

    // A file that is only read, by any number of threads at the same time
    class input_file
    {
    public:
        input_file() = default;
        explicit input_file(std::string const& path);
        input_file(input_file&& rhs) noexcept;
        input_file& operator=(input_file&& rhs) noexcept;
        ~input_file();

        std::uint64_t size() const noexcept
        {
            return size_;
        }

        // Throws if the file doesn't have all of the bytes
        buffer<char> read(std::uint64_t offset, std::uint64_t size) const;

    private:
        std::string path_;
        std::uint64_t size_ = 0;
        int file_ = -1;
    };

    // The beginning of a GGUF file, up to its data
    buffer<char> read_gguf_metadata(input_file const& model);

    // The tensors of a file that llama-tensix-weights has written (its format
    // is in llama.cpp, ggml/src/ggml-tensix/weights.hpp). Throws if the file is
    // damaged, or if the model it was made from had other metadata, other
    // tensors or another size. It can't tell two models that differ only in the
    // values of their weights.
    std::vector<converted_tensor> read_converted_tensors(
        input_file const& converted, buffer<char> const& model_metadata,
        std::uint64_t model_size);
}    // namespace agents
