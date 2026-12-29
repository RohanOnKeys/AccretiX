//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "model/weights_file.hpp"

#include <hpx/modules/format.hpp>

#include "agents/buffer.hpp"

// llama.cpp: GGUF files
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace agents {

    // The integers of the files are little-endian and are copied as they are
    static_assert(std::endian::native == std::endian::little);

    namespace {

        [[noreturn]] void bad_file(std::string_view const why)
        {
            throw std::runtime_error(
                hpx::util::format("the converted weights: {}", why));
        }

        // Reads the header of a file of converted weights
        class header_reader
        {
        public:
            explicit header_reader(buffer<char> const& bytes)
              : bytes_(bytes)
            {
            }

            std::string_view take(std::size_t const size)
            {
                if (bytes_.size() - at_ < size)
                    bad_file("the header is cut off");
                std::string_view const taken(bytes_.data() + at_, size);
                at_ += size;
                return taken;
            }

            template <typename T>
            T get()
            {
                T value;
                std::memcpy(&value, take(sizeof(T)).data(), sizeof(T));
                return value;
            }

            std::size_t position() const noexcept
            {
                return at_;
            }

        private:
            buffer<char> const& bytes_;
            std::size_t at_ = 0;
        };

        std::uint64_t checksum_of(void const* data, std::size_t const size)
        {
            weights_checksum sum;
            sum.add(data, size);
            return sum.value();
        }
    }    // namespace

    void weights_checksum::add(
        void const* const data, std::size_t const size) noexcept
    {
        constexpr std::uint64_t prime = 0x100000001b3ull;
        auto const* const bytes = static_cast<unsigned char const*>(data);
        std::size_t const whole = size / 8 * 8;
        for (std::size_t i = 0; i != whole; i += 8)
        {
            std::uint64_t word;
            std::memcpy(&word, bytes + i, sizeof(word));
            value_ = (value_ ^ word) * prime;
            value_ ^= value_ >> 32;
        }
        std::for_each(bytes + whole, bytes + size,
            [this](unsigned char const b) { value_ = (value_ ^ b) * prime; });
    }

    input_file::input_file(std::string const& path)
      : path_(path)
      , file_(::open(path.c_str(), O_RDONLY | O_CLOEXEC))
    {
        struct ::stat status = {};
        if (file_ < 0 || ::fstat(file_, &status) != 0)
        {
            int const error = errno;
            if (file_ >= 0)
                ::close(file_);
            throw std::runtime_error(hpx::util::format(
                "can't open {}: {}", path, std::strerror(error)));
        }
        size_ = static_cast<std::uint64_t>(status.st_size);
    }

    input_file::input_file(input_file&& rhs) noexcept
      : path_(std::move(rhs.path_))
      , size_(std::exchange(rhs.size_, 0))
      , file_(std::exchange(rhs.file_, -1))
    {
    }

    input_file& input_file::operator=(input_file&& rhs) noexcept
    {
        std::swap(path_, rhs.path_);
        std::swap(size_, rhs.size_);
        std::swap(file_, rhs.file_);
        return *this;
    }

    input_file::~input_file()
    {
        if (file_ >= 0)
            ::close(file_);
    }

    buffer<char> input_file::read(
        std::uint64_t const offset, std::uint64_t const size) const
    {
        if (offset > size_ || size > size_ - offset)
        {
            throw std::out_of_range(hpx::util::format(
                "{} has no {} bytes at {}", path_, size, offset));
        }
        buffer<char> data(size);
        std::size_t done = 0;
        while (done != size)
        {
            ssize_t const n = ::pread(file_, data.data() + done, size - done,
                static_cast<off_t>(offset + done));
            if (n < 0 && errno == EINTR)
                continue;
            if (n <= 0)
            {
                throw std::runtime_error(hpx::util::format("can't read {}: {}",
                    path_, n == 0 ? "it got shorter" : std::strerror(errno)));
            }
            done += static_cast<std::size_t>(n);
        }
        return data;
    }

    buffer<char> read_gguf_metadata(input_file const& model)
    {
        // GGUF doesn't say how long the metadata is, llama.cpp finds it out
        // by reading them. The callback mustn't throw.
        gguf_reader_callback_t const read =
            [](void* file, void* to, std::uint64_t offset, std::size_t size) {
                try
                {
                    auto const& f = *static_cast<input_file const*>(file);
                    if (offset >= f.size())
                        return std::size_t(0);
                    buffer<char> const data = f.read(offset,
                        (std::min<std::uint64_t>) (size, f.size() - offset));
                    std::ranges::copy(data, static_cast<char*>(to));
                    return data.size();
                }
                catch (...)
                {
                    return std::size_t(0);
                }
            };
        std::unique_ptr<gguf_context, decltype(&gguf_free)> const context(
            gguf_init_from_callback(read, const_cast<input_file*>(&model),
                std::size_t(1) << 20, model.size(),
                {.no_alloc = true, .ctx = nullptr}),
            &gguf_free);
        if (!context)
            throw std::runtime_error("the model isn't a readable GGUF file");
        if (std::int64_t const id = gguf_find_key(context.get(), "split.count");
            id >= 0 &&
            gguf_get_kv_type(context.get(), id) == GGUF_TYPE_UINT16 &&
            gguf_get_val_u16(context.get(), id) > 1)
        {
            throw std::runtime_error(
                "the model is split into several files, which isn't supported");
        }
        return model.read(0, gguf_get_data_offset(context.get()));
    }

    std::vector<converted_tensor> read_converted_tensors(
        input_file const& converted, buffer<char> const& model_metadata,
        std::uint64_t const model_size)
    {
        // The header ends before the data, whose place is at 24
        constexpr std::uint64_t fixed_size = 48;
        constexpr std::uint64_t max_header = std::uint64_t(64) << 20;
        if (converted.size() < fixed_size)
            bad_file("the file is too short");
        std::uint64_t data_offset;
        std::memcpy(
            &data_offset, converted.read(24, 8).data(), sizeof(data_offset));
        if (data_offset < fixed_size || data_offset > max_header ||
            data_offset > converted.size())
        {
            bad_file("the header is damaged");
        }

        buffer<char> const bytes = converted.read(0, data_offset);
        header_reader header(bytes);
        if (header.take(8) != "TTWEIGHT")
            bad_file("this isn't such a file");
        if (auto const version = header.get<std::uint32_t>(); version != 1)
            bad_file(hpx::util::format("unknown format version {}", version));
        header.get<std::uint32_t>();    // banks: how the tensors are placed
        auto const model = header.get<std::uint64_t>();
        header.get<std::uint64_t>();    // data_offset
        auto const data_size = header.get<std::uint64_t>();
        auto const count = header.get<std::uint32_t>();
        header.get<std::uint32_t>();    // 0

        std::vector<converted_tensor> tensors;
        for (std::uint32_t i = 0; i != count; ++i)
        {
            converted_tensor t;
            t.name = header.take(header.get<std::uint32_t>());
            t.type = header.get<std::uint32_t>();
            t.form = header.get<std::uint32_t>();
            t.rows = header.get<std::uint64_t>();
            t.columns = header.get<std::uint64_t>();
            t.offset = header.get<std::uint64_t>();
            t.size = header.get<std::uint64_t>();
            t.checksum = header.get<std::uint64_t>();
            tensors.push_back(std::move(t));
        }
        std::size_t const checked = header.position();
        if (header.get<std::uint64_t>() != checksum_of(bytes.data(), checked))
            bad_file("the header is damaged");

        std::uint64_t const of_model[] = {
            checksum_of(model_metadata.data(), model_metadata.size()),
            model_size};
        if (model != checksum_of(of_model, sizeof(of_model)))
            bad_file("they were made from another model");

        if (data_size > converted.size() - data_offset)
            bad_file("the file is cut off");
        std::set<std::string> names;
        for (converted_tensor& t : tensors)
        {
            // A matrix has tiles of bfloat8_b (1), a vector those of bfloat16
            // (2). Other forms aren't tiles, though they can have their size.
            if (t.form != (t.columns > 1 ? 1u : 2u))
                bad_file(hpx::util::format("{} isn't in tiles", t.name));
            if (!names.insert(t.name).second)
                bad_file(hpx::util::format("{} is there twice", t.name));
            if (t.offset > data_size || t.size > data_size - t.offset)
                bad_file(hpx::util::format("{} isn't in the file", t.name));
            t.offset += data_offset;
        }
        return tensors;
    }
}    // namespace agents
