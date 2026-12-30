//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "model/load_weights.hpp"

#include <hpx/modules/async_local.hpp>
#include <hpx/modules/format.hpp>
#include <hpx/modules/futures.hpp>

#include "agents/buffer.hpp"
#include "model/weights_file.hpp"
#include "model/weights_source.hpp"

// llama.cpp: the model
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace agents::detail {

    namespace {

        // A piece of a tensor in one parcel, and how many of them are asked for
        // ahead, so that the next one is there when the device has taken the
        // last one. A node of the card has 4 GB of memory.
        constexpr std::size_t piece_size = std::size_t(8) << 20;
        constexpr std::size_t pieces_ahead = 4;

        // The pieces in which tiles are read back from the device. Smaller, as
        // the first and the last one of a tensor are handled on one core only.
        constexpr std::size_t checked_piece_size = std::size_t(1) << 20;

        // The state of load_model that llama.cpp's callback gets
        class loader
        {
        public:
            loader(weights_source const& source, tile_functions const& tiles)
              : source_(source)
              , tiles_(tiles)
              , info_(source.info().get())
              , metadata_(gguf_init_from_buffer(info_.metadata.data(),
                              info_.metadata.size(),
                              {.no_alloc = true, .ctx = nullptr}),
                    &gguf_free)
            {
                if (!metadata_)
                {
                    throw std::runtime_error(
                        "the metadata of the weights source aren't readable");
                }
                for (converted_tensor const& t : info_.converted)
                    converted_.emplace(t.name, &t);
            }

            gguf_context* metadata() const noexcept
            {
                return metadata_.get();
            }

            loaded_weights const& loaded() const noexcept
            {
                return loaded_;
            }

            void load(ggml_tensor* const tensor)
            {
                used_.insert(ggml_get_name(tensor));
                if (!load_tiles(tensor))
                    load_values(tensor);
            }

            // llama.cpp has made its model from the metadata. A tensor that it
            // didn't want means that they don't fit together, for instance if
            // the number of layers is wrong.
            void check_all_used() const
            {
                for (std::int64_t id = 0;
                    id != gguf_get_n_tensors(metadata_.get()); ++id)
                {
                    char const* const name =
                        gguf_get_tensor_name(metadata_.get(), id);
                    if (!used_.contains(name))
                    {
                        throw std::runtime_error(hpx::util::format(
                            "the model doesn't use the tensor {} of its file",
                            name));
                    }
                }
            }

        private:
            // Gets the bytes piece by piece and in order: f(offset, piece)
            template <typename F>
            void for_each_piece(weights_kind const kind,
                std::uint64_t const offset, std::size_t const size,
                std::size_t const piece, F const& f) const
            {
                std::deque<hpx::future<buffer<char>>> under_way;
                std::size_t asked = 0;
                for (std::size_t done = 0; done != size;)
                {
                    while (asked != size && under_way.size() != pieces_ahead)
                    {
                        std::size_t const n = (std::min) (piece, size - asked);
                        under_way.push_back(
                            source_.read(kind, offset + asked, n));
                        asked += n;
                    }
                    buffer<char> const data = under_way.front().get();
                    under_way.pop_front();
                    f(done, data);
                    done += data.size();
                }
            }

            bool load_tiles(ggml_tensor const* const tensor)
            {
                if (!tiles_.size || !tiles_.set)
                    return false;
                std::size_t page = 0;
                std::size_t const size = tiles_.size(tensor, &page);
                auto const it = converted_.find(ggml_get_name(tensor));
                if (size == 0 || page == 0 || it == converted_.end())
                    return false;

                // The file has other tiles than this device wants: it converts
                // the values itself
                converted_tensor const& t = *it->second;
                if (t.size != size ||
                    t.type != static_cast<std::uint32_t>(tensor->type) ||
                    t.rows != static_cast<std::uint64_t>(tensor->ne[0]) ||
                    t.columns != static_cast<std::uint64_t>(tensor->ne[1]))
                {
                    return false;
                }

                // whole tiles, whose sizes are multiples of the 8 bytes that
                // the checksum needs
                auto const whole_tiles = [page](std::size_t const bytes) {
                    return (std::max) (bytes / page, std::size_t(1)) * page;
                };
                std::size_t const piece = whole_tiles(piece_size);
                if (has_tiles(tensor, t, whole_tiles(checked_piece_size)))
                {
                    loaded_.kept += size;
                    return true;
                }

                weights_checksum sum;
                for_each_piece(weights_kind::converted, t.offset, size, piece,
                    [&](std::size_t const at, buffer<char> const& data) {
                        sum.add(data.data(), data.size());
                        if (!tiles_.set(tensor, at, data.size(), data.data()))
                        {
                            throw std::runtime_error(hpx::util::format(
                                "the device doesn't take the tiles of {}",
                                t.name));
                        }
                    });
                if (sum.value() != t.checksum)
                {
                    throw std::runtime_error(hpx::util::format(
                        "the tiles of {} are damaged", t.name));
                }
                loaded_.tiles += size;
                return true;
            }

            // Whether the device has the right tiles already. The tensors come
            // in the same order each time, so the first one that is wrong is
            // where an earlier model has stopped loading, or it had other
            // weights: reading the ones after it would only take time.
            bool has_tiles(ggml_tensor const* const tensor,
                converted_tensor const& t, std::size_t const piece)
            {
                if (!tiles_.get || !may_have_tiles_)
                    return false;

                // One piece is read while another core adds the one before to
                // the checksum. That task owns all it uses: this function
                // doesn't have to wait for it if reading fails.
                std::size_t const size = t.size;
                std::size_t const largest = (std::min) (piece, size);
                auto const sum = std::make_shared<weights_checksum>();
                buffer<char> data(largest);
                hpx::future<buffer<char>> added =
                    hpx::make_ready_future(buffer<char>(largest));
                for (std::size_t at = 0; at != size;)
                {
                    std::size_t const n = (std::min) (piece, size - at);
                    if (!tiles_.get(tensor, at, n, data.data()))
                    {
                        may_have_tiles_ = false;
                        return false;
                    }
                    buffer<char> free = added.get();
                    added =
                        hpx::async([sum, n, read = std::move(data)]() mutable {
                            sum->add(read.data(), n);
                            return std::move(read);
                        });
                    data = std::move(free);
                    at += n;
                }
                added.get();
                may_have_tiles_ = sum->value() == t.checksum;
                return may_have_tiles_;
            }

            void load_values(ggml_tensor* const tensor)
            {
                gguf_context const* const file = metadata_.get();
                std::int64_t const id =
                    gguf_find_tensor(file, ggml_get_name(tensor));
                std::size_t const size = ggml_nbytes(tensor);
                if (id < 0 || gguf_get_tensor_size(file, id) != size ||
                    gguf_get_tensor_type(file, id) != tensor->type)
                {
                    throw std::runtime_error(
                        hpx::util::format("the model's file doesn't have the "
                                          "tensor {} as llama.cpp wants it",
                            ggml_get_name(tensor)));
                }
                std::uint64_t const offset = gguf_get_data_offset(file) +
                    gguf_get_tensor_offset(file, id);

                // A device that converts the values wants them all at once
                if (ggml_backend_buffer_is_host(tensor->buffer))
                {
                    for_each_piece(weights_kind::gguf, offset, size, piece_size,
                        [&](std::size_t const at, buffer<char> const& data) {
                            ggml_backend_tensor_set(
                                tensor, data.data(), at, data.size());
                        });
                }
                else
                {
                    buffer<char> all(size);
                    for_each_piece(weights_kind::gguf, offset, size, piece_size,
                        [&](std::size_t const at, buffer<char> const& data) {
                            std::ranges::copy(data, all.data() + at);
                        });
                    ggml_backend_tensor_set(tensor, all.data(), 0, size);
                }
                loaded_.values += size;
            }

            weights_source const& source_;
            tile_functions const& tiles_;
            weights_info const info_;
            std::unique_ptr<gguf_context, decltype(&gguf_free)> const metadata_;
            std::map<std::string, converted_tensor const*> converted_;
            std::set<std::string> used_;    // the tensors that were loaded
            loaded_weights loaded_;
            bool may_have_tiles_ = true;    // see has_tiles
        };

        // What llama.cpp's callback gets: it reports exceptions only in its log
        struct loading
        {
            loader& weights;
            std::exception_ptr error;
        };
    }    // namespace

    tile_functions device_tile_functions()
    {
        ggml_backend_reg_t const tensix = ggml_backend_reg_by_name("Tensix");
        if (tensix == nullptr)
            return {};
        using size_function = std::size_t(ggml_tensor const*, std::size_t*);
        using set_function =
            bool(ggml_tensor const*, std::size_t, std::size_t, void const*);
        using get_function =
            bool(ggml_tensor const*, std::size_t, std::size_t, void*);
        return {
            reinterpret_cast<size_function*>(ggml_backend_reg_get_proc_address(
                tensix, "ggml_backend_tensix_weight_tiles_size")),
            reinterpret_cast<set_function*>(ggml_backend_reg_get_proc_address(
                tensix, "ggml_backend_tensix_set_weight_tiles")),
            reinterpret_cast<get_function*>(ggml_backend_reg_get_proc_address(
                tensix, "ggml_backend_tensix_get_weight_tiles"))};
    }

    llama_model_ptr load_model(weights_source const& source,
        llama_model_params params, tile_functions const& tiles,
        loaded_weights* const loaded)
    {
        // Otherwise llama.cpp makes optional tensors that the model doesn't
        // have
        params.only_listed = true;
        loader weights(source, tiles);
        loading state{weights, nullptr};
        llama_model_ptr model(llama_model_init_from_user(
            weights.metadata(),
            [](ggml_tensor* tensor, void* data) {
                auto& s = *static_cast<loading*>(data);
                try
                {
                    s.weights.load(tensor);
                }
                catch (...)
                {
                    s.error = std::current_exception();
                    throw;    // ends the loading
                }
            },
            &state, params));
        if (state.error)
            std::rethrow_exception(state.error);
        if (!model)
        {
            throw std::runtime_error(
                "can't make a model from the weights source");
        }
        weights.check_all_used();
        if (loaded != nullptr)
            *loaded = weights.loaded();
        return model;
    }
}    // namespace agents::detail
