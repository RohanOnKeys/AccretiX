//  Copyright (c) 2026-2027 TheHPXProject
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
#include "ggml-tensix.h"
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
#include <vector>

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
            loader(weights_source const& source, tile_functions const& tiles,
                tile_writer write)
              : source_(source)
              , tiles_(tiles)
              , write_(std::move(write))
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

            // The tiles for this tensor in the source, and the size of one of
            // them; nullptr if the device doesn't keep it so, or if the file
            // has other tiles than this device wants: it converts the values
            // itself then
            converted_tensor const* tiles_of(
                ggml_tensor const* const tensor, std::size_t& page) const
            {
                if (!tiles_.size || !tiles_.set)
                    return nullptr;
                page = 0;
                std::size_t const size = tiles_.size(tensor, &page);
                auto const it = converted_.find(ggml_get_name(tensor));
                if (size == 0 || page == 0 || it == converted_.end())
                    return nullptr;

                converted_tensor const& t = *it->second;
                if (t.size != size ||
                    t.type != static_cast<std::uint32_t>(tensor->type) ||
                    t.rows != static_cast<std::uint64_t>(tensor->ne[0]) ||
                    t.columns != static_cast<std::uint64_t>(tensor->ne[1]))
                {
                    return nullptr;
                }
                return &t;
            }

            // Has the tiles of this tensor and of all that follow it in its
            // buffer written into the device's memory. Returns whether they are
            // there.
            bool written_by_other(ggml_tensor const* const tensor)
            {
                // without get, nobody could check them
                if (!write_ || !tiles_.get || !tiles_.of_buffer ||
                    !tiles_.place || asked_for_.contains(tensor->buffer))
                {
                    return false;
                }
                asked_for_.insert(tensor->buffer);

                device_weights all;
                std::vector<ggml_tensor const*> const tensors =
                    tiles_.of_buffer(tensor);
                for (auto it = std::ranges::find(tensors, tensor);
                    it != tensors.end(); ++it)
                {
                    std::size_t page = 0;
                    converted_tensor const* const t = tiles_of(*it, page);
                    if (t == nullptr)
                        continue;
                    device_weights one = tiles_.place(*it);
                    if (one.tensors.size() != 1 ||
                        one.tensors.front().page_size != page ||
                        one.tensors.front().pages * page != t->size)
                    {
                        continue;
                    }
                    one.tensors.front().offset = t->offset;
                    if (all.tensors.empty())
                    {
                        all = std::move(one);
                    }
                    else if (one.banks == all.banks &&
                        one.free_begin == all.free_begin &&
                        one.free_end == all.free_end)
                    {
                        all.tensors.push_back(one.tensors.front());
                    }
                }
                return !all.tensors.empty() && write_(all);
            }

            bool load_tiles(ggml_tensor const* const tensor)
            {
                std::size_t page = 0;
                converted_tensor const* const found = tiles_of(tensor, page);
                if (found == nullptr)
                    return false;
                converted_tensor const& t = *found;
                std::size_t const size = t.size;

                // whole tiles, whose sizes are multiples of the 8 bytes that
                // the checksum needs
                auto const whole_tiles = [page](std::size_t const bytes) {
                    return (std::max) (bytes / page, std::size_t(1)) * page;
                };
                std::size_t const piece = whole_tiles(piece_size);
                std::size_t const checked = whole_tiles(checked_piece_size);
                bool there = has_tiles(tensor, t, checked);
                written_ = written_ && asked_for_.contains(tensor->buffer);
                if (!there && written_by_other(tensor))
                {
                    written_ = true;
                    may_have_tiles_ = true;
                    there = has_tiles(tensor, t, checked);
                }
                if (there)
                {
                    (written_ ? loaded_.written : loaded_.kept) += size;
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
            tile_writer const write_;
            std::set<ggml_backend_buffer_t> asked_for_;    // see write_
            bool written_ = false;    // write_ has written tiles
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

        tile_functions result = {
            reinterpret_cast<size_function*>(ggml_backend_reg_get_proc_address(
                tensix, "ggml_backend_tensix_weight_tiles_size")),
            reinterpret_cast<set_function*>(ggml_backend_reg_get_proc_address(
                tensix, "ggml_backend_tensix_set_weight_tiles")),
            reinterpret_cast<get_function*>(ggml_backend_reg_get_proc_address(
                tensix, "ggml_backend_tensix_get_weight_tiles"))};

        // An engine before llama.cpp#61 doesn't have these two
        auto const of_buffer =
            reinterpret_cast<ggml_backend_tensix_tensors_of_buffer_t>(
                ggml_backend_reg_get_proc_address(
                    tensix, "ggml_backend_tensix_tensors_of_buffer"));
        auto const place = reinterpret_cast<ggml_backend_tensix_weight_place_t>(
            ggml_backend_reg_get_proc_address(
                tensix, "ggml_backend_tensix_weight_place"));
        if (of_buffer == nullptr || place == nullptr)
            return result;

        result.of_buffer = [of_buffer](ggml_tensor const* const tensor) {
            std::vector<ggml_tensor const*> tensors(
                of_buffer(tensor, nullptr, 0));
            of_buffer(tensor, tensors.data(), tensors.size());
            return tensors;
        };
        result.place = [place](ggml_tensor const* const tensor) {
            device_weights found;
            ggml_backend_tensix_place p = {};
            if (place(tensor, &p))
            {
                found = {.banks = p.n_banks,
                    .free_begin = p.free_begin,
                    .free_end = p.free_end,
                    .tensors = {{.page_size = p.page_size,
                        .pages = p.n_pages,
                        .address = p.first_page}}};
            }
            return found;
        };
        return result;
    }

    llama_model_ptr load_model(weights_source const& source,
        llama_model_params params, tile_functions const& tiles,
        loaded_weights* const loaded, tile_writer write)
    {
        // Otherwise llama.cpp makes optional tensors that the model doesn't
        // have
        params.only_listed = true;
        loader weights(source, tiles, std::move(write));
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
