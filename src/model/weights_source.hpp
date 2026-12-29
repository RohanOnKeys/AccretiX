//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include <hpx/config.hpp>
#include <hpx/modules/actions_base.hpp>
#include <hpx/modules/async_distributed.hpp>
#include <hpx/modules/components.hpp>
#include <hpx/modules/components_base.hpp>
#include <hpx/modules/futures.hpp>
#include <hpx/modules/naming_base.hpp>
#include <hpx/modules/runtime_components.hpp>
#include <hpx/modules/runtime_distributed.hpp>
#include <hpx/modules/serialization.hpp>

#include "agents/buffer.hpp"
#include "model/weights_file.hpp"

#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>

namespace agents {

    // The files that a weights source has
    enum class weights_kind : std::uint8_t
    {
        gguf,        // the model, with ggml's values
        converted    // the tiles of the Tensix cores
    };

    namespace server {

        // The weights of a language model, on a host that has the files. A
        // model's locality gets them from here (model/load_weights.hpp), at
        // the start and when it replaces a model that was lost: it needs no
        // files of its own. With a file of converted weights a model on the
        // Tensix cores gets the tiles as they are, and the slow cores of the
        // card's nodes don't convert anything.
        //
        // It only reads, so any number of models can use it at a time.
        struct weights_source
          : hpx::components::migration_support<
                hpx::components::component_base<weights_source>>
        {
            weights_source() = default;

            // see create_weights_source
            weights_source(std::string model, std::string converted);

            // see the client below
            weights_info info() const;
            buffer<char> read(weights_kind kind, std::uint64_t offset,
                std::uint64_t size) const;

            HPX_DEFINE_COMPONENT_ACTION(weights_source, info)
            HPX_DEFINE_COMPONENT_ACTION(weights_source, read)

            // For the migration, to a locality that has the same files. If it
            // doesn't, the source reports that when it is asked.
            weights_source(weights_source&& rhs) = default;
            weights_source& operator=(weights_source&&) = delete;

            template <typename Archive>
            void serialize(Archive& ar, unsigned)
            {
                ar & model_path_ & converted_path_;
                if constexpr (std::is_same_v<Archive,
                                  hpx::serialization::input_archive>)
                    open_moved();
            }

        private:
            void open();
            void open_moved() noexcept;
            void check() const;

            std::string model_path_;
            std::string converted_path_;
            std::string error_;    // why it has no files after a migration
            input_file model_;
            input_file converted_;
            weights_info info_;
        };
    }    // namespace server

    // The client: refers to the source on any locality, and can be copied
    // freely
    class weights_source
      : public hpx::components::client_base<weights_source,
            server::weights_source>
    {
        using base_type = hpx::components::client_base<weights_source,
            server::weights_source>;

    public:
        weights_source() = default;
        weights_source(hpx::future<hpx::id_type>&& id)
          : base_type(std::move(id))
        {
        }
        explicit weights_source(hpx::id_type const& id)
          : base_type(id)
        {
        }

        hpx::future<weights_info> info() const
        {
            return hpx::async<server::weights_source::info_action>(
                this->get_id());
        }

        // Bytes of one of the files. The future holds an error if the file
        // doesn't have them.
        hpx::future<buffer<char>> read(
            weights_kind kind, std::uint64_t offset, std::uint64_t size) const
        {
            return hpx::async<server::weights_source::read_action>(
                this->get_id(), kind, offset, size);
        }
    };

    // Creates a source on the given locality, with its id managed on locality
    // 0. Throws if a file can't be read, or if they don't belong together.
    //
    // \param model      the GGUF file
    // \param converted  the file that llama-tensix-weights has made from it;
    //                   empty: none
    weights_source create_weights_source(hpx::id_type const& where,
        std::string const& model, std::string const& converted = {});
}    // namespace agents

HPX_REGISTER_ACTION_DECLARATION(agents::server::weights_source::info_action,
    agents_weights_source_info_action)
HPX_REGISTER_ACTION_DECLARATION(agents::server::weights_source::read_action,
    agents_weights_source_read_action)
