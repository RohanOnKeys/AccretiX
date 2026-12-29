//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "model/weights_source.hpp"

#include <hpx/modules/actions.hpp>
#include <hpx/modules/distribution_policies.hpp>
#include <hpx/modules/runtime_components.hpp>
#include <hpx/modules/runtime_distributed.hpp>
#include <hpx/modules/runtime_local.hpp>
#include <hpx/modules/serialization.hpp>

#include "agents/buffer.hpp"
#include "model/weights_file.hpp"

#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

HPX_REGISTER_COMPONENT(
    hpx::components::component<agents::server::weights_source>,
    agents_weights_source)
HPX_REGISTER_ACTION(agents::server::weights_source::info_action,
    agents_weights_source_info_action)
HPX_REGISTER_ACTION(agents::server::weights_source::read_action,
    agents_weights_source_read_action)

namespace agents {

    namespace server {

        weights_source::weights_source(std::string model, std::string converted)
          : model_path_(std::move(model))
          , converted_path_(std::move(converted))
        {
            open();
        }

        void weights_source::open()
        {
            model_ = input_file(model_path_);
            info_.metadata = read_gguf_metadata(model_);
            if (converted_path_.empty())
                return;
            converted_ = input_file(converted_path_);
            info_.converted = read_converted_tensors(
                converted_, info_.metadata, model_.size());
        }

        // An exception while HPX receives the component would end the program
        void weights_source::open_moved() noexcept
        {
            try
            {
                open();
            }
            catch (std::exception const& e)
            {
                error_ = e.what();
            }
        }

        void weights_source::check() const
        {
            if (!error_.empty())
                throw std::runtime_error(error_);
        }

        weights_info weights_source::info() const
        {
            check();
            return info_;
        }

        buffer<char> weights_source::read(weights_kind const kind,
            std::uint64_t const offset, std::uint64_t const size) const
        {
            check();

            // Reading from a disk blocks, which HPX's worker threads shouldn't
            return hpx::run_as_os_thread([&]() {
                return (kind == weights_kind::gguf ? model_ : converted_)
                    .read(offset, size);
            }).get();
        }
    }    // namespace server

    weights_source create_weights_source(hpx::id_type const& where,
        std::string const& model, std::string const& converted)
    {
        weights_source source = hpx::new_<server::weights_source>(
            hpx::named_target(where, hpx::find_root_locality()), model,
            converted);
        source.get_id();    // throws the constructor's error
        return source;
    }
}    // namespace agents
