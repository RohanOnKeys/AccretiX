//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/modules/format.hpp>

#include "agents/agent_factory.hpp"
#include "agents/definition.hpp"

#include <algorithm>
#include <string>

namespace agents {

    agent_factory_base::~agent_factory_base() = default;

    namespace detail {

        std::string agent_config_data(definition const& d)
        {
            // A value of the configuration is one line: the description may
            // have several. The runtime expands $[...] and ${...} in values,
            // so a description must not have them.
            std::string description = d.description;
            std::ranges::replace(description, '\n', ' ');

            return hpx::util::format(
                "kind = {}\nversion = {}\ndescription = {}", d.name, d.version,
                description);
        }
    }    // namespace detail
}    // namespace agents
