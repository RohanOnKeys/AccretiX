//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/modules/actions.hpp>
#include <hpx/modules/actions_base.hpp>
#include <hpx/modules/async_distributed.hpp>
#include <hpx/modules/async_tensix.hpp>
#include <hpx/modules/format.hpp>
#include <hpx/modules/futures.hpp>
#include <hpx/modules/naming_base.hpp>
#include <hpx/modules/program_options.hpp>
#include <hpx/modules/runtime_components.hpp>
#include <hpx/modules/runtime_distributed.hpp>
#include <hpx/modules/runtime_local.hpp>
#include <hpx/modules/timing.hpp>

#include "tensix/setup.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace agents::tensix {

    namespace htx = hpx::tensix::experimental;

    namespace {

        // The settings of this locality, written by start_locality before any
        // agent runs here, and in tests by set_force_tensix
        bool force = false;
        std::string where_text = "off";
        hpx::chrono::high_resolution_timer pool_timer;    // since its setup

        // The columns of the Tensix cores, in translated coordinates. Each node
        // of a card takes three of them, 30 cores: then no node takes a core of
        // another, and nothing has to be arranged across the card. All rows of
        // a column are tried before the next column.
        constexpr std::array<unsigned, 12> columns = {
            1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14};
        constexpr unsigned first_row = 2;
        constexpr unsigned last_row = 11;

        constexpr int num_nodes = 4;
        constexpr std::size_t columns_per_node = columns.size() / num_nodes;

        std::vector<std::pair<unsigned, unsigned>> share_of(
            std::size_t const node)
        {
            std::vector<std::pair<unsigned, unsigned>> share;
            for (unsigned const x : std::span(columns).subspan(
                     node * columns_per_node, columns_per_node))
            {
                for (unsigned y = first_row; y <= last_row; ++y)
                    share.emplace_back(x, y);
            }
            return share;
        }

        // --tensix-node: the number of a node, or auto, for which this returns
        // nothing. Checked also where it isn't used, so that a mistake shows
        // up before the run on the card.
        std::optional<std::size_t> parse_node(std::string const& value)
        {
            if (value == "auto")
                return std::nullopt;
            if (value.size() == 1 && value[0] >= '0' &&
                value[0] < '0' + num_nodes)
                return static_cast<std::size_t>(value[0] - '0');
            throw std::invalid_argument(hpx::util::format(
                "--tensix-node: 0 to 3 or auto, not {}", value));
        }

        // --tensix: card, off, or ttsim=<libttsim_bh.so>, each with an
        // optional ",always"
        htx::pool_options parse(std::string value, std::size_t const cores,
            std::optional<std::size_t> const node)
        {
            constexpr std::string_view always = ",always";
            if (value.size() > always.size() && value.ends_with(always))
            {
                force = true;
                value.resize(value.size() - always.size());
            }

            htx::pool_options options;
            options.max_cores = cores;
            if (value == "card")
            {
                options.where = htx::pool_options::kind::card;
            }
            else if (constexpr std::string_view ttsim = "ttsim=";
                value.starts_with(ttsim))
            {
                options.where = htx::pool_options::kind::ttsim;
                options.ttsim_library = value.substr(ttsim.size());
            }
            else if (value != "off")
            {
                throw std::invalid_argument(hpx::util::format(
                    "--tensix: card, off or ttsim=<libttsim_bh.so>, not {}",
                    value));
            }

            // Which node this is, only the card can tell, and only a locality
            // on it can ask: every locality does so for itself, also if the
            // host started it. card_node throws elsewhere. A simulated card
            // belongs to one locality, so any share will do there.
            if (options.where == htx::pool_options::kind::card)
                options.share = share_of(node ? *node : htx::card_node());
            else
                options.share = share_of(node.value_or(0));
            return options;
        }

        // What collect_pool_reports asks every locality for
        pool_report local_pool_report()
        {
            pool_report r;
            r.locality = hpx::get_locality_id();
            r.where = where_text;
            if (auto const pool = htx::get_local_pool())
            {
                htx::pool_counts const c = pool->counts();
                r.cores = c.cores;
                r.leases = c.leases;
                r.loads = c.loads;
                r.refused = c.refused;
                r.retired = c.retired;
                r.leased_seconds = c.leased_seconds;
                r.kernel_cycles = c.kernel_cycles;
                r.seconds = pool_timer.elapsed();
            }
            return r;
        }
    }    // namespace
}    // namespace agents::tensix

HPX_PLAIN_ACTION(
    agents::tensix::local_pool_report, agents_tensix_local_pool_report_action)

namespace agents::tensix {

    hpx::program_options::options_description command_line_options()
    {
        using namespace hpx::program_options;

        // The card only on its nodes: elsewhere card_memory refuses, and the
        // simulator has to be asked for
#if defined(__riscv)
        char const* const default_cores = "card";
#else
        char const* const default_cores = "off";
#endif

        options_description desc("Tensix cores");

        // clang-format off
        desc.add_options()
            ("tensix", value<std::string>()->default_value(default_cores),
             "the Tensix cores of the tools' kernels: card (the card this "
             "Linux runs on, the default on its nodes), ttsim=<libttsim_bh.so> "
             "(a simulated card for each locality), or off (the default "
             R"(elsewhere); with ",always" every call runs on the Tensix )"
             "side, otherwise on the faster side so far")
            ("tensix-cores", value<std::size_t>()->default_value(4),
             "the most Tensix cores the pool of a locality takes at a time; "
             "on the card at most the 30 of the node's share")
            ("tensix-node", value<std::string>()->default_value("auto"),
             "the node of the card whose share of the Tensix cores the pool "
             "takes, three columns, 30 cores: 0 to 3, or auto, the node the "
             "locality runs on")
            ("expect-tensix", value<std::string>()->default_value(""),
             "for the tests, the program fails unless the kernels ran so: "
             "calls (some on Tensix cores), all (all on the Tensix side but "
             "those that found no core free), no-core (some on Tensix cores, "
             "and some found no core free)");
        // clang-format on

        return desc;
    }

    void start_locality(
        hpx::program_options::options_description const& all_options)
    {
        hpx::program_options::variables_map vm;
        if (!hpx::util::retrieve_commandline_arguments(all_options, vm))
            return;

        std::string const value = vm["tensix"].as<std::string>();
        try
        {
            htx::pool_options const options =
                parse(value, vm["tensix-cores"].as<std::size_t>(),
                    parse_node(vm["tensix-node"].as<std::string>()));
            if (options.where == htx::pool_options::kind::none)
                return;

            // The pool takes no core yet: an agent's first call does
            where_text = options.where == htx::pool_options::kind::card ?
                "card" :
                "ttsim";
            pool_timer.restart();
            htx::set_local_pool(std::make_shared<htx::core_pool>(options));
        }
        catch (std::exception const& e)
        {
            where_text = hpx::util::format("none: {}", e.what());
            std::fprintf(stderr, "locality %u: no Tensix cores: %s\n",
                hpx::get_locality_id(), e.what());
        }
    }

    void stop_locality()
    {
        // the cores' programs are stopped and their locks released here,
        // before HPX ends
        htx::set_local_pool(nullptr);
    }

    bool force_tensix()
    {
        return force;
    }

    void set_force_tensix(bool const on)
    {
        force = on;
    }

    std::vector<std::string> options_to_pass_on(
        hpx::program_options::variables_map const& vm)
    {
        return {
            hpx::util::format("--tensix={}", vm["tensix"].as<std::string>()),
            hpx::util::format(
                "--tensix-cores={}", vm["tensix-cores"].as<std::size_t>()),
            // as given: with auto, each locality finds its own node
            hpx::util::format(
                "--tensix-node={}", vm["tensix-node"].as<std::string>())};
    }

    std::vector<pool_report> collect_pool_reports()
    {
        std::vector<hpx::future<pool_report>> asked;
        std::ranges::transform(hpx::find_all_localities(),
            std::back_inserter(asked), [](hpx::id_type const& l) {
                return hpx::async<agents_tensix_local_pool_report_action>(l);
            });

        // A locality that is gone, or about to go, doesn't hold up the rest
        auto const until =
            std::chrono::steady_clock::now() + std::chrono::seconds(1);
        std::vector<pool_report> reports;
        for (auto& f : asked)
        {
            if (f.wait_until(until) == hpx::future_status::ready &&
                !f.has_exception())
            {
                reports.push_back(f.get());
            }
        }

        std::ranges::sort(reports, {}, &pool_report::locality);
        return reports;
    }
}    // namespace agents::tensix
