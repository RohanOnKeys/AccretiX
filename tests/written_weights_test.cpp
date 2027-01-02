//  Copyright (c) 2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// A model's locality has the weights written by the holder of the device, for
// which a script stands in (hold_card_stand_in.py). If nobody knows whether the
// holder still writes, that locality has to end. The models here only ask for
// that. Their localities are started by this test, and run this program.

#include <hpx/hpx.hpp>
#include <hpx/hpx_init.hpp>
#include <hpx/modules/testing.hpp>

#include "agents/localities.hpp"
#include "model/held_device.hpp"
#include "model/model.hpp"

#include <chrono>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>

#include <stdlib.h>

namespace {

    using namespace std::chrono_literals;

    constexpr std::chrono::milliseconds detect(2000);

    enum class outcome : int
    {
        written,
        refused,
        nobody_writes,
        lost
    };

    // On the model's locality: one weight, in one page
    int ask_for_weights()
    {
        auto const write = agents::detail::weights_writer();
        if (!write)
            return static_cast<int>(outcome::nobody_writes);
        bool const written = write({.banks = 4,
            .free_end = 4096,
            .tensors = {{.page_size = 1088, .pages = 1}}});
        return static_cast<int>(written ? outcome::written : outcome::refused);
    }
}    // namespace

HPX_PLAIN_ACTION(ask_for_weights, ask_for_weights_action)

namespace {

    // Starts a locality for a model that gets the device's queue. Throws if
    // it can't have that.
    outcome next_model(
        agents::held_device& held, agents::started_localities const& started)
    {
        std::optional<outcome> result;
        held.with_queue([&](hpx::id_type const& where) {
            hpx::shared_future<int> const answer =
                hpx::async<ask_for_weights_action>(where);
            hpx::shared_future<hpx::id_type> const gone =
                started.when_gone(where);
            hpx::when_any(gone, answer).wait();

            // the error of a write is sent only after the locality's end
            result = gone.is_ready() ? outcome::lost :
                                       static_cast<outcome>(answer.get());
            return agents::model(hpx::make_exceptional_future<hpx::id_type>(
                std::runtime_error("no model")));
        })(started.start().target);
        HPX_TEST(result.has_value());
        return result.value_or(outcome::lost);
    }

    // Whether a holder says in time that it has left the device open
    bool left_open(std::string const& directory)
    {
        for (int i = 0; i != 500; ++i)
        {
            for (auto const& entry :
                std::filesystem::directory_iterator(directory))
            {
                if (entry.path().extension() == ".left-open")
                    return true;
            }
            hpx::this_thread::sleep_for(20ms);
        }
        return false;
    }

    void test(std::string const& holder, std::string const& directory,
        char const* const how)
    {
        ::setenv("HOLD_CARD_STAND_IN", how, 1);
        std::string const mode = how;

        agents::locality_options localities;
        localities.threads = 2;
        localities.detect = detect;
        localities.holds_card = true;
        agents::started_localities const started =
            agents::create_started_localities(localities);

        std::string const file = directory + "/tiles";
        std::ofstream(file) << std::string(1088, 't');
        {
            agents::held_device held(
                {.holder = {.program = holder,
                     .directory = directory,
                     .answer_timeout = mode == "slow-weights" ? 3s : 60s},
                    .converted_weights = file},
                started);

            outcome const first = next_model(held, started);
            if (mode == "weights-on-way")
            {
                HPX_TEST(first == outcome::lost);
                bool refused = false;
                try
                {
                    next_model(held, started);
                }
                catch (std::exception const& e)
                {
                    refused = std::string(e.what()).find("haven't arrived") !=
                        std::string::npos;
                }
                HPX_TEST(refused);
                HPX_TEST(!held.close());
            }
            else if (mode == "slow-weights")
            {
                // the next one doesn't ask the holder any more
                HPX_TEST(first == outcome::lost);
                HPX_TEST(next_model(held, started) == outcome::nobody_writes);
                HPX_TEST(held.close());
            }
            else
            {
                HPX_TEST(first ==
                    (mode == "old" ? outcome::refused : outcome::written));
                HPX_TEST(held.close());
            }
        }
        started.finish().get();

        // the holder keeps the device open, also without this program
        if (mode == "weights-on-way")
            HPX_TEST(left_open(directory));
    }
}    // namespace

int hpx_main(hpx::program_options::variables_map& vm)
{
    if (hpx::get_locality_id() != 0)
        return agents::run_started_locality(detect);

    std::string directory =
        (std::filesystem::temp_directory_path() / "accretix-weights-XXXXXX")
            .string();
    HPX_TEST(::mkdtemp(directory.data()) != nullptr);
    for (char const* const how : {"", "old", "slow-weights", "weights-on-way"})
        test(vm["holder"].as<std::string>(), directory, how);
    std::filesystem::remove_all(directory);
    return hpx::finalize();
}

int main(int argc, char* argv[])
{
    hpx::program_options::options_description options;
    options.add_options()("holder", hpx::program_options::value<std::string>(),
        "the program that stands in for hold_card");
    hpx::init_params params;
    params.desc_cmdline = options;
    // as in the program (main.cpp)
    params.cfg = {"hpx.agas.max_pending_refcnt_requests!=1",
        "hpx.expect_connecting_localities=1"};
    HPX_TEST_EQ(hpx::init(argc, argv, params), 0);
    return hpx::util::report_errors();
}
