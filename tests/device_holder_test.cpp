//  Copyright (c) 2026-2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Asks the holder of the card, for which a script stands in, as locality 0
// does: hold_card_stand_in.py says how it can be made to misbehave.

#include <hpx/hpx_init.hpp>
#include <hpx/modules/errors.hpp>
#include <hpx/modules/program_options.hpp>
#include <hpx/modules/testing.hpp>
#include <hpx/modules/threading.hpp>

#include "model/device_holder.hpp"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <string_view>

#include <unistd.h>

namespace {

    using namespace std::chrono_literals;

    // Whether the call throws, with this in the text
    bool fails(std::function<void()> const& call, std::string_view const why)
    {
        std::string what;
        try
        {
            call();
        }
        catch (std::exception const& e)
        {
            what = e.what();
        }
        return what.find(why) != std::string::npos;
    }

    bool appears(std::string const& file)
    {
        for (int i = 0; i != 500 && !std::filesystem::exists(file); ++i)
            hpx::this_thread::sleep_for(20ms);
        return std::filesystem::exists(file);
    }

    void use_queue(agents::device_holder const& holder)
    {
        std::ofstream(holder.directory() + "/used") << "by a model";
    }

    void models_come_and_go(agents::device_holder_options const& options)
    {
        agents::device_holder holder(options);

        // no model came to use the first lease
        agents::device_lease lease = holder.lease();
        HPX_TEST(!lease.take_over);
        HPX_TEST_EQ(lease.handover, std::string("handover 1"));
        HPX_TEST(fails([&] { holder.lease(); }, "refuses"));
        HPX_TEST(fails([&] { holder.close(); }, "refuses"));
        holder.ended(lease);

        // one is lost, the next takes over and gives the queue back
        lease = holder.lease();
        HPX_TEST(!lease.take_over);
        use_queue(holder);
        holder.ended(lease);
        HPX_TEST(fails([&] { holder.ended(lease); }, "refuses"));
        HPX_TEST(fails([&] { holder.close(); }, "refuses"));
        lease = holder.lease();
        HPX_TEST(lease.take_over);
        HPX_TEST(
            fails([&] { holder.returned(lease, "nothing"); }, "the file says"));
        lease = holder.lease();
        HPX_TEST(lease.take_over);
        holder.returned(lease, "given back 1");

        // the next model gets the queue as a new one
        lease = holder.lease();
        HPX_TEST(!lease.take_over);
        HPX_TEST_EQ(lease.handover, std::string("handover 2"));
        holder.returned(lease, "given back 2");
        holder.close();
        HPX_TEST(std::filesystem::exists(holder.directory() + ".closed"));
    }

    // Two weights of this file, in the four banks of a device
    std::string write_weights(agents::device_holder& holder,
        agents::device_lease const& lease, std::uint64_t const free_end = 8192)
    {
        std::string const file = holder.directory() + "/tiles";
        std::ofstream(file) << std::string(6 * 1088, 't');
        return holder.write_weights(lease, file,
            {.banks = 4,
                .free_begin = 1024,
                .free_end = free_end,
                .tensors = {{0, 1088, 5, 1024}, {5 * 1088, 1088, 1, 4096}}});
    }

    void weights_are_written(agents::device_holder_options const& options)
    {
        agents::device_holder holder(options);
        agents::device_lease lease = holder.lease();
        HPX_TEST_EQ(write_weights(holder, lease), std::string());

        // what the holder refuses only costs time
        HPX_TEST(
            write_weights(holder, lease, 2048).find("the list of the") == 0);
        HPX_TEST_EQ(write_weights(holder, lease), std::string());
        std::string const no_file = holder.directory();
        HPX_TEST_EQ(holder.write_weights(
                        lease, no_file, {.banks = 4, .free_end = 8192}),
            no_file + " is no regular file");
        use_queue(holder);
        HPX_TEST_EQ(write_weights(holder, lease),
            std::string("the queue has been used"));
        HPX_TEST(holder.writes_weights());
        holder.returned(lease, "given back 1");

        // the model that had this lease has ended
        agents::device_lease const next = holder.lease();
        HPX_TEST_EQ(
            write_weights(holder, lease), std::string("this lease isn't out"));
        holder.ended(next);
        holder.close();
    }

    void nobody_asks_any_more(agents::device_holder_options const& options)
    {
        std::string directory;
        {
            agents::device_holder const holder(options);
            directory = holder.directory();
        }
        HPX_TEST(appears(directory + ".closed"));
        {
            agents::device_holder holder(options);
            directory = holder.directory();
            holder.lease();
            use_queue(holder);
        }
        HPX_TEST(appears(directory + ".left-open"));
    }

    void misbehaves(agents::device_holder_options options)
    {
        auto const how = [](char const* const what) {
            ::setenv("HOLD_CARD_STAND_IN", what, 1);
        };
        auto const start = [&] { agents::device_holder const h(options); };

        how("failed");
        HPX_TEST(fails(start, "can't open the device"));
        how("silent");
        HPX_TEST(fails(start, "left the device open"));
        how("version");
        HPX_TEST(fails(start, "another version"));
        how("dies");
        {
            agents::device_holder holder(options);
            HPX_TEST(fails([&] { holder.lease(); }, "left the device open"));
            // writing to it again doesn't end this program
            HPX_TEST(fails([&] { holder.lease(); }, "has ended"));
        }

        // The promise comes too late: the next question ends that lease
        how("slow");
        options.answer_timeout = 2s;
        {
            agents::device_holder holder(options);
            HPX_TEST(fails([&] { holder.lease(); }, "in time"));
            hpx::this_thread::sleep_for(6s);
            agents::device_lease const lease = holder.lease();
            HPX_TEST_EQ(lease.number, 2u);
            holder.ended(lease);
            holder.close();
        }

        // The same for weights. No later model asks for them, and the holder
        // learns of the end of this one, also if its answer comes later still.
        how("slow-weights");
        {
            agents::device_holder holder(options);
            agents::device_lease const lease = holder.lease();
            HPX_TEST(fails([&] { write_weights(holder, lease); }, "in time"));
            HPX_TEST(!holder.writes_weights());
            HPX_TEST(fails([&] { holder.ended(lease); }, "in time"));
            hpx::this_thread::sleep_for(4s);
            agents::device_lease const next = holder.lease();
            HPX_TEST_EQ(next.number, 2u);
            HPX_TEST(!write_weights(holder, next).empty());
            holder.ended(next);
            holder.close();
        }

        std::string directory;

        // nobody gets a device to which writes may still be on their way
        how("weights-on-way");
        {
            agents::device_holder holder(options);
            agents::device_lease const lease = holder.lease();
            HPX_TEST(fails([&] { write_weights(holder, lease); }, "under way"));
            holder.ended(lease);
            HPX_TEST(fails([&] { holder.lease(); }, "haven't arrived"));
            HPX_TEST(fails([&] { holder.close(); }, "haven't arrived"));
            directory = holder.directory();
        }
        HPX_TEST(appears(directory + ".left-open"));

        // also if that answer comes only after the model has ended
        how("slow-weights-on-way");
        {
            agents::device_holder holder(options);
            agents::device_lease const lease = holder.lease();
            HPX_TEST(fails([&] { write_weights(holder, lease); }, "in time"));
            hpx::this_thread::sleep_for(6s);
            holder.ended(lease);
            HPX_TEST(fails([&] { holder.lease(); }, "haven't arrived"));
            directory = holder.directory();
        }
        HPX_TEST(appears(directory + ".left-open"));

        // a holder that can't do it: nothing else changes
        how("old");
        {
            agents::device_holder holder(options);
            agents::device_lease const lease = holder.lease();
            HPX_TEST_EQ(
                write_weights(holder, lease), std::string("unknown question"));
            HPX_TEST(!holder.writes_weights());
            holder.ended(lease);
            holder.close();
        }
        ::unsetenv("HOLD_CARD_STAND_IN");

        options.program = "/nowhere/hold_card";
        HPX_TEST(fails(start, "isn't a program"));
    }
}    // namespace

int hpx_main(hpx::program_options::variables_map& vm)
{
    std::string directory =
        (std::filesystem::temp_directory_path() / "accretix-holder-XXXXXX")
            .string();
    HPX_TEST(::mkdtemp(directory.data()) != nullptr);

    // as if an MPI launcher had started this program
    ::setenv("PMIX_RANK", "0", 1);

    agents::device_holder_options const options{
        .program = vm["holder"].as<std::string>(), .directory = directory};
    models_come_and_go(options);
    weights_are_written(options);
    nobody_asks_any_more(options);
    misbehaves(options);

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
    HPX_TEST_EQ(hpx::init(argc, argv, params), 0);
    return hpx::util::report_errors();
}
