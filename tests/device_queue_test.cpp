//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// What a model's locality does with the queue of the device: its files, and
// what the engine is told about them. A process does this once, so there is a
// run for a new queue, and one with "take-over" as its argument.

#include <hpx/modules/testing.hpp>

#include "model/held_device.hpp"

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>

#include <stdlib.h>

namespace {

    std::string content(std::string const& path)
    {
        std::ifstream file(path, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(file), {});
    }

    void write(std::string const& path, char const* text)
    {
        std::ofstream(path) << text;
    }
}    // namespace

int main(int argc, char** argv)
{
    bool const take_over = argc > 1 && std::string_view(argv[1]) == "take-over";

    std::string directory =
        (std::filesystem::temp_directory_path() / "queue-XXXXXX").string();
    HPX_TEST(::mkdtemp(directory.data()) != nullptr);
    std::string const file = directory + "/holder-1.queue";
    std::string const given_back = agents::detail::given_back_file(file);

    // left by an earlier model
    write(file, "old");
    write(file + ".used", "old");
    write(given_back, "old");
    ::setenv("GGML_TENSIX_CHIP_OPTIONS", "other=1", 1);

    std::string const handover("queue\0\n\xff end", 12);
    agents::detail::use_device_queue(
        {.file = file, .handover = handover, .take_over = take_over});

    // The engine refuses to take a queue over if one of the other two is there
    HPX_TEST_EQ(std::filesystem::exists(file), !take_over);
    HPX_TEST(!std::filesystem::exists(given_back));
    HPX_TEST(content(take_over ? file + ".used" : file) == handover);
    HPX_TEST_EQ(std::string(std::getenv("GGML_TENSIX_CHIP_OPTIONS")),
        "handover=" + file + ",handover-out=" + given_back +
            (take_over ? ",take-over=yes" : "") + ",other=1");

    // An engine opens its device once
    bool refused = false;
    try
    {
        agents::detail::use_device_queue({.file = file, .handover = handover});
    }
    catch (std::exception const&)
    {
        refused = true;
    }
    HPX_TEST(refused);

    std::filesystem::remove_all(directory);
    return hpx::util::report_errors();
}
