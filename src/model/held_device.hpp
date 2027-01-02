//  Copyright (c) 2026-2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Gives each new model the command queue of a device that a holder keeps open
// (device_holder.hpp), and gets it back once the model's process has ended.

#pragma once

#include <hpx/modules/naming_base.hpp>
#include <hpx/modules/serialization.hpp>
#include <hpx/modules/synchronization.hpp>

#include "agents/export_definitions.hpp"
#include "agents/hub.hpp"
#include "agents/localities.hpp"
#include "model/device_holder.hpp"
#include "model/power_reader.hpp"

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace agents {

    // The queue on its way to the model's locality
    struct device_queue
    {
        // Where the model's engine finds it, on the model's host. The next
        // model gets the same name if it takes this queue over.
        std::string file;

        // the contents of that file
        std::string handover;

        // see device_lease
        bool take_over = false;

        // The component on the holder's locality that has the weights written
        // (see weights_writer). It lives as long as the model has the queue, so
        // this id doesn't keep it alive. Invalid: the model gets them itself.
        hpx::id_type writer = {};

        template <typename Archive>
        void serialize(Archive& ar, unsigned)
        {
            // clang-format off
            ar & file & handover & take_over & writer;
            // clang-format on
        }
    };

    namespace detail {

        // The file that the engine writes when its process exits, to give the
        // queue back
        ACCRETIX_EXPORT std::string given_back_file(std::string const& file);

        // Runs on the model's locality before the model is created: writes the
        // file, and tells the engine about it (GGML_TENSIX_CHIP_OPTIONS).
        // Throws the second time, as an engine opens its device once.
        ACCRETIX_EXPORT void use_device_queue(device_queue const& queue);

        // Has the holder write weights into the memory of the device whose
        // queue this process got. Returns whether all of them are there. May
        // be called until the engine queues its first command, which has to
        // wait for the answer. Empty if the holder can't do that.
        ACCRETIX_EXPORT std::function<bool(device_weights const&)>
        weights_writer();
    }    // namespace detail

    struct held_device_options
    {
        // holder.directory is used on the model's host as well
        device_holder_options holder;

        // The host of all models, and the options of ssh to reach it; empty:
        // this machine. Always the same one: a model that takes the queue over
        // needs the files of the one before.
        std::string host = {};
        std::vector<std::string> ssh_options = {};

        // The device's name in /sys/class/hwmon, on this machine: its power is
        // read while it is open (see power_reader). Empty: not at all.
        std::string power_of = {};

        // The converted weights of the models (see weights_source), a file on
        // this machine: the holder writes them into the device's memory. Empty:
        // each model gets them over the network.
        std::string converted_weights = {};
    };

    // Lives on locality 0, next to the kept_model whose models use the device.
    // Has to outlive that.
    class ACCRETIX_EXPORT held_device
    {
    public:
        // Starts the holder, and waits until the device is open. Throws before
        // that if the directory isn't there on the model's host, or if the
        // power is wanted of a device that isn't there, or without a limit.
        held_device(
            held_device_options options, started_localities const& started);

        ~held_device();

        held_device(held_device const&) = delete;
        held_device& operator=(held_device const&) = delete;

        // Creates models that use the device. Each needs a locality of its
        // own, which has had no model yet. Throws unless the process of the
        // model before has ended for certain.
        model_maker with_queue(model_maker make);

        // Lets the locality of the last model leave, waits until its process
        // has ended, and closes the device. Call it when nobody uses that model
        // any more, and before started_localities::finish(). If the device
        // can't be closed, prints why, and what to do, and returns false.
        bool close();

    private:
        // the model that has the queue
        struct user
        {
            hpx::id_type where;
            device_lease lease;
            std::string file;
            hpx::id_type writer;    // see device_queue
        };

        device_queue next_queue(hpx::id_type const& where);
        void take_back();
        std::optional<std::string> fetch(std::string const& file) const;

        held_device_options const options_;
        started_localities const started_;

        // Never reads while the holder opens or closes the device, or hands
        // its queue over. Has to be made before the holder: if it can't be, the
        // device isn't opened.
        power_reader power_;

        // shared with the component that has the weights written: a call to
        // that may come late
        std::shared_ptr<device_holder> holder_;

        hpx::mutex mtx_;    // for used_by_
        std::optional<user> used_by_;
    };
}    // namespace agents
