//  Copyright (c) 2026-2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Keeps the card open while models come and go: the client of hold_card, a
// program of TheHPXProject's tt-metal that opens the device and hands its
// command queue over to one model at a time. AccretiX itself doesn't use
// tt-metal.

#pragma once

#include <hpx/modules/process_local.hpp>
#include <hpx/modules/serialization.hpp>
#include <hpx/modules/synchronization.hpp>

#include "agents/export_definitions.hpp"

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace agents {

    struct device_holder_options
    {
        // the path of hold_card on this machine, which has the card
        std::string program;

        // An existing directory for the holder's files. Each holder gets a new
        // one in it.
        std::string directory;

        // How long the holder may take to answer. Opening the device has no
        // limit: its duration is only reported from time to time.
        std::chrono::seconds answer_timeout{60};
    };

    // One model's right to use the device's command queue. The holder neither
    // closes nor opens the device until the lease has ended.
    struct device_lease
    {
        // what the model needs to know about the queue: the contents of the
        // holder's handover file
        std::string handover;

        // One word, a new one each time the queue is handed over. A model that
        // takes the queue over from another gets the same as that one.
        std::string session;

        std::uint64_t number = 0;

        // whether another model has used the queue and was lost: this one goes
        // on where the notes on the device say
        bool take_over = false;
    };

    // Where a model wants its weights in the device's memory. The addresses are
    // the same in each of the device's banks. Page i is in bank i % banks, and
    // the pages of a bank follow one another.
    struct device_weights
    {
        struct tensor
        {
            std::uint64_t offset = 0;    // of the pages in the file
            std::uint64_t page_size = 0;
            std::uint64_t pages = 0;
            std::uint64_t address = 0;    // of the first page of a bank

            template <typename Archive>
            void serialize(Archive& ar, unsigned)
            {
                // clang-format off
                ar & offset & page_size & pages & address;
                // clang-format on
            }
        };

        std::uint32_t banks = 0;

        // The model uses nothing else of each bank for its buffers. Its
        // recorded programs are outside of it: writing there can hang a card.
        std::uint64_t free_begin = 0;
        std::uint64_t free_end = 0;

        std::vector<tensor> tensors;

        template <typename Archive>
        void serialize(Archive& ar, unsigned)
        {
            // clang-format off
            ar & banks & free_begin & free_end & tensors;
            // clang-format on
        }
    };

    // Lives on locality 0, on the card's machine. All functions throw if the
    // holder refuses, has ended, or doesn't answer in time, and have to be
    // called on an HPX thread.
    //
    // Nothing here ever ends the holder's process: the card can hang if a
    // program that has it open is killed.
    class ACCRETIX_EXPORT device_holder
    {
    public:
        // Starts the holder, and waits until the device is open
        explicit device_holder(device_holder_options const& options);

        // Doesn't close the device, see close(). A holder that is still there
        // notices that nobody asks it any more: it closes a device that no
        // model has used, and keeps any other open.
        ~device_holder();

        device_holder(device_holder const&) = delete;
        device_holder& operator=(device_holder const&) = delete;

        // The lease for the next model, the first one included. Refused while
        // another lease is out.
        device_lease lease();

        // The holder writes pages of the file into the device's memory, for the
        // model that has this lease. That must not have queued anything yet,
        // and has to wait until this returns.
        //
        // Returns an empty string once all of it is there, or why the holder
        // refuses: some of the pages may have been written then, and the model
        // can go on without this.
        //
        // If this throws, the holder may still write: the process of the model
        // has to end, as for one that is lost.
        std::string write_weights(device_lease const& l,
            std::string const& file, device_weights const& weights);

        // False once write_weights() has thrown, or if the holder can't do it
        // at all: a later model shouldn't try
        bool writes_weights() const;

        // The model has given the queue back, and its process has ended.
        // handover: the contents of the file it wrote for that. If they don't
        // match the device, this throws, and the lease has ended without the
        // queue.
        void returned(device_lease const& l, std::string const& handover);

        // The process of the model has ended for certain without giving the
        // queue back, or no model was started with this lease
        void ended(device_lease const& l);

        // Closes the device, and waits until the holder has ended. Refused
        // if writes may still be on their way (see write_weights), and unless
        // the last model has given the queue back, or none has used it.
        void close();

        // Whether the holder still runs, as far as is known. One that has ended
        // takes no questions, and has closed the device only if it said so.
        bool runs() const;

        // The directory of this holder. If the device can't be closed, a file
        // "give-up" there makes the holder end without closing it.
        std::string const& directory() const noexcept
        {
            return directory_;
        }

    private:
        struct connection;

        // what the holder was asked last
        enum class question : std::uint8_t
        {
            none,
            start,
            promise,
            returned,
            ended,
            weights,
            hand_over,
            close
        };

        void end_lease(device_lease const& l);
        std::string ask(question what, std::string const& text);
        std::string answer(std::chrono::seconds limit);
        void settle();
        void settle_before_end(device_lease const& l);

        std::unique_ptr<connection> connection_;
        std::string directory_;
        std::string session_;    // empty: the queue isn't handed over

        mutable hpx::mutex mtx_;    // one question at a time
        std::chrono::seconds answer_timeout_;
        std::uint64_t asked_ = 0;     // the number of the last question
        std::uint64_t unused_ = 0;    // a lease that the holder has to be told
                                      // the end of, as an answer came too late
        bool writes_weights_ = true;
        std::string unusable_;    // why no model may use the device any more
        question open_ = question::start;    // has no answer yet
    };
}    // namespace agents
