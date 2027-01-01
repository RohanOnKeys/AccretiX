//  Copyright (c) 2026-2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The localities that locality 0 starts while the application runs: on this
// machine, or on other hosts like the nodes of the card. None of them has to
// exist when the application starts.
//
// Each new locality connects to locality 0, which adds it to HPX's
// supervision. Supervision tells when a locality is gone, for instance because
// it was killed. Agents are placed only on localities that are still there.
//
// The other side, the part that runs on a started locality, is
// run_started_locality() below.

#pragma once

#include <hpx/hpx.hpp>
#include <hpx/supervision_dispatch.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace agents {

    // What has become of a locality after a call to it failed (see
    // started_localities::wait_for_fate)
    enum class locality_fate : std::uint8_t
    {
        answers,      // supervision doesn't suspect it, or doesn't know it
        suspected,    // it may be lost, supervision hasn't decided yet
        recovered,    // it was suspected, and has given a sign of life since
        gone          // it has left or was lost
    };

    // How long started_localities::wait_for_fate waits for a locality that
    // supervision suspects of being lost
    enum class wait_until : std::uint8_t
    {
        suspected,    // not at all: the suspicion is enough
        settled       // until the locality is gone or has recovered
    };

    // How many localities were started so far, and how many of them are gone
    struct locality_counts
    {
        std::size_t started = 0;
        std::size_t gone = 0;

        template <typename Archive>
        void serialize(Archive& ar, unsigned)
        {
            ar & started & gone;
        }
    };

    // What a started locality is for. alive() leaves out those that aren't for
    // agents; agents only live on the hub's while there are none for them.
    enum class locality_use : std::uint8_t
    {
        agents,
        hub,
        model,
        state    // the stores, always on this machine
    };

    // How the localities are started
    struct locality_options
    {
        // the path of this program on the hosts. On this machine, the
        // localities run the program that runs here.
        std::string program;

        // where the localities run, in turn. Empty: on this machine
        std::vector<std::string> hosts;

        // further options of ssh, which starts the localities on the hosts,
        // for instance {"-F", "card-ssh.conf"}. ssh uses the first value it
        // gets for an option, so these come before HPX's own.
        std::vector<std::string> ssh_options;

        // further arguments of each locality, for instance --detect-ms=2000
        std::vector<std::string> arguments;

        // The options of HPX that locality 0 passes on (options_to_pass_on()
        // in passed_options.hpp). The arguments above, and those with which a
        // locality is started, come after them and replace them. The model's
        // locality doesn't get those of the scheduler.
        std::vector<std::string> hpx_options;

        // Lists the processes of the localities, for whoever has to end them
        // if this program fails (see end_listed() in process_end.hpp), once
        // they have connected. Empty: no list
        std::string processes_file;

        // The localities on this machine list themselves before HPX starts (see
        // main()): one that is still connecting when this program fails is
        // known then as well. Whoever ends them has to rename the file first.
        // Not with a card: a locality may be opening it, and shouldn't be
        // killed.
        bool list_early = false;

        // HPX worker threads of each locality, but for the hub's and the
        // model's
        std::size_t threads = 4;

        // The localities of the hub and the model
        struct own_locality
        {
            // HPX worker threads. Where a language model lives, at least as
            // many as it has compute threads: those wait for each other, and
            // with fewer workers HPX runs some of them only after others have
            // ended, so its first computation never ends.
            std::size_t threads = 4;

            // whether it runs on one of the hosts, not on this machine
            bool on_hosts = false;

            // Always on the first of the hosts, not on the next one in turn. If
            // a lost locality may still run there, a new one can't be started.
            bool on_first_host = false;

            // Whether a model will be created there. Only such a locality gets
            // locality 0's hpx.tracing.enabled: the model turns the recording
            // on (see trace_from_creation in model/model.hpp).
            bool gets_model = false;
        };
        own_locality hub;
        own_locality model;

        // Whether a program holds a card for the models (see held_device.hpp).
        // Then a locality never follows a lost one at once.
        bool holds_card = false;

        // how long a new locality may take until it has connected and joined.
        // HPX's launch_connecting_locality has no limit of its own.
        // The locality ends itself if it needs more, as locality 0 may be gone.
        std::chrono::seconds start_timeout{60};

        // how long a locality may take to end once it was asked to leave.
        // After that, its process is ended.
        std::chrono::seconds leave_timeout{10};

        // Supervision's failure-detection timeout: a locality without a sign
        // of life for half of it is suspected of being lost, and fenced about
        // two timeouts after its last heartbeat, or at once if its process has
        // ended. Zero: HPX's, from
        // hpx.supervision.failure_detection_timeout or its default of 60 s.
        // The started localities need the same value, see
        // run_started_locality().
        std::chrono::milliseconds detect{0};
    };

    namespace server {

        // The localities that locality 0 has started, and the HPX supervision
        // that watches them. Lives on locality 0, the hub uses it through the
        // client below, wherever the hub lives.
        //
        // The tokens of occupy() can't cross localities, so they are kept
        // here, and the hub refers to them by number. If the hub's locality is
        // lost, its tokens are released, otherwise no locality could leave.
        struct started_localities
          : hpx::components::component_base<started_localities>
        {
            started_localities();    // refers to nothing, only needed by HPX

            // Starts the supervision of this locality, which the localities
            // that are started later join.
            explicit started_localities(locality_options options);

            // Calls finish() if that hasn't happened yet
            ~started_localities();

            // see the client below
            std::vector<hpx::supervision::joined_peer> alive() const;
            locality_counts counts() const;
            hpx::supervision::joined_peer start(locality_use use) const;
            hpx::supervision::joined_peer start_once(locality_use use) const;
            hpx::future<hpx::id_type> when_gone(
                hpx::id_type const& locality) const;
            locality_fate wait_for_fate(
                hpx::id_type const& locality, wait_until until) const;
            bool leaving(hpx::id_type const& locality) const;
            hpx::future<void> leave(hpx::id_type const& locality) const;
            bool kill(hpx::id_type const& locality) const;
            std::optional<std::chrono::milliseconds> end_process(
                hpx::id_type const& locality) const;
            void finish();

            // Counts an agent on a locality until release() is called with
            // the returned number, or until the given locality of the holder
            // is gone. 0 for a locality that wasn't started here.
            std::uint64_t occupy(
                hpx::id_type const& locality, hpx::id_type const& holder);
            void release(std::uint64_t token);

            HPX_DEFINE_COMPONENT_ACTION(started_localities, alive)
            HPX_DEFINE_COMPONENT_ACTION(started_localities, counts)
            HPX_DEFINE_COMPONENT_ACTION(started_localities, start)
            HPX_DEFINE_COMPONENT_ACTION(started_localities, when_gone)
            HPX_DEFINE_COMPONENT_ACTION(started_localities, wait_for_fate)
            HPX_DEFINE_COMPONENT_ACTION(started_localities, leaving)
            HPX_DEFINE_COMPONENT_ACTION(started_localities, leave)
            HPX_DEFINE_COMPONENT_ACTION(started_localities, kill)
            HPX_DEFINE_COMPONENT_ACTION(started_localities, end_process)
            HPX_DEFINE_COMPONENT_ACTION(started_localities, finish)
            HPX_DEFINE_COMPONENT_ACTION(started_localities, occupy)
            HPX_DEFINE_COMPONENT_ACTION(started_localities, release)

        private:
            struct data;      // the started localities and their supervision
            struct tokens;    // the tokens of occupy(), with their holders

            // Both are shared with callbacks that may run after this object
            // has ended. A function that may suspend takes a copy of data_
            // first: the state stays valid while it runs, even if this
            // object is destroyed in the meantime.
            std::shared_ptr<data> data_;
            std::shared_ptr<tokens> tokens_;
        };
    }    // namespace server

    // The client: refers to the started localities on locality 0, and works
    // from any locality. An empty one stands for no started localities, for
    // instance with hpxrun.py.
    //
    // Most functions wait for the answer. The hub calls them only on its own
    // HPX threads.
    class started_localities
      : public hpx::components::client_base<started_localities,
            server::started_localities>
    {
        using base_type = hpx::components::client_base<started_localities,
            server::started_localities>;

    public:
        started_localities() = default;
        started_localities(hpx::future<hpx::id_type>&& id)
          : base_type(std::move(id))
        {
        }
        explicit started_localities(hpx::id_type const& id)
          : base_type(id)
        {
        }

        // Starts one more locality, on the next host in turn (the state
        // locality always on this machine, the hub's and the model's as
        // locality_options::own_locality::on_hosts says), and waits until it
        // has connected and joined the supervision. Returns how locality 0 has
        // joined it: its id (target), and its epoch (join_epoch), which calls
        // through supervision need, see hpx::supervision::dispatch_work.
        //
        // Throws if that takes longer than the start_timeout of the options.
        // A locality that connects after that isn't used.
        hpx::supervision::joined_peer start(
            locality_use use = locality_use::agents) const;

        // The localities that were started for agents and are still there,
        // are not about to leave, and aren't suspected by supervision of being
        // lost, with their epochs (see start)
        std::vector<hpx::supervision::joined_peer> alive() const;

        // see locality_counts
        locality_counts counts() const;

        // Becomes ready when the given locality is gone: it has ended, was
        // killed, or doesn't answer the supervision any more. Holds the
        // locality's id. Holds an error for a locality that wasn't started on
        // locality 0.
        hpx::shared_future<hpx::id_type> when_gone(
            hpx::id_type const& locality) const;

        // For a call to the given locality that failed: waits until it is
        // clear what has become of the locality. If supervision suspects it of
        // being lost, returns at once or waits for the decision, see
        // wait_until. A suspicion always ends. The locality answers if it does
        // so when it is asked now, if supervision doesn't suspect it within one
        // detection time, or if it wasn't started on locality 0.
        locality_fate wait_for_fate(
            hpx::id_type const& locality, wait_until until) const;

        // Counts an agent on a locality, as long as the returned token exists,
        // on any locality. A locality leaves only once no token for it exists
        // any more. Returns nothing for a locality that wasn't started on
        // locality 0.
        std::shared_ptr<void> occupy(hpx::id_type const& locality) const;

        // Whether a locality is about to leave: its agents have to move away
        bool leaving(hpx::id_type const& locality) const;

        // Lets a started locality leave on purpose. From now on, no agent is
        // placed there. Once no agent is there any more (see occupy), the
        // locality is asked to leave. The returned future becomes ready when
        // it is gone.
        hpx::future<void> leave(hpx::id_type const& locality) const;

        // Kills a started locality, for tests: it ends at once, without
        // telling anybody, as if it had crashed. Supervision notices it
        // after the time set by the detect option.
        //
        // Returns false if it wasn't started on locality 0, or was killed
        // already.
        bool kill(hpx::id_type const& locality) const;

        // Ends the process of a started locality that is gone if it still
        // runs. Returns for how long it is known to have ended. Empty if it
        // hasn't ended for certain, and for a locality that is still there or
        // that wasn't started on locality 0.
        std::optional<std::chrono::milliseconds> end_process(
            hpx::id_type const& locality) const;

        // Prepares the end of the application, when the hub has finished:
        // waits for the localities that leave, ends those that supervision
        // took for lost, and removes those that were killed. Becomes ready
        // once only localities that are there are left. hpx::finalize on
        // locality 0 then ends them together with this one.
        hpx::future<void> finish() const;

    private:
        // Sends the action to the started localities on locality 0, and
        // waits for the answer
        template <typename Action, typename... Ts>
        auto call(Ts&&... ts) const
        {
            return hpx::async<Action>(this->get_id(), std::forward<Ts>(ts)...)
                .get();
        }
    };

    // Creates the started localities, with none started yet, on this
    // locality. Call it on locality 0.
    started_localities create_started_localities(locality_options options);

    // Watches what lives on a started locality of its own, without agents
    // (the model with --model-locality, the KV store with --state-locality):
    // each time that locality is gone, calls replace, which creates the next
    // one on a new locality and returns that locality, until stopped is
    // ready. Runs on locality 0, on an HPX thread of its own.
    void watch_started_locality(started_localities const& started,
        hpx::id_type where, hpx::shared_future<void> const& stopped,
        std::function<hpx::id_type()> const& replace);

    // Runs on a locality that locality 0 has started, as its hpx_main: starts
    // the supervision, which locality 0 joins, and returns at once with the
    // exit code of hpx_main. The locality runs on until it is asked to leave
    // (started_localities::leave), hpx::finalize on locality 0 ends it, or
    // locality 0 is lost. It ends itself if starting or ending takes too long,
    // when nothing else would notice that locality 0 is lost.
    //
    // \param detect  as in locality_options: the localities watch each other,
    //                 so all of them need the same value
    int run_started_locality(std::chrono::milliseconds detect);
}    // namespace agents

HPX_REGISTER_ACTION_DECLARATION(
    agents::server::started_localities::alive_action,
    agents_started_alive_action)
HPX_REGISTER_ACTION_DECLARATION(
    agents::server::started_localities::counts_action,
    agents_started_counts_action)
HPX_REGISTER_ACTION_DECLARATION(
    agents::server::started_localities::start_action,
    agents_started_start_action)
HPX_REGISTER_ACTION_DECLARATION(
    agents::server::started_localities::when_gone_action,
    agents_started_when_gone_action)
HPX_REGISTER_ACTION_DECLARATION(
    agents::server::started_localities::wait_for_fate_action,
    agents_started_wait_for_fate_action)
HPX_REGISTER_ACTION_DECLARATION(
    agents::server::started_localities::leaving_action,
    agents_started_leaving_action)
HPX_REGISTER_ACTION_DECLARATION(
    agents::server::started_localities::leave_action,
    agents_started_leave_action)
HPX_REGISTER_ACTION_DECLARATION(
    agents::server::started_localities::kill_action, agents_started_kill_action)
HPX_REGISTER_ACTION_DECLARATION(
    agents::server::started_localities::end_process_action,
    agents_started_end_process_action)
HPX_REGISTER_ACTION_DECLARATION(
    agents::server::started_localities::finish_action,
    agents_started_finish_action)
HPX_REGISTER_ACTION_DECLARATION(
    agents::server::started_localities::occupy_action,
    agents_started_occupy_action)
HPX_REGISTER_ACTION_DECLARATION(
    agents::server::started_localities::release_action,
    agents_started_release_action)
