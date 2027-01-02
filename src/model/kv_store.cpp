//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "model/kv_store.hpp"

#include <hpx/modules/actions.hpp>
#include <hpx/modules/checkpoint.hpp>
#include <hpx/modules/distribution_policies.hpp>
#include <hpx/modules/format.hpp>
#include <hpx/modules/runtime_components.hpp>
#include <hpx/modules/runtime_distributed.hpp>
#include <hpx/modules/synchronization.hpp>

#include "model/kv_costs.hpp"
#include "model/kv_store_stats.hpp"
#include "model/session_parts_store.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

HPX_REGISTER_COMPONENT(
    hpx::components::component<agents::server::kv_store>, agents_kv_store)
HPX_REGISTER_ACTION(
    agents::server::kv_store::claim_action, agents_kv_store_claim_action)
HPX_REGISTER_ACTION(
    agents::server::kv_store::add_part_action, agents_kv_store_add_part_action)
HPX_REGISTER_ACTION(
    agents::server::kv_store::parts_action, agents_kv_store_parts_action)
HPX_REGISTER_ACTION(
    agents::server::kv_store::erase_action, agents_kv_store_erase_action)
HPX_REGISTER_ACTION(
    agents::server::kv_store::stats_action, agents_kv_store_stats_action)

namespace agents {

    namespace {

        // The checksums cover all of a part, with the session's id, the
        // positions and the tokens before it: the same name is the same part
        std::string part_file(session_part const& part)
        {
            // printf's conversion, for 64 bits
            return hpx::util::format("{:016llx}-{:016llx}",
                static_cast<unsigned long long>(part.header.header_checksum),
                static_cast<unsigned long long>(part.header.payload_checksum));
        }

        // Writes the part's file, unless it is there. Its time is the time of
        // the last checkpoint with the part (see remove_unlisted_parts).
        void write_part(
            session_part const& part, std::filesystem::path const& path)
        {
            using clock = std::filesystem::file_time_type::clock;
            std::error_code missing;
            std::filesystem::last_write_time(path, clock::now(), missing);
            if (!missing)
                return;

            // under another name first, so that each file with the right name
            // is complete
            std::filesystem::path unfinished = path;
            unfinished += ".new";
            std::ofstream out(unfinished, std::ios::binary);
            out << hpx::util::save_checkpoint(hpx::launch::sync, part);
            out.close();    // some errors show up only now
            if (!out)
            {
                throw std::runtime_error(hpx::util::format(
                    "can't write a part to {}", unfinished.string()));
            }
            std::filesystem::last_write_time(unfinished, clock::now());
            std::filesystem::rename(unfinished, path);
        }

        session_part read_part(std::filesystem::path const& path)
        {
            std::ifstream in(path, std::ios::binary);
            hpx::util::checkpoint saved;
            in >> saved;
            if (!in)
            {
                throw std::runtime_error(hpx::util::format(
                    "can't read a part from {}", path.string()));
            }
            session_part part;
            hpx::util::restore_checkpoint(saved, part);
            return part;
        }
    }    // namespace

    namespace server {

        void kv_store::serialize_listed(hpx::serialization::output_archive& ar)
        {
            // The model waits only for the pointers to the parts, not for
            // the files
            std::vector<session_parts_store::session> sessions;
            {
                std::lock_guard<hpx::mutex> l(mtx_);
                sessions = store_.all_parts();
                ar << added_ << refused_ << owner_ << ended_ << costs_;
            }

            std::filesystem::path const directory = parts_directory_;
            std::filesystem::create_directories(directory);
            std::vector<std::vector<std::string>> files(sessions.size());
            std::ranges::transform(sessions, files.begin(),
                [&](session_parts_store::session const& s) {
                    std::vector<std::string> names;
                    names.reserve(s.size());
                    std::ranges::transform(s, std::back_inserter(names),
                        [&](session_parts_store::stored_part const& p) {
                            std::string name = part_file(*p);
                            write_part(*p, directory / name);
                            return name;
                        });
                    return names;
                });
            ar << files;
        }

        void kv_store::serialize_listed(hpx::serialization::input_archive& ar)
        {
            std::vector<std::vector<std::string>> files;
            ar >> added_ >> refused_ >> owner_ >> ended_ >> costs_ >> files;

            // The store checks each part as if the model had sent it. A
            // conversation ends before the first part that is missing or
            // damaged, the model computes the rest again.
            std::filesystem::path const directory = parts_directory_;
            for (std::vector<std::string> const& names : files)
            {
                try
                {
                    for (std::string const& name : names)
                        store_.add(read_part(directory / name));
                }
                catch (std::exception const& e)
                {
                    std::fprintf(stderr,
                        "KV store: a conversation isn't restored whole: %s\n",
                        e.what());
                }
            }
        }

        void kv_store::check_owner(
            std::uint64_t const owner, char const* const what) const
        {
            if (owner == 0 || owner != owner_)
            {
                throw std::runtime_error(hpx::util::format(
                    "the KV store refuses {} of owner epoch {}: its owner "
                    "epoch is {}",
                    what, owner, owner_));
            }
        }

        kv_claim kv_store::claim()
        {
            std::lock_guard<hpx::mutex> l(mtx_);
            ended_.clear();
            return {++owner_, costs_};
        }

        session_parts_store::added kv_store::add_part(
            session_part part, std::uint64_t const owner, kv_costs const costs)
        {
            std::lock_guard<hpx::mutex> l(mtx_);
            try
            {
                check_owner(owner, "a part");
                if (ended_.contains(part.header.session_id))
                {
                    throw std::runtime_error(hpx::util::format(
                        "the KV store refuses a part of {}: the session was "
                        "erased",
                        part.header.session_id));
                }
                session_parts_store::added const a =
                    store_.add(std::move(part));
                ++added_;
                costs_ = costs;
                return a;
            }
            catch (...)
            {
                ++refused_;
                throw;
            }
        }

        std::vector<session_part> kv_store::parts(std::string session_id,
            std::optional<session_kv_layout> const layout) const
        {
            session_parts_store::session stored;
            {
                std::lock_guard<hpx::mutex> l(mtx_);
                stored = store_.parts(session_id);
            }

            // The parts don't change, so they are read without the lock
            if (stored.empty())
                return {};
            std::vector<session_part const*> parts;
            parts.reserve(stored.size());
            std::ranges::transform(stored, std::back_inserter(parts),
                [](session_parts_store::stored_part const& p) {
                    return p.get();
                });
            return session_parts_with_layout(
                parts, layout.value_or(stored.front()->header.layout));
        }

        void kv_store::erase(std::string session_id, std::uint64_t const owner)
        {
            std::lock_guard<hpx::mutex> l(mtx_);
            check_owner(owner, "an erasure");
            ended_.insert(session_id);    // may throw: before the erasure
            store_.erase(session_id);
        }

        kv_store_stats kv_store::stats() const
        {
            std::lock_guard<hpx::mutex> l(mtx_);
            kv_store_stats s;
            s.sessions = store_.sessions();
            s.parts = store_.part_count();
            s.payload_bytes = store_.payload_bytes();
            s.added = added_;
            s.refused = refused_;
            s.owner = owner_;
            return s;
        }
    }    // namespace server

    kv_store create_kv_store(
        hpx::id_type const& where, std::string const& parts_directory)
    {
        return hpx::new_<server::kv_store>(
            hpx::named_target(where, hpx::find_root_locality()),
            parts_directory);
    }

    hpx::id_type create_kv_store_id(
        hpx::id_type const& where, std::string const& parts_directory)
    {
        return create_kv_store(where, parts_directory).get_id();
    }

    hpx::future<kv_store_stats> get_kv_store_stats(hpx::id_type const& store)
    {
        return kv_store(store).stats();
    }

    hpx::future<void> save_kv_store(
        hpx::id_type const& store, std::string const& path)
    {
        return hpx::util::save_checkpoint_to_file(kv_store(store), path);
    }

    hpx::id_type restore_kv_store_id(
        hpx::id_type const& where, std::string const& path)
    {
        return hpx::util::restore_checkpoint_from_file<kv_store>(where, path)
            .get()
            .get_id();
    }
}    // namespace agents
