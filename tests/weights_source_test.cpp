//  Copyright (c) 2026-2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The weights source and the loading of a model from it. With small files made
// here: what the source reads and refuses, and the source moving to another
// locality (weights_source_moved runs this on 2). With a model file as the
// argument: a model loaded from the source computes the same logits as one
// loaded from the file, as ggml's values and with some tensors as tiles. A
// stand-in for the device takes the tiles, whose "tiles" are ggml's bytes, so
// that the logits show whether each one came to its place.

#include <hpx/hpx.hpp>
#include <hpx/hpx_main.hpp>
#include <hpx/modules/testing.hpp>

#include "agents/buffer.hpp"
#include "model/load_weights.hpp"
#include "model/weights_file.hpp"
#include "model/weights_source.hpp"

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <ios>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <unistd.h>

using agents::weights_kind;

namespace {

    std::filesystem::path directory()
    {
        return std::filesystem::temp_directory_path() /
            ("accretix-weights-" + std::to_string(::getpid()));
    }

    std::vector<char> read_file(std::string const& path)
    {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        std::vector<char> bytes(static_cast<std::size_t>(in.tellg()));
        in.seekg(0);
        in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        return bytes;
    }

    void write_file(std::string const& path, std::vector<char> const& bytes)
    {
        std::ofstream out(path, std::ios::binary);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        HPX_TEST(out.flush().good());
    }

    // A GGUF file with two matrices
    void write_small_model(std::string const& path)
    {
        std::unique_ptr<ggml_context, decltype(&ggml_free)> const context(
            ggml_init({std::size_t(1) << 20, nullptr, false}), &ggml_free);
        std::unique_ptr<gguf_context, decltype(&gguf_free)> const file(
            gguf_init_empty(), &gguf_free);
        gguf_set_val_str(file.get(), "general.architecture", "none");
        float first = 0;
        for (char const* name : {"a", "b"})
        {
            ggml_tensor* t =
                ggml_new_tensor_2d(context.get(), GGML_TYPE_F32, 64, 32);
            ggml_set_name(t, name);
            auto* values = static_cast<float*>(t->data);
            std::iota(values, values + ggml_nelements(t), first);
            first += 10000;
            gguf_add_tensor(file.get(), t);
        }
        HPX_TEST(gguf_write_to_file(file.get(), path.c_str(), false));
    }

    template <typename T>
    void put(std::vector<char>& bytes, T const value)
    {
        char raw[sizeof(T)];
        std::memcpy(raw, &value, sizeof(T));
        bytes.insert(bytes.end(), raw, raw + sizeof(T));
    }

    std::uint64_t checksum(void const* data, std::size_t size)
    {
        agents::weights_checksum sum;
        sum.add(data, size);
        return sum.value();
    }

    // A file as llama-tensix-weights writes it, with the tensors of the model
    // that `wanted` names, and ggml's bytes as their tiles. Returns the size of
    // the header, without its checksum.
    std::size_t write_converted(std::string const& model_path,
        std::string const& path,
        std::function<bool(std::string const&)> const& wanted)
    {
        std::vector<char> const model = read_file(model_path);
        std::unique_ptr<gguf_context, decltype(&gguf_free)> const file(
            gguf_init_from_file(model_path.c_str(), {true, nullptr}),
            &gguf_free);
        std::size_t const start = gguf_get_data_offset(file.get());

        std::vector<std::int64_t> ids(
            static_cast<std::size_t>(gguf_get_n_tensors(file.get())));
        std::iota(ids.begin(), ids.end(), 0);
        std::erase_if(ids, [&](std::int64_t const id) {
            return !wanted(gguf_get_tensor_name(file.get(), id));
        });

        std::vector<char> data, list;
        for (std::int64_t const id : ids)
        {
            std::string const name = gguf_get_tensor_name(file.get(), id);
            std::size_t const size = gguf_get_tensor_size(file.get(), id);
            char const* const bytes =
                model.data() + start + gguf_get_tensor_offset(file.get(), id);
            put(list, static_cast<std::uint32_t>(name.size()));
            list.insert(list.end(), name.begin(), name.end());
            put(list,
                static_cast<std::uint32_t>(
                    gguf_get_tensor_type(file.get(), id)));
            put(list, std::uint32_t(1));
            std::int64_t const* const ne = gguf_get_tensor_ne(file.get(), id);
            put(list, static_cast<std::uint64_t>(ne[0]));
            put(list, static_cast<std::uint64_t>(ne[1]));
            put(list, static_cast<std::uint64_t>(data.size()));
            put(list, static_cast<std::uint64_t>(size));
            put(list, checksum(bytes, size));
            data.insert(data.end(), bytes, bytes + size);
        }

        std::uint64_t const of_model[] = {
            checksum(model.data(), start), model.size()};
        std::size_t const data_offset =
            (48 + list.size() + 8 + 4095) / 4096 * 4096;
        std::vector<char> all;
        for (char const c : std::string("TTWEIGHT"))
            all.push_back(c);
        put(all, std::uint32_t(1));
        put(all, std::uint32_t(4));
        put(all, checksum(of_model, sizeof(of_model)));
        put(all, static_cast<std::uint64_t>(data_offset));
        put(all, static_cast<std::uint64_t>(data.size()));
        put(all, static_cast<std::uint32_t>(ids.size()));
        put(all, std::uint32_t(0));
        all.insert(all.end(), list.begin(), list.end());
        std::size_t const header = all.size();
        put(all, checksum(all.data(), header));
        all.resize(data_offset);
        all.insert(all.end(), data.begin(), data.end());
        write_file(path, all);
        return header;
    }

    // whether f throws an error with this text
    template <typename F>
    bool throws(F const& f, std::string const& text)
    {
        try
        {
            f();
        }
        catch (std::exception const& e)
        {
            std::cout << "refused: " << e.what() << '\n';
            return std::string(e.what()).find(text) != std::string::npos;
        }
        return false;
    }

    // The source gives what is in the two files
    void test_reads(agents::weights_source const& source,
        std::string const& model, std::string const& converted)
    {
        std::vector<char> const m = read_file(model);
        std::vector<char> const c = read_file(converted);
        agents::weights_info const info = source.info().get();
        HPX_TEST(info.metadata.size() < m.size());
        HPX_TEST(std::ranges::equal(info.metadata,
            std::vector<char>(m.begin(),
                m.begin() +
                    static_cast<std::ptrdiff_t>(info.metadata.size()))));

        HPX_TEST_EQ(info.converted.size(), std::size_t(2));
        for (agents::converted_tensor const& t : info.converted)
        {
            HPX_TEST_EQ(t.rows, std::uint64_t(64));
            HPX_TEST_EQ(t.columns, std::uint64_t(32));
            agents::buffer<char> const tiles =
                source.read(weights_kind::converted, t.offset, t.size).get();
            HPX_TEST_EQ(checksum(tiles.data(), tiles.size()), t.checksum);
        }

        agents::buffer<char> const end =
            source.read(weights_kind::gguf, m.size() - 100, 100).get();
        HPX_TEST(std::equal(end.begin(), end.end(), m.end() - 100, m.end()));
        HPX_TEST(throws(
            [&]() {
                source.read(weights_kind::gguf, m.size() - 100, 101).get();
            },
            "has no"));
        HPX_TEST(throws(
            [&]() {
                source.read(weights_kind::converted, ~std::uint64_t(0), 2)
                    .get();
            },
            "has no"));
        HPX_TEST_EQ(c.size() % 4096, std::size_t(0));
    }

    void test_source(std::string const& model, std::string const& converted)
    {
        agents::weights_source const source =
            agents::create_weights_source(hpx::find_here(), model, converted);
        test_reads(source, model, converted);

        std::size_t moves = 0;
        for (hpx::id_type const& where : hpx::find_remote_localities())
        {
            hpx::components::migrate(source, where).get();
            HPX_TEST(hpx::get_colocation_id(
                         hpx::launch::sync, source.get_id()) == where);
            test_reads(source, model, converted);
            ++moves;
        }
        std::cout << "moved to " << moves << " other localities\n";
    }

    void test_refused(std::string const& model, std::string const& converted,
        std::size_t const header)
    {
        auto const refused = [&](std::string const& m, std::string const& c,
                                 std::string const& why) {
            return throws(
                [&]() {
                    agents::create_weights_source(hpx::find_here(), m, c);
                },
                why);
        };
        HPX_TEST(refused(model + ".missing", converted, "can't open"));
        HPX_TEST(refused(model, converted + ".missing", "can't open"));
        HPX_TEST(refused(converted, {}, "isn't a readable GGUF file"));
        HPX_TEST(refused(model, model, "the converted weights"));

        std::vector<char> const good = read_file(converted);
        std::string const bad = converted + ".bad";
        auto const changed = [&](std::size_t const at, int const bits,
                                 bool const checksum_right,
                                 std::string const& why) {
            std::vector<char> bytes = good;
            bytes[at] = static_cast<char>(bytes[at] ^ bits);
            if (checksum_right)
            {
                std::uint64_t const sum = checksum(bytes.data(), header);
                std::memcpy(bytes.data() + header, &sum, sizeof(sum));
            }
            write_file(bad, bytes);
            return refused(model, bad, why);
        };

        // The list of tensors is at 48: the length of the name, the name (1
        // byte), the type, the form, two sizes, the offset, the size and the
        // checksum
        for (std::size_t const at : {16, 48, 53, 93})
            HPX_TEST(changed(at, 1, false, "the header is"));
        HPX_TEST(changed(8, 1, true, "unknown format version"));
        HPX_TEST(changed(16, 1, true, "another model"));
        HPX_TEST(changed(57, 1, true, "isn't in tiles"));
        HPX_TEST(changed(84, 1, true, "isn't in the file"));
        HPX_TEST(changed(92, 1, true, "isn't in the file"));
        HPX_TEST(changed(105, 'a' ^ 'b', true, "is there twice"));

        std::vector<char> cut = good;
        cut.resize(cut.size() - 1);
        write_file(bad, cut);
        HPX_TEST(refused(model, bad, "the file is cut off"));
        cut.resize(100);
        write_file(bad, cut);
        HPX_TEST(refused(model, bad, "the header is damaged"));

        // the same metadata in a file of another size
        std::vector<char> longer = read_file(model);
        longer.resize(longer.size() + 32);
        write_file(model + ".longer", longer);
        HPX_TEST(refused(model + ".longer", converted, "another model"));
    }

    std::vector<float> logits(llama_model* const model)
    {
        llama_context_params params = llama_context_default_params();
        params.n_ctx = 64;
        params.n_batch = 64;
        params.n_threads = params.n_threads_batch = 1;
        llama_context_ptr const context(llama_init_from_model(model, params));
        HPX_TEST(context != nullptr);
        std::vector<llama_token> const tokens = {1, 100, 2000, 300, 4000, 5};
        llama_batch_ext_ptr const batch(llama_batch_ext_init(context.get()));
        for (llama_pos pos = 0; llama_token const token : tokens)
        {
            std::int32_t const i =
                llama_batch_ext_add_token(batch.get(), 0, token);
            HPX_TEST(llama_batch_ext_set_pos(batch.get(), i, &pos));
            ++pos;
            if (token == tokens.back())
                HPX_TEST(
                    llama_batch_ext_set_output_logits(batch.get(), i, true));
        }
        HPX_TEST_EQ(llama_process(
                        context.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()),
            0);
        float const* const l = llama_get_logits_ith(context.get(), -1);
        return {l, l + llama_vocab_n_tokens(llama_model_get_vocab(model))};
    }

    void test_model(std::string const& model, std::string const& converted)
    {
        llama_backend_init();
        llama_model_params params = llama_model_default_params();
        // as llama_model_init_from_user() does, with which load_model() loads
        params.use_extra_bufts = false;
        std::vector<float> const expected = logits(
            llama_model_ptr(llama_model_load_from_file(model.c_str(), params))
                .get());

        auto const in_tiles = [](std::string const& name) {
            return name.find("attn_q.weight") != std::string::npos ||
                name.find("ffn_down.weight") != std::string::npos ||
                name == "token_embd.weight";
        };
        write_converted(model, converted, in_tiles);

        // the pages are larger than any alignment of the pieces
        constexpr std::size_t page_size = 1088;
        std::size_t set = 0, got = 0;

        // The device's memory, which outlives the models: a new model finds in
        // its tensors what the one before has left there, at first zeros
        std::map<std::string, std::vector<char>> memory;
        std::vector<std::string> order;    // of the tensors
        agents::detail::tile_functions const stand_in = {
            [&](ggml_tensor const* t, std::size_t* page) {
                std::string const name = ggml_get_name(t);
                *page = page_size;
                if (!in_tiles(name))
                    return std::size_t(0);
                std::vector<char>& tiles = memory[name];
                tiles.resize(ggml_nbytes(t));
                ggml_backend_tensor_set(
                    const_cast<ggml_tensor*>(t), tiles.data(), 0, tiles.size());
                order.push_back(name);
                return tiles.size();
            },
            [&](ggml_tensor const* t, std::size_t offset, std::size_t size,
                void const* data) {
                HPX_TEST_EQ(offset % page_size, std::size_t(0));
                ggml_backend_tensor_set(
                    const_cast<ggml_tensor*>(t), data, offset, size);
                std::memcpy(
                    memory[ggml_get_name(t)].data() + offset, data, size);
                set += size;
                return true;
            },
            [&](ggml_tensor const* t, std::size_t offset, std::size_t size,
                void* data) {
                HPX_TEST_EQ(offset % page_size, std::size_t(0));
                ggml_backend_tensor_get(t, data, offset, size);
                got += size;
                return true;
            }};

        auto const load = [&](std::string const& tiles,
                              agents::detail::tile_functions const& device) {
            agents::detail::loaded_weights loaded;
            set = got = 0;
            order.clear();
            llama_model_ptr const m = agents::detail::load_model(
                agents::create_weights_source(hpx::find_here(), model, tiles),
                params, device, &loaded);
            HPX_TEST(logits(m.get()) == expected);
            HPX_TEST_EQ(loaded.tiles, set);
            HPX_TEST(loaded.values != 0);
            std::cout << loaded.tiles << " bytes as tiles, " << loaded.values
                      << " as values, " << loaded.kept << " kept\n";
            return loaded;
        };
        HPX_TEST_EQ(load({}, {}).tiles, std::size_t(0));
        HPX_TEST_EQ(load({}, stand_in).tiles, std::size_t(0));
        HPX_TEST_EQ(load(converted, {}).tiles, std::size_t(0));
        agents::detail::loaded_weights const first = load(converted, stand_in);
        HPX_TEST(first.tiles != 0);
        HPX_TEST_EQ(first.kept, std::size_t(0));

        // the next model finds all of the tiles, but not on a device that
        // can't read them, or fails at it
        std::size_t const all = first.tiles;
        auto const loads = [&](agents::detail::tile_functions const& device,
                               std::size_t const kept) {
            agents::detail::loaded_weights const l = load(converted, device);
            HPX_TEST_EQ(l.kept, kept);
            HPX_TEST_EQ(l.tiles, all - kept);
            HPX_TEST_EQ(l.values, first.values);
        };
        loads(stand_in, all);
        HPX_TEST_EQ(got, all);
        agents::detail::tile_functions unreadable = stand_in;
        unreadable.get = nullptr;
        loads(unreadable, 0);
        unreadable.get = [](auto&&...) { return false; };
        loads(unreadable, 0);

        // The last byte of the second tensor is wrong: only the first one is
        // kept, and the third isn't read
        HPX_TEST(order.size() > 2);
        std::string const second = order[1];
        std::size_t const kept = memory[order[0]].size();
        memory[second].back() = static_cast<char>(memory[second].back() ^ 1);
        loads(stand_in, kept);
        HPX_TEST_EQ(got, kept + memory[second].size());
        loads(stand_in, all);

        // Another program writes them. It knows the tensors from the loading
        // before: those that llama.cpp makes now have the same names.
        std::vector<ggml_tensor> known;
        ggml_tensor* loading = nullptr;
        std::size_t asked = 0;
        agents::detail::tile_functions written = stand_in;
        written.size = [&](ggml_tensor const* t, std::size_t* page) {
            std::size_t size = ggml_nbytes(t);
            if (t->data != nullptr)    // none of the known ones
            {
                loading = const_cast<ggml_tensor*>(t);
                size = stand_in.size(t, page);
            }
            // whole pages, also for the smallest model
            *page = ggml_nbytes(t);
            return size;
        };
        written.of_buffer = [&](ggml_tensor const* t) {
            std::vector<ggml_tensor const*> all;
            for (ggml_tensor const& k : known)
            {
                bool const same =
                    std::string_view(ggml_get_name(&k)) == ggml_get_name(t);
                all.push_back(same ? t : &k);
            }
            return all;
        };
        written.place = [&](ggml_tensor const* t) {
            std::size_t i = 0;
            while (
                std::string_view(ggml_get_name(&known[i])) != ggml_get_name(t))
                ++i;
            return agents::device_weights{.banks = 4,
                .free_end = known.size(),
                .tensors = {
                    {.page_size = ggml_nbytes(t), .pages = 1, .address = i}}};
        };
        bool writes = true;
        bool damages = false;    // the second tensor
        agents::detail::tile_writer const writer =
            [&](agents::device_weights const& list) {
                ++asked;
                std::vector<char> const file = read_file(converted);
                for (auto const& t : list.tensors)
                {
                    char const* const name = ggml_get_name(&known[t.address]);
                    std::vector<char>& tiles = memory[name];
                    tiles.assign(file.begin() + t.offset,
                        file.begin() + t.offset + t.pages * t.page_size);
                    if (damages && name == second)
                        tiles.back() = static_cast<char>(tiles.back() ^ 1);
                    if (std::string_view(name) == ggml_get_name(loading))
                    {
                        ggml_backend_tensor_set(
                            loading, tiles.data(), 0, tiles.size());
                    }
                }
                return writes;
            };
        auto const load_written = [&]() {
            agents::detail::loaded_weights loaded;
            asked = 0;
            llama_model_ptr const m = agents::detail::load_model(
                agents::create_weights_source(
                    hpx::find_here(), model, converted),
                params, written, &loaded, writer);
            HPX_TEST(logits(m.get()) == expected);
            HPX_TEST_EQ(loaded.tiles + loaded.kept + loaded.written, all);
            return loaded;
        };
        agents::detail::tile_functions const remembers = {
            [&](ggml_tensor const* t, std::size_t* page) {
                if (in_tiles(ggml_get_name(t)))
                {
                    known.push_back(*t);
                    known.back().data = nullptr;
                }
                return stand_in.size(t, page);
            },
            stand_in.set, stand_in.get};
        loads(remembers, all);

        // nobody is asked for what is there
        HPX_TEST_EQ(load_written().kept, all);
        HPX_TEST_EQ(asked, std::size_t(0));
        memory.clear();
        HPX_TEST_EQ(load_written().written, all);
        HPX_TEST_EQ(asked, std::size_t(1));

        // from the first one that is wrong
        memory[second].back() = static_cast<char>(memory[second].back() ^ 1);
        agents::detail::loaded_weights const some = load_written();
        HPX_TEST_EQ(some.kept, kept);
        HPX_TEST_EQ(some.written, all - kept);

        // what it has written wrong comes from the source, and all after it
        memory.clear();
        damages = true;
        agents::detail::loaded_weights const wrong_one = load_written();
        HPX_TEST_EQ(wrong_one.written, kept);
        HPX_TEST_EQ(wrong_one.tiles, all - kept);
        HPX_TEST_EQ(asked, std::size_t(1));
        damages = false;

        // it says that it hasn't written them
        memory.clear();
        writes = false;
        HPX_TEST_EQ(load_written().tiles, all);
        HPX_TEST_EQ(asked, std::size_t(1));

        // a model that was lost while it loaded the second tensor
        memory.clear();
        agents::detail::tile_functions dying = stand_in;
        dying.set = [&](ggml_tensor const* t, std::size_t offset,
                        std::size_t size, void const* data) {
            bool const dies = second == ggml_get_name(t);
            stand_in.set(t, offset, dies ? size / 2 : size, data);
            return !dies;
        };
        HPX_TEST(throws([&]() { load(converted, dying); }, "doesn't take"));
        loads(stand_in, kept);

        // the weights of another model: only the first tensor is read
        for (auto& [name, tiles] : memory)
            std::ranges::reverse(tiles);
        loads(stand_in, 0);
        HPX_TEST_EQ(got, kept);

        // a tile that got damaged after the header was written, and a device
        // that fails: no model
        memory.clear();
        std::vector<char> bytes = read_file(converted);
        bytes.back() = static_cast<char>(bytes.back() ^ 1);
        write_file(converted, bytes);
        HPX_TEST(throws([&]() { load(converted, stand_in); }, "are damaged"));
        agents::detail::tile_functions failing = stand_in;
        failing.set = [](auto&&...) { return false; };
        HPX_TEST(throws([&]() { load(converted, failing); }, "doesn't take"));

        // Metadata that don't fit the tensors, as llama.cpp refuses them in a
        // file, too: a layer fewer, and a matrix with its sizes exchanged,
        // which takes as many bytes
        std::string const wrong = converted + ".gguf";
        auto const refused = [&](std::string const& key, auto const& change,
                                 std::string const& why) {
            std::vector<char> bytes = read_file(model);
            auto const at =
                std::search(bytes.begin(), bytes.end(), key.begin(), key.end());
            HPX_TEST(at != bytes.end());
            change(&*at + key.size());
            write_file(wrong, bytes);
            return throws(
                [&]() {
                    agents::detail::load_model(
                        agents::create_weights_source(hpx::find_here(), wrong),
                        params, {});
                },
                why);
        };
        HPX_TEST(refused(
            ".block_count",
            [](char* const p) {
                std::uint32_t layers;    // after its type
                std::memcpy(&layers, p + 4, sizeof(layers));
                --layers;
                std::memcpy(p + 4, &layers, sizeof(layers));
            },
            "doesn't use the tensor"));
        HPX_TEST(refused(
            "blk.0.ffn_down.weight",
            [](char* const p) {
                // after the number of dimensions
                std::swap_ranges(p + 4, p + 12, p + 12);
            },
            "can't make a model"));
    }
}    // namespace

int main(int argc, char* argv[])
{
    std::filesystem::create_directories(directory());
    std::string const model = (directory() / "model.gguf").string();
    std::string const converted = (directory() / "converted").string();
    if (argc > 1)
    {
        test_model(argv[1], converted);
    }
    else
    {
        write_small_model(model);
        std::size_t const header =
            write_converted(model, converted, [](auto const&) { return true; });
        test_source(model, converted);
        test_refused(model, converted, header);
    }
    std::filesystem::remove_all(directory());
    return hpx::util::report_errors();
}
