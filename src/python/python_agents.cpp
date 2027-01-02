//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The plugin with the agents whose tools are written in Python: each file of
// the configuration entry accretix.python_tools (--python-tools) is a kind of
// agent. The files are run by a Python in this process, and the tools are
// called on HPX threads. What a file has to look like is in accretix.py, whose
// source is a part of this library (accretix_module).

#include <hpx/modules/async_base.hpp>
#include <hpx/modules/async_local.hpp>
#include <hpx/modules/coroutines.hpp>
#include <hpx/modules/distribution_policies.hpp>
#include <hpx/modules/format.hpp>
#include <hpx/modules/futures.hpp>
#include <hpx/modules/ini.hpp>
#include <hpx/modules/plugin_factories.hpp>
#include <hpx/modules/runtime_components.hpp>
#include <hpx/modules/runtime_local.hpp>
#include <hpx/modules/string_util.hpp>
#include <hpx/modules/synchronization.hpp>
#include <hpx/modules/threading_base.hpp>

#include "agents/agent.hpp"
#include "agents/agent_factory.hpp"
#include "agents/conversation.hpp"
#include "agents/definition.hpp"
#include "python/accretix_module.hpp"

#include <pybind11/embed.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iterator>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace agents {

    namespace {

        // This thread may use Python. It is an HPX thread, whose stack Python
        // doesn't know: it is told where that ends, so that a recursion without
        // an end gives an error in Python, and doesn't end the process.
        class python_scope
        {
        public:
            python_scope()
            {
                char here;
                std::size_t const left =
                    (std::min) (static_cast<std::size_t>(
                                    hpx::threads::get_self()
                                        .get_available_stack_space()),
                        static_cast<std::size_t>(
                            hpx::threads::get_self_stacksize()) -
                            reserve);
                if (PyUnstable_ThreadState_SetStackProtection(
                        PyThreadState_Get(), &here - left, left) != 0)
                {
                    throw py::error_already_set();
                }
            }

            ~python_scope()
            {
                PyUnstable_ThreadState_ResetStackProtection(
                    PyThreadState_Get());
            }

            python_scope(python_scope const&) = delete;
            python_scope& operator=(python_scope const&) = delete;

        private:
            // of the stack, for the frames before this one: not all of HPX's
            // contexts know how much is left
            static constexpr std::size_t reserve = 16384;

            py::gil_scoped_acquire acquired_;
        };

        // Calls f on an HPX thread with a stack that is large enough for
        // Python, and waits for it. An exception of Python becomes a
        // std::runtime_error with its type and its text.
        template <typename F>
        auto with_python(F&& f)
        {
            namespace ex = hpx::execution::experimental;
            return hpx::async(ex::with_stacksize(hpx::launch::async,
                                  hpx::threads::thread_stacksize::large),
                hpx::annotated_function(
                    [&f]() -> std::invoke_result_t<F&> {
                        python_scope const scope;
                        std::string error;
                        try
                        {
                            return f();
                        }
                        catch (py::error_already_set const& e)
                        {
                            // without the traceback: the model reads this
                            error = hpx::util::format("{}: {}",
                                py::cast<std::string>(
                                    e.type().attr("__name__")),
                                py::cast<std::string>(py::str(e.value())));
                        }
                        throw std::runtime_error(error);
                    },
                    "run Python"))
                .get();
        }

        void start_python()
        {
            // the files are read again if one of them couldn't be used before
            if (Py_IsInitialized())
                return;

            hpx::async(
                hpx::execution::experimental::with_stacksize(
                    hpx::launch::async, hpx::threads::thread_stacksize::large),
                hpx::annotated_function(
                    [] {
                        PyConfig config;
                        PyConfig_InitPythonConfig(&config);
                        // they are HPX's
                        config.install_signal_handlers = 0;
                        // not next to the files
                        config.write_bytecode = 0;
                        py::initialize_interpreter(&config, 0, nullptr, false);

                        // so that other threads can use it. It is never ended:
                        // the tools are there as long as the program.
                        PyEval_SaveThread();
                    },
                    "start Python"))
                .get();
        }

        // What the function _load of accretix.py returns: name, version,
        // description, and for each tool its name, its description, the names,
        // types and descriptions of its parameters, its time limit in
        // milliseconds (0: none), whether it may run twice, and the function
        using python_tool = std::tuple<std::string, std::string,
            std::vector<std::array<std::string, 3>>, std::int64_t, bool,
            py::object>;
        using python_file = std::tuple<std::string, std::uint32_t, std::string,
            std::vector<python_tool>>;

        // The definition of a file's agent, and the texts it points to
        struct python_agent
        {
            std::deque<std::string> texts;
            definition d;
        };

        python_agent make_agent(py::handle load, std::string const& file)
        {
            python_agent agent;
            auto const keep = [&agent](std::string const& text) {
                return agent.texts.emplace_back(text).c_str();
            };

            auto const [name, version, description, tools] =
                py::cast<python_file>(load(file));
            agent.d.name = keep(name);
            agent.d.version = version;
            agent.d.description = keep(description);
            agent.d.instructions =
                "You answer questions with the help of tools. Use one tool at "
                "a time, and never guess what a tool can tell you. If a tool "
                "fails, read its error and call it again with other "
                "arguments. When you have the result, call answer.";

            // The arguments that its tools take, for a coordinator: each
            // once. A question is about some of the tools, not always all.
            std::string values;
            std::set<std::string> listed;
            for (auto const& [tool_name, text, parameters, limit, twice,
                     function] : tools)
            {
                tool& made = agent.d.tools.emplace_back();
                made.name = keep(tool_name);
                made.description = keep(text);
                for (auto const& [parameter, type, meaning] : parameters)
                {
                    made.parameters.push_back(
                        {keep(parameter), keep(type), keep(meaning)});
                    if (!meaning.empty() && listed.insert(meaning).second)
                        values += hpx::util::format(
                            "{} {}", values.empty() ? "" : ";", meaning);
                }
                made.result_name = "result";
                made.decimals = -1;
                made.time_limit = std::chrono::milliseconds(limit);
                made.may_run_twice = twice;

                // a reference that is never given back: hpx::function is
                // copied and destroyed by threads that don't use Python
                py::handle const call = function.inc_ref();
                made.run = [call](conversation const& c, step& s, services&) {
                    std::tie(s.result, s.tool_data) = with_python([&] {
                        return py::cast<std::pair<double, std::string>>(
                            call(s.call.arguments, s.call.texts,
                                py::bytes(c.tool_data)));
                    });
                };
            }
            agent.d.tools.push_back(answer_tool());
            if (!values.empty())
            {
                agent.d.question = keep("a complete question, with those of "
                                        "these values that it is about:" +
                    values);
            }
            return agent;
        }

        // The function _load of the module accretix, which the files import
        py::handle load_module()
        {
            auto const accretix =
                py::reinterpret_steal<py::module_>(PyModule_New("accretix"));
            if (!accretix)
                throw py::error_already_set();
            py::exec(accretix_module, accretix.attr("__dict__"));
            py::module_::import("sys").attr("modules")["accretix"] = accretix;
            return py::object(accretix.attr("_load")).release();
        }

        std::deque<python_agent> load_agents()
        {
            std::deque<python_agent> agents;
            std::string const files =
                hpx::get_config_entry("accretix.python_tools", "");
            if (files.empty())
                return agents;

            std::vector<std::string> names;
            hpx::string_util::split(
                names, files, hpx::string_util::is_any_of(","));

            start_python();
            py::handle const load = with_python(load_module);
            for (std::string const& name : names)
            {
                try
                {
                    agents.push_back(
                        with_python([&] { return make_agent(load, name); }));
                }
                catch (std::runtime_error const& e)
                {
                    throw std::runtime_error(hpx::util::format(
                        "the tools in {} can't be used: {}", name, e.what()));
                }
            }
            return agents;
        }

        // The configuration is read when the kinds are first needed (see
        // all_kinds in agents/definition.cpp)
        std::deque<python_agent> const& python_agents()
        {
            static hpx::once_flag loaded;
            static std::optional<std::deque<python_agent>> agents;
            hpx::call_once(loaded, [] { agents = load_agents(); });
            return *agents;
        }
    }    // namespace

    struct python_agent_factory : agent_factory_base
    {
        python_agent_factory(
            hpx::util::section const*, hpx::util::section const*, bool)
        {
        }

        std::vector<definition const*> get_definitions() const override
        {
            std::vector<definition const*> result;
            std::ranges::transform(python_agents(), std::back_inserter(result),
                [](python_agent const& a) { return &a.d; });
            return result;
        }

        hpx::future<hpx::id_type> create(
            hpx::named_target_distribution_policy const& where, conversation c,
            hpx::id_type const& model, hpx::id_type const& hub) const override
        {
            return hpx::new_<server::agent>(where, std::move(c), model, hub);
        }
    };
}    // namespace agents

HPX_REGISTER_PLUGIN_MODULE_DYNAMIC()

using accretix_agent_python_factory_type = agents::python_agent_factory;
HPX_REGISTER_PLUGIN_FACTORY_BASE(
    accretix_agent_python_factory_type, accretix_agent_python)
HPX_DEF_UNIQUE_PLUGIN_NAME(
    accretix_agent_python_factory_type, accretix_agent_python)
HPX_REGISTER_PLUGIN_REGISTRY_2(
    accretix_agent_python_factory_type, accretix_agent_python)
