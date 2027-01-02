//  Copyright (c) 2026-2027 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include <hpx/modules/naming_base.hpp>
#include <hpx/modules/synchronization.hpp>

#include "agents/conversation.hpp"
#include "model/language_model_options.hpp"
#include "model/model_counts.hpp"

#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>

namespace agents {

    // A language model that chooses the next call of a tool.
    //
    // It runs in the HPX engine of llama.cpp (tools/hpx-continuous-batch-gate
    // of the branch hpx-engine of TheHPXProject/llama.cpp): one HPX task that
    // decodes the requests of all agents together, so that many agents share
    // one copy of the model. A request returns a future, and the agent that
    // waits for it is suspended without using a core.
    //
    // For each request, the conversation is turned into a chat with the tools,
    // with the chat template of the model (chat_prompt.hpp). The reply of the
    // model is parsed into a call of a tool (reply_parsing.hpp). A call that
    // doesn't fit becomes an error step, which the model sees the next time.
    //
    // The engine keeps the cache of each agent's conversation after a step, and the next step of that agent prefills only what is
    // new. That needs a prompt that continues the previous prompt and its
    // reply, see with_generation_prompts in prompt_tokens.hpp.
    //
    // With a KV store (kv_store.hpp), the engine sends it a part of each
    // conversation's cache after each step, and the model claims the store
    // when it is created, so that only it writes there from then on. A
    // conversation this model hasn't seen yet, which a model before it had
    // (with a hub created again, or after the model's locality was lost),
    // is imported from the store's parts before its first request here
    // (kv_link.hpp).
    //
    // The interface doesn't show llama.cpp, so that only the files that
    // implement it need llama.cpp's headers. In a build without llama.cpp
    // (without ACCRETIX_WITH_LLAMA) the constructor throws.
    class language_model
    {
    public:
        explicit language_model(language_model_options const& options);

        // stops the engine, and frees the model
        ~language_model();

        language_model(language_model const&) = delete;
        language_model(language_model&&) = delete;
        language_model& operator=(language_model const&) = delete;
        language_model& operator=(language_model&&) = delete;

        // Asks the model for the next call of a tool, or for several if the
        // agent asks others (definition::coordinates). A reply that isn't a
        // call gives one call without a name, which run_tool reports as an
        // error. The agent has asked at the time `asked`, which may have been
        // before there was a place for it (option --model-times). Throws
        // request_cancelled once the request is cancelled, and
        // hpx::exception if the conversation has no room for a reply.
        std::vector<tool_call> next_calls(conversation const& c,
            std::chrono::steady_clock::time_point asked,
            hpx::stop_token const& cancelled);

        // The conversation has its outcome: the engine frees its cache, and
        // the KV store forgets it and takes none of its parts that are still
        // on their way (a newer owner keeps it). Throws if the store refuses.
        void end(conversation const& c);

        // The next KV store, once the state locality with the current one
        // is lost (see state_locality): claims it and sends the parts there.
        // Its sessions start empty, so the store refuses a part that
        // doesn't start at 0, and the engine sends the session from its
        // beginning with its next part; a conversation it can't import is
        // prefilled. generation: the store's, one that isn't newer than the
        // current one is ignored. Throws for a model without a KV store.
        void use_store(hpx::id_type const& kv_store, std::uint64_t generation);

        // What it has done so far, from any thread, without the times of the
        // first known requests
        model_report get_counts(std::int64_t known) const;

        // Ends the engine's task once the requests that are left are done.
        // next_calls throws after that.
        void stop();

    private:
        struct impl;
        std::unique_ptr<impl> impl_;
    };
}    // namespace agents
