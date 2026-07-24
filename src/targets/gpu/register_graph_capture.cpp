/*
 * The MIT License (MIT)
 *
 * Copyright (c) 2015-2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

#include <migraphx/graph_capture.hpp>
#include <migraphx/context.hpp>
#include <migraphx/env.hpp>
#include <migraphx/gpu/hip_graph.hpp>

#include <memory>
#include <unordered_map>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {

// Number of normal eval passes before capture, so first-use lazy allocations
// (rocBLAS/hipBLASLt/MIOpen handles and workspaces) are done and do not land in
// the captured graph.
static const int graph_capture_warmup = 2;

struct graph_capture_state
{
    hip_graph graph{};
    std::vector<argument> outputs{};
    int seen = 0;
};

static std::vector<argument>
run_with_graph_capture(std::vector<context>& contexts,
                       const std::function<std::vector<argument>()>& run_pass)
{
    // one state per context object (identified by its bound stream)
    static std::unordered_map<void*, std::unique_ptr<graph_capture_state>> states;

    auto queue   = contexts.front().get_queue();
    auto* stream = queue.unsafe_get() == nullptr ? nullptr : queue.get<hipStream_t>();
    if(stream == nullptr)
        return run_pass();

    auto& state = states[stream];
    if(not state)
        state = std::make_unique<graph_capture_state>();

    if(state->graph.instantiated())
    {
        state->graph.launch(stream);
        return state->outputs;
    }

    state->seen++;
    if(state->seen <= graph_capture_warmup)
        return run_pass();

    // Record the launch sequence; the captured ops only enqueue work, so the
    // output buffers are filled by launching the instantiated graph below. The
    // output handles point at the program's fixed device buffers and are reused
    // by every subsequent replay.
    state->graph.capture(stream, [&] { state->outputs = run_pass(); });
    state->graph.launch(stream);
    return state->outputs;
}

struct graph_capture_registrar
{
    graph_capture_registrar()
    {
        if(enabled(MIGRAPHX_ENABLE_HIP_GRAPH{}))
            set_graph_capture_eval(&run_with_graph_capture);
    }
};

static graph_capture_registrar graph_capture_registrar_instance{};

} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
