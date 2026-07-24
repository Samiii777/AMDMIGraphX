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
#ifndef MIGRAPHX_GUARD_MIGRAPHX_GRAPH_CAPTURE_HPP
#define MIGRAPHX_GUARD_MIGRAPHX_GRAPH_CAPTURE_HPP

#include <migraphx/config.hpp>
#include <migraphx/argument.hpp>
#include <functional>
#include <vector>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

struct context;

// Runs a single eval pass, optionally capturing/replaying it as a device graph.
using graph_capture_eval = std::function<std::vector<argument>(
    std::vector<context>&, const std::function<std::vector<argument>()>&)>;

// A target (currently the GPU target) registers a graph-capture handler here.
// When set, program::eval routes an eligible eval pass through it so the
// per-call kernel-launch sequence can be recorded once and replayed as a single
// submission. Off unless a handler is registered and its own opt-in gate passes.
MIGRAPHX_EXPORT void set_graph_capture_eval(graph_capture_eval f);
MIGRAPHX_EXPORT const graph_capture_eval& get_graph_capture_eval();

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx

#endif
