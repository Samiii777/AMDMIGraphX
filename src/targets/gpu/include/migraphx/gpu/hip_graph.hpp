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
#ifndef MIGRAPHX_GUARD_RTGLIB_GPU_HIP_GRAPH_HPP
#define MIGRAPHX_GUARD_RTGLIB_GPU_HIP_GRAPH_HPP

#include <migraphx/gpu/config.hpp>
#include <migraphx/env.hpp>
#include <hip/hip_runtime_api.h>
#include <functional>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {

MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_ENABLE_HIP_GRAPH)

// Records the kernel-launch sequence of a single eval pass into a hipGraph and
// replays it as one submission on subsequent passes. Opt-in via
// MIGRAPHX_ENABLE_HIP_GRAPH; off by default. Only valid when the launch sequence
// and device buffer addresses are stable across passes (e.g. static-shape decode
// with preallocated I/O). The captured stream must not be the null stream and the
// captured region must not perform blocking host synchronization or host
// allocations.
struct hip_graph
{
    hip_graph() = default;

    hip_graph(const hip_graph&)            = delete;
    hip_graph& operator=(const hip_graph&) = delete;

    ~hip_graph() { reset(); }

    bool instantiated() const { return exec != nullptr; }

    // Capture the work enqueued by f() on stream into a hipGraph and instantiate
    // an executable graph. Throws on capture failure.
    void capture(hipStream_t stream, const std::function<void()>& f);

    // Replay the previously captured graph on stream.
    void launch(hipStream_t stream) const;

    void reset();

    private:
    hipGraph_t graph    = nullptr;
    hipGraphExec_t exec = nullptr;
};

} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx

#endif
