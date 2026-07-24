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

#include <migraphx/gpu/hip_graph.hpp>
#include <migraphx/gpu/hip.hpp>
#include <migraphx/errors.hpp>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {

void hip_graph::capture(hipStream_t stream, const std::function<void()>& f)
{
    if(stream == nullptr)
        MIGRAPHX_THROW("hip_graph: cannot capture on the null stream");
    reset();
    auto status = hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
    if(status != hipSuccess)
        MIGRAPHX_THROW("hip_graph: hipStreamBeginCapture failed: " + hip_error(status));
    try
    {
        f();
    }
    catch(...)
    {
        hipStreamEndCapture(stream, &graph);
        if(graph != nullptr)
        {
            hipGraphDestroy(graph);
            graph = nullptr;
        }
        throw;
    }
    status = hipStreamEndCapture(stream, &graph);
    if(status != hipSuccess)
        MIGRAPHX_THROW("hip_graph: hipStreamEndCapture failed: " + hip_error(status));
    status = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    if(status != hipSuccess)
        MIGRAPHX_THROW("hip_graph: hipGraphInstantiate failed: " + hip_error(status));
}

void hip_graph::launch(hipStream_t stream) const
{
    if(exec == nullptr)
        MIGRAPHX_THROW("hip_graph: no instantiated graph to launch");
    auto status = hipGraphLaunch(exec, stream);
    if(status != hipSuccess)
        MIGRAPHX_THROW("hip_graph: hipGraphLaunch failed: " + hip_error(status));
}

void hip_graph::reset()
{
    if(exec != nullptr)
    {
        hipGraphExecDestroy(exec);
        exec = nullptr;
    }
    if(graph != nullptr)
    {
        hipGraphDestroy(graph);
        graph = nullptr;
    }
}

} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
