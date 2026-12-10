/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef OUTPUT_LAYOUT_H
#define OUTPUT_LAYOUT_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "output_size.h"

namespace triton::backend::npu_ge::output_layout {

// 一次 GE 执行里，batch 在多个 instance 之间的分配结果
struct BatchDistribution {
    bool ok = false;
    std::string error;
    std::vector<int> batches;  // 每个 instance 负责的 batch 数
    std::vector<int> offsets;  // 每个 instance 在合并 batch 里的起始偏移
    int total = 0;
};

// 与 Inference::CalculateBatchDistribution 相同的分配规则，额外做参数校验
inline BatchDistribution DistributeBatch(int batch_total, std::size_t instance_count)
{
    BatchDistribution result;
    if (instance_count == 0) {
        result.error = "instance_count is 0";
        return result;
    }
    if (batch_total < 0) {
        result.error = "batch_total is negative";
        return result;
    }

    const std::size_t base = static_cast<std::size_t>(batch_total) / instance_count;
    const std::size_t remainder = static_cast<std::size_t>(batch_total) % instance_count;

    result.batches.resize(instance_count, 0);
    result.offsets.resize(instance_count, 0);
    for (std::size_t i = 0; i < instance_count; ++i) {
        std::size_t count = base + (i < remainder ? 1 : 0);
        result.batches[i] = static_cast<int>(count);
        if (i > 0) {
            result.offsets[i] = result.offsets[i - 1] + result.batches[i - 1];
        }
    }
    result.total = batch_total;
    result.ok = true;
    return result;
}

// 输出字节数：静态形状按 dims 算，动态形状按 GE 返回的实际字节数算
struct OutputBytes {
    bool ok = false;
    std::string error;
    int64_t total_bytes = 0;  // 整个合并 batch 的字节数
    int64_t line_bytes = 0;   // 单个 batch 行的字节数
};

// 静态形状：dims 必须全部 >= 0，否则报错（对应 shape_policy 的 kStatic）
inline OutputBytes StaticOutputBytes(std::size_t element_size, const std::vector<int64_t> &dims, bool include_batch,
                                     int64_t batch_total)
{
    OutputBytes result;
    int64_t total = 0;
    int64_t line = 0;
    if (!CalculateOutputByteSizes(element_size, dims, include_batch, batch_total, 0, total, line)) {
        result.error = "output byte size is invalid or exceeds int64 range";
        return result;
    }
    result.ok = true;
    result.total_bytes = total;
    result.line_bytes = line;
    return result;
}

// 动态形状：total_bytes 来自 gert::Tensor::GetSize()，按 batch 均分得到每行字节数
inline OutputBytes RuntimeOutputBytes(int64_t total_bytes, int64_t batch_total)
{
    OutputBytes result;
    if (batch_total <= 0) {
        result.error = "batch_total must be positive for runtime output size";
        return result;
    }
    if (total_bytes <= 0) {
        result.error = "runtime output byte size is not positive";
        return result;
    }
    // G.EXP.22：取模和除法都放在 batch_total != 0 的显式分支内，扫描器才能确认除数非零
    if (batch_total != 0) {
        if (total_bytes % batch_total != 0) {
            result.error = "runtime output byte size is not divisible by batch_total";
            return result;
        }
        result.ok = true;
        result.total_bytes = total_bytes;
        result.line_bytes = total_bytes / batch_total;
        return result;
    }
    result.error = "batch_total must not be zero";
    return result;
}

// 第 offset 行在整块输出缓冲里的字节偏移
inline bool SliceByteOffset(int64_t line_bytes, int64_t offset, int64_t &out_offset)
{
    if (line_bytes < 0 || offset < 0) {
        return false;
    }
    if (line_bytes != 0 && offset > std::numeric_limits<int64_t>::max() / line_bytes) {
        return false;
    }
    out_offset = line_bytes * offset;
    return true;
}

// 运行期形状的输出在同一个合并 batch 里可能每个 item 大小不同（如 NonZero），
// 这里按 item 记录累计字节偏移：item_offsets[i] 是第 i 个 item 的起始字节，
// item_offsets[batch_total] 是整块缓冲的总字节数。
inline bool AppendItemBytes(std::vector<int64_t> &item_offsets, int start_item, int item_count, int64_t total_bytes,
                            std::string &error)
{
    if (start_item < 0 || item_count <= 0) {
        error = "invalid item range";
        return false;
    }
    const std::size_t end_item = static_cast<std::size_t>(start_item) + static_cast<std::size_t>(item_count);
    if (end_item + 1 > item_offsets.size()) {
        error = "item offsets are not sized for this batch";
        return false;
    }
    if (total_bytes < 0) {
        error = "runtime output byte size is negative";
        return false;
    }
    // G.EXP.22：取模、除法和使用它们的循环都放在 item_count != 0 的显式分支内
    if (item_count != 0) {
        if (total_bytes % item_count != 0) {
            error = "runtime output byte size is not divisible by the executed batch";
            return false;
        }
        const int64_t per_item = total_bytes / item_count;
        for (std::size_t i = static_cast<std::size_t>(start_item); i < end_item; ++i) {
            if (item_offsets[i] > std::numeric_limits<int64_t>::max() - per_item) {
                error = "runtime output offset exceeds int64 range";
                return false;
            }
            item_offsets[i + 1] = item_offsets[i] + per_item;
        }
        return true;
    }
    error = "executed batch must not be zero";
    return false;
}

// 取某个请求（在合并 batch 里占连续 item 区间）的起始字节偏移与总字节数
inline bool SliceItemRange(const std::vector<int64_t> &item_offsets, int start_item, int item_count,
                           int64_t &byte_offset, int64_t &byte_size, std::string &error)
{
    if (start_item < 0 || item_count <= 0) {
        error = "invalid item range";
        return false;
    }
    const std::size_t end_item = static_cast<std::size_t>(start_item) + static_cast<std::size_t>(item_count);
    if (end_item >= item_offsets.size()) {
        error = "item offsets are not sized for this batch";
        return false;
    }
    if (item_offsets[end_item] < item_offsets[static_cast<std::size_t>(start_item)]) {
        error = "item offsets are not monotonic";
        return false;
    }

    byte_offset = item_offsets[static_cast<std::size_t>(start_item)];
    byte_size = item_offsets[end_item] - byte_offset;
    return true;
}

// 主机缓冲扩容：返回需要新分配的容量，0 表示当前容量够用。
// 扩容时按 2 倍增长，避免每个 item 都重新分配。
inline int64_t NextHostCapacity(int64_t current_capacity, int64_t required_bytes)
{
    if (required_bytes <= current_capacity) {
        return 0;
    }
    if (current_capacity < 0 || required_bytes < 0) {
        return 0;
    }

    int64_t target = required_bytes;
    if (current_capacity > 0 && current_capacity <= std::numeric_limits<int64_t>::max() / 2) {
        target = std::max(target, current_capacity * 2);
    }
    return target;
}

// 一个请求内的多个 item 输出形状必须一致（Triton 的每个响应每个输出只有一份形状）。
// skip_first_dim 为 true 时忽略第一维（batch 维），由调用方按请求的 batch 数重填。
inline bool SameItemDims(const std::vector<std::vector<int64_t>> &item_dims, int start_item, int item_count,
                         bool skip_first_dim, std::string &error)
{
    if (start_item < 0 || item_count <= 0) {
        error = "invalid item range";
        return false;
    }
    const std::size_t end_item = static_cast<std::size_t>(start_item) + static_cast<std::size_t>(item_count);
    if (end_item > item_dims.size()) {
        error = "item dims are not sized for this batch";
        return false;
    }

    const std::size_t first = static_cast<std::size_t>(start_item);
    const std::vector<int64_t> &reference = item_dims[first];
    if (reference.empty()) {
        error = "runtime output shape was not resolved";
        return false;
    }

    const std::size_t from = skip_first_dim ? 1 : 0;
    for (std::size_t i = first + 1; i < end_item; ++i) {
        const std::vector<int64_t> &dims = item_dims[i];
        if (dims.size() != reference.size()) {
            error = "output shape differs between items of one request";
            return false;
        }
        for (std::size_t k = from; k < reference.size(); ++k) {
            if (dims[k] != reference[k]) {
                error = "output shape differs between items of one request";
                return false;
            }
        }
    }
    return true;
}

}  // namespace triton::backend::npu_ge::output_layout

#endif
