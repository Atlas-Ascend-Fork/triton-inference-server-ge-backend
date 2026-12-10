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
#ifndef SHAPE_POLICY_H
#define SHAPE_POLICY_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace triton::backend::npu_ge::shape_policy {

// 形状的三种情况：
//   kStatic     : 所有维都是固定值，可以在加载期算好字节数并预分配
//   kDynamic    : rank 已知，至少一维是 -1，实际形状要等 GE 执行完才知道
//   kUnknownRank: 连 rank 都不知道（ONNX 里没有 shape 字段且 config 也没给）
enum class ShapeKind { kStatic, kDynamic, kUnknownRank };

// 最终采用的形状声明来自哪里
enum class DimSource { kNone, kConfig, kOnnx };

struct ShapeDecl {
    std::vector<int64_t> dims;
    std::vector<std::string> names;  // 与 dims 等长；无符号名时对应位置为空串
    bool present = false;            // config 里是否真的写了这个 input/output 块
};

struct ResolvedShape {
    bool ok = false;
    std::string error;
    ShapeKind kind = ShapeKind::kUnknownRank;
    DimSource source = DimSource::kNone;
    std::vector<int64_t> dims;  // 去掉 batch 维之后的形状；-1 表示运行期决定
    std::vector<std::string> names;
};

inline ShapeKind ClassifyDims(const std::vector<int64_t> &dims)
{
    if (dims.empty()) {
        return ShapeKind::kUnknownRank;
    }
    for (const int64_t dim : dims) {
        if (dim < 0) {
            return ShapeKind::kDynamic;
        }
    }
    return ShapeKind::kStatic;
}

// Triton 的 config 里 dims 不含 batch 维；max_batch_size != 0 时
// ONNX 的第一个维度是 batch，需要剥掉（与 AutoCompleteIO 的行为保持一致）。
inline std::vector<int64_t> StripLeadingBatch(const std::vector<int64_t> &dims, int64_t max_batch_size)
{
    if (max_batch_size == 0 || dims.empty()) {
        return dims;
    }
    return std::vector<int64_t>(dims.begin() + 1, dims.end());
}

inline std::vector<std::string> StripLeadingBatch(const std::vector<std::string> &names, int64_t max_batch_size)
{
    if (max_batch_size == 0 || names.empty()) {
        return names;
    }
    return std::vector<std::string>(names.begin() + 1, names.end());
}

inline ResolvedShape MakeError(const std::string &message)
{
    ResolvedShape result;
    result.ok = false;
    result.error = message;
    return result;
}

// 合并 config 与 ONNX 两边的形状声明，得出最终形状，三种情况分别是：
// 1. config 没写这一块 -> 以 ONNX 为准；ONNX 连 shape 都没有则报错（rank 未知，GE 建不出图）。
// 2. config 写了 -> 必须和 ONNX 的 rank 一致；每一维要么相等，要么模型侧是 -1。
// 3. config 写 -1 而模型侧是固定值 -> 报错。要让静态图变动态只能改图，
//    这不在 backend 的能力范围内，宁可明确报错也不要静默接受后运行期失败。
inline ResolvedShape ResolveShape(const ShapeDecl &config, const ShapeDecl &onnx, int64_t max_batch_size)
{
    const std::vector<int64_t> onnx_dims = StripLeadingBatch(onnx.dims, max_batch_size);
    const std::vector<std::string> onnx_names = StripLeadingBatch(onnx.names, max_batch_size);

    ResolvedShape result;

    // 情况一：config 没写这一块，完全按 ONNX 决定
    if (!config.present || config.dims.empty()) {
        if (onnx_dims.empty()) {
            return MakeError("model declares no shape and config.pbtxt provides no dims; cannot determine rank");
        }
        result.ok = true;
        result.source = DimSource::kOnnx;
        result.dims = onnx_dims;
        result.names = onnx_names;
        result.kind = ClassifyDims(onnx_dims);
        return result;
    }

    // 情况二：config 写了形状，和 ONNX 对齐校验
    if (onnx_dims.empty()) {
        return MakeError("model declares no shape; GE cannot build the graph without rank, so dims must be "
                         "declared in the model instead of config.pbtxt");
    }

    if (config.dims.size() != onnx_dims.size()) {
        return MakeError("config dims rank " + std::to_string(config.dims.size()) + " does not match model rank " +
                         std::to_string(onnx_dims.size()));
    }

    for (std::size_t i = 0; i < config.dims.size(); ++i) {
        const int64_t from_config = config.dims[i];
        const int64_t from_model = onnx_dims[i];
        if (from_model < 0) {
            continue;  // 模型侧本来就是动态维，直接沿用
        }
        if (from_config == from_model) {
            continue;
        }
        if (from_config < 0) {
            return MakeError("dim " + std::to_string(i) + " is " + std::to_string(from_model) +
                             " in model but -1 in config; making a static graph dynamic requires changing the "
                             "model graph and is not supported");
        }
        return MakeError("dim " + std::to_string(i) + " mismatch: config " + std::to_string(from_config) +
                         " vs model " + std::to_string(from_model));
    }

    result.ok = true;
    result.source = DimSource::kConfig;
    result.dims = config.dims;
    result.names = config.names.empty() ? onnx_names : config.names;
    result.kind = ClassifyDims(config.dims);
    return result;
}

inline bool IsDynamic(const ResolvedShape &shape)
{
    return shape.ok && shape.kind == ShapeKind::kDynamic;
}

// 输出是否可以在加载期就分配好固定大小的缓冲区
inline bool CanPreallocateOutput(const ResolvedShape &shape)
{
    return shape.ok && shape.kind == ShapeKind::kStatic;
}

// 还剩多少个未知维（< 0）；执行前仍有未知维的输出，形状只能等 GE 执行完再从 tensor 里取
inline std::size_t CountUnknownDims(const std::vector<int64_t> &dims)
{
    std::size_t unknown = 0;
    for (const int64_t dim : dims) {
        if (dim < 0) {
            ++unknown;
        }
    }
    return unknown;
}

// 输出形状是否必须在执行后才能确定
inline bool NeedsRuntimeShape(const std::vector<int64_t> &dims)
{
    return CountUnknownDims(dims) > 0;
}

}  // namespace triton::backend::npu_ge::shape_policy

#endif
