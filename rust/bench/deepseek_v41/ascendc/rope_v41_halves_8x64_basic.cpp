// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
//
// Device-verified basic-AscendC rewrite of rope_v41_halves_8x64.
// The PTO-emitted version (rope_v41_halves_8x64.cpp) uses pto/pto-inst.hpp instructions
// (TLOAD, TSTORE, TMUL, TASSIGN) which produce ELFs missing __CCE_Kernel metadata —
// those crash on device (error 507057). This version uses the managed AscendC API
// (TPipe, TBuf, DataCopy, Mul, Sub, Add) and passes device verification at max_rel 2.399e-6.
//
// Compile: ccec --cce-aicore-arch=dav-c220-vec --cce-aicore-only ... -o rope_halves_basic.elf
//
#include "kernel_operator.h"
using namespace AscendC;

// RoPE halves: out_lo = x_lo * cos - x_hi * sin
//              out_hi = x_hi * cos + x_lo * sin
// x is [8][64], cos/sin are [8][32], out is [8][64]
extern "C" __global__ __aicore__ void v41_rope_halves_basic(
    __gm__ float* x, __gm__ float* cos_tbl, __gm__ float* sin_tbl, __gm__ float* out) {
    if (GetBlockIdx() != 0) return;

    constexpr int ROWS = 8;
    constexpr int COLS = 64;
    constexpr int HALF = 32;
    constexpr int X_ELEMS = ROWS * COLS;    // 512
    constexpr int CS_ELEMS = ROWS * HALF;   // 256

    GlobalTensor<float> g_x, g_cos, g_sin, g_out;
    g_x.SetGlobalBuffer(x, X_ELEMS);
    g_cos.SetGlobalBuffer(cos_tbl, CS_ELEMS);
    g_sin.SetGlobalBuffer(sin_tbl, CS_ELEMS);
    g_out.SetGlobalBuffer(out, X_ELEMS);

    // 10 tiles of 256 f32 = 10240 bytes UB
    TPipe pipe;
    TBuf<QuePosition::VECCALC> calcBuf;
    pipe.InitBuffer(calcBuf, 10 * CS_ELEMS * sizeof(float));

    LocalTensor<float> local = calcBuf.Get<float>();
    LocalTensor<float> x_lo  = local[0];
    LocalTensor<float> x_hi  = local[256];
    LocalTensor<float> lcos  = local[512];
    LocalTensor<float> lsin  = local[768];
    LocalTensor<float> t0    = local[1024];
    LocalTensor<float> t1    = local[1280];
    LocalTensor<float> t2    = local[1536];
    LocalTensor<float> t3    = local[1792];
    LocalTensor<float> o_lo  = local[2048];
    LocalTensor<float> o_hi  = local[2304];

    // Strided load: x_lo = x[r][0:32], x_hi = x[r][32:64]
    DataCopyParams copyParams;
    copyParams.blockCount = ROWS;
    copyParams.blockLen = HALF * sizeof(float) / 32;  // 4 blocks of 32 bytes
    copyParams.srcStride = (COLS - HALF) * sizeof(float) / 32;
    copyParams.dstStride = 0;

    DataCopy(x_lo, g_x, copyParams);

    GlobalTensor<float> g_x_hi;
    g_x_hi.SetGlobalBuffer(x + HALF, X_ELEMS - HALF);
    DataCopy(x_hi, g_x_hi, copyParams);

    DataCopy(lcos, g_cos, CS_ELEMS);
    DataCopy(lsin, g_sin, CS_ELEMS);

    pipe_barrier(PIPE_ALL);

    // out_lo = x_lo * cos - x_hi * sin
    Mul(t0, x_lo, lcos, CS_ELEMS);
    Mul(t1, x_hi, lsin, CS_ELEMS);
    Sub(o_lo, t0, t1, CS_ELEMS);

    // out_hi = x_hi * cos + x_lo * sin
    Mul(t2, x_hi, lcos, CS_ELEMS);
    Mul(t3, x_lo, lsin, CS_ELEMS);
    Add(o_hi, t2, t3, CS_ELEMS);

    pipe_barrier(PIPE_ALL);

    // Strided store
    DataCopyParams storeParams;
    storeParams.blockCount = ROWS;
    storeParams.blockLen = HALF * sizeof(float) / 32;
    storeParams.srcStride = 0;
    storeParams.dstStride = (COLS - HALF) * sizeof(float) / 32;

    DataCopy(g_out, o_lo, storeParams);

    GlobalTensor<float> g_out_hi;
    g_out_hi.SetGlobalBuffer(out + HALF, X_ELEMS - HALF);
    DataCopy(g_out_hi, o_hi, storeParams);

    pipe_barrier(PIPE_ALL);
}
