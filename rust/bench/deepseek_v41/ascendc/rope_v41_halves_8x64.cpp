#include "pto/pto-inst.hpp"
using namespace pto;

template <typename Tensor>
static AICORE inline auto PTOAS__GLOBAL_TENSOR_DATA(Tensor &tensor)
    -> decltype(tensor.data()) {
  return tensor.data();
}


enum class PTOAutoSyncTailMode : int {
  kBarrierAll = 0,
  kSetWaitMte3ToSEvent0 = 1,
};

static AICORE inline void ptoas_auto_sync_tail(
    PTOAutoSyncTailMode mode = PTOAutoSyncTailMode::kBarrierAll) {
  switch (mode) {
  case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    break;
  case PTOAutoSyncTailMode::kBarrierAll:
  default:
    pipe_barrier(PIPE_ALL);
    break;
  }
}

template <typename Ptr>
static AICORE inline void PTOAS__DCCI_SINGLE_CACHE_LINE(Ptr ptr) {
  dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

AICORE void v41_rope_halves_8x64(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3, __gm__ float* v4) {
  using T = float;
  const int64_t v5 = 9216;
  const int64_t v6 = 8192;
  const int64_t v7 = 7168;
  const int64_t v8 = 6144;
  const int64_t v9 = 5120;
  const int64_t v10 = 4096;
  const int64_t v11 = 3072;
  const int64_t v12 = 2048;
  const int64_t v13 = 1024;
  const int64_t v14 = 0;
  // pto: %c1
  const int64_t v15 = 1;
  // pto: %c8
  const int64_t v16 = 8;
  // pto: %c32
  const int64_t v17 = 32;
  // pto: %c64
  const int64_t v18 = 64;
  // pto: %pto0
  const int64_t v19 = 1;
  // pto: %pto0
  const int64_t v20 = 1;
  // pto: %pto0
  const int64_t v21 = 1;
  // pto: %pto0
  int64_t v22 = v16 * v18;
  // pto: %pto0
  int64_t v23 = v21 * v22;
  // pto: %pto0
  pto::Shape<1, 1, 1, -1, -1> v24 = pto::Shape<1, 1, 1, -1, -1>(v19, v20, v21, v16, v18);
  // pto: %pto0
  pto::Stride<-1, -1, -1, -1, -1> v25 = pto::Stride<-1, -1, -1, -1, -1>(v20 * v23, v23, v22, v18, v15);
  // pto: %pto0
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v26 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v24, v25);
  // pto: %pto1
  __gm__ float* v27 = PTOAS__GLOBAL_TENSOR_DATA(v26);
  // pto: %pto1
  pto::Shape<1, 1, 1, 8, 32> v28 = pto::Shape<1, 1, 1, 8, 32>();
  // pto: %pto1
  pto::Stride<512, 512, 512, 64, 1> v29 = pto::Stride<512, 512, 512, 64, 1>();
  // pto: %pto1
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 32>, pto::Stride<512, 512, 512, 64, 1>, pto::Layout::ND> v30 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 32>, pto::Stride<512, 512, 512, 64, 1>, pto::Layout::ND>(v27, v28, v29);
  // pto: %pto2
  __gm__ float* v31 = PTOAS__GLOBAL_TENSOR_DATA(v26);
  // pto: %pto2
  unsigned v32 = 32;
  // pto: %pto2
  pto::Shape<1, 1, 1, 8, 32> v33 = pto::Shape<1, 1, 1, 8, 32>();
  // pto: %pto2
  pto::Stride<512, 512, 512, 64, 1> v34 = pto::Stride<512, 512, 512, 64, 1>();
  // pto: %pto2
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 32>, pto::Stride<512, 512, 512, 64, 1>, pto::Layout::ND> v35 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 32>, pto::Stride<512, 512, 512, 64, 1>, pto::Layout::ND>(v31 + v32, v33, v34);
  // pto: %pto3
  Tile<TileType::Vec, float, 8, 32, BLayout::RowMajor, 8, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v36;
  // pto: %pto3
  uint64_t v37 = (uint64_t) v14;
  TASSIGN(v36, v37);
  // pto: %pto4
  Tile<TileType::Vec, float, 8, 32, BLayout::RowMajor, 8, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v38;
  // pto: %pto4
  uint64_t v39 = (uint64_t) v13;
  TASSIGN(v38, v39);
  TLOAD(v36, v30);
  TLOAD(v38, v35);
  // pto: %pto5
  const int64_t v40 = 1;
  // pto: %pto5
  const int64_t v41 = 1;
  // pto: %pto5
  const int64_t v42 = 1;
  // pto: %pto5
  int64_t v43 = v16 * v17;
  // pto: %pto5
  int64_t v44 = v42 * v43;
  // pto: %pto5
  pto::Shape<1, 1, 1, -1, -1> v45 = pto::Shape<1, 1, 1, -1, -1>(v40, v41, v42, v16, v17);
  // pto: %pto5
  pto::Stride<-1, -1, -1, -1, -1> v46 = pto::Stride<-1, -1, -1, -1, -1>(v41 * v44, v44, v43, v17, v15);
  // pto: %pto5
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v47 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v45, v46);
  // pto: %pto6
  __gm__ float* v48 = PTOAS__GLOBAL_TENSOR_DATA(v47);
  // pto: %pto6
  pto::Shape<1, 1, 1, 8, 32> v49 = pto::Shape<1, 1, 1, 8, 32>();
  // pto: %pto6
  pto::Stride<256, 256, 256, 32, 1> v50 = pto::Stride<256, 256, 256, 32, 1>();
  // pto: %pto6
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 32>, pto::Stride<256, 256, 256, 32, 1>, pto::Layout::ND> v51 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 32>, pto::Stride<256, 256, 256, 32, 1>, pto::Layout::ND>(v48, v49, v50);
  // pto: %pto7
  Tile<TileType::Vec, float, 8, 32, BLayout::RowMajor, 8, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v52;
  // pto: %pto7
  uint64_t v53 = (uint64_t) v12;
  TASSIGN(v52, v53);
  TLOAD(v52, v51);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  // pto: %pto8
  const int64_t v54 = 1;
  // pto: %pto8
  const int64_t v55 = 1;
  // pto: %pto8
  const int64_t v56 = 1;
  // pto: %pto8
  int64_t v57 = v16 * v17;
  // pto: %pto8
  int64_t v58 = v56 * v57;
  // pto: %pto8
  pto::Shape<1, 1, 1, -1, -1> v59 = pto::Shape<1, 1, 1, -1, -1>(v54, v55, v56, v16, v17);
  // pto: %pto8
  pto::Stride<-1, -1, -1, -1, -1> v60 = pto::Stride<-1, -1, -1, -1, -1>(v55 * v58, v58, v57, v17, v15);
  // pto: %pto8
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v61 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v59, v60);
  // pto: %pto9
  __gm__ float* v62 = PTOAS__GLOBAL_TENSOR_DATA(v61);
  // pto: %pto9
  pto::Shape<1, 1, 1, 8, 32> v63 = pto::Shape<1, 1, 1, 8, 32>();
  // pto: %pto9
  pto::Stride<256, 256, 256, 32, 1> v64 = pto::Stride<256, 256, 256, 32, 1>();
  // pto: %pto9
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 32>, pto::Stride<256, 256, 256, 32, 1>, pto::Layout::ND> v65 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 32>, pto::Stride<256, 256, 256, 32, 1>, pto::Layout::ND>(v62, v63, v64);
  // pto: %pto10
  Tile<TileType::Vec, float, 8, 32, BLayout::RowMajor, 8, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v66;
  // pto: %pto10
  uint64_t v67 = (uint64_t) v11;
  TASSIGN(v66, v67);
  TLOAD(v66, v65);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  pipe_barrier(PIPE_ALL);
  // pto: %pto11
  Tile<TileType::Vec, float, 8, 32, BLayout::RowMajor, 8, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v68;
  // pto: %pto11
  uint64_t v69 = (uint64_t) v10;
  TASSIGN(v68, v69);
  // pto: %pto12
  Tile<TileType::Vec, float, 8, 32, BLayout::RowMajor, 8, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v70;
  // pto: %pto12
  uint64_t v71 = (uint64_t) v9;
  TASSIGN(v70, v71);
  // pto: %pto13
  Tile<TileType::Vec, float, 8, 32, BLayout::RowMajor, 8, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v72;
  // pto: %pto13
  uint64_t v73 = (uint64_t) v8;
  TASSIGN(v72, v73);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  TMUL(v68, v36, v52);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  TMUL(v70, v38, v66);
  pipe_barrier(PIPE_V);
  TSUB(v72, v68, v70);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  // pto: %pto14
  Tile<TileType::Vec, float, 8, 32, BLayout::RowMajor, 8, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v74;
  // pto: %pto14
  uint64_t v75 = (uint64_t) v7;
  TASSIGN(v74, v75);
  // pto: %pto15
  Tile<TileType::Vec, float, 8, 32, BLayout::RowMajor, 8, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v76;
  // pto: %pto15
  uint64_t v77 = (uint64_t) v6;
  TASSIGN(v76, v77);
  // pto: %pto16
  Tile<TileType::Vec, float, 8, 32, BLayout::RowMajor, 8, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v78;
  // pto: %pto16
  uint64_t v79 = (uint64_t) v5;
  TASSIGN(v78, v79);
  TMUL(v74, v38, v52);
  TMUL(v76, v36, v66);
  pipe_barrier(PIPE_V);
  TADD(v78, v74, v76);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
  pipe_barrier(PIPE_ALL);
  // pto: %pto17
  const int64_t v80 = 1;
  // pto: %pto17
  const int64_t v81 = 1;
  // pto: %pto17
  const int64_t v82 = 1;
  // pto: %pto17
  int64_t v83 = v16 * v18;
  // pto: %pto17
  int64_t v84 = v82 * v83;
  // pto: %pto17
  pto::Shape<1, 1, 1, -1, -1> v85 = pto::Shape<1, 1, 1, -1, -1>(v80, v81, v82, v16, v18);
  // pto: %pto17
  pto::Stride<-1, -1, -1, -1, -1> v86 = pto::Stride<-1, -1, -1, -1, -1>(v81 * v84, v84, v83, v18, v15);
  // pto: %pto17
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v87 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v85, v86);
  // pto: %pto18
  __gm__ float* v88 = PTOAS__GLOBAL_TENSOR_DATA(v87);
  // pto: %pto18
  pto::Shape<1, 1, 1, 8, 32> v89 = pto::Shape<1, 1, 1, 8, 32>();
  // pto: %pto18
  pto::Stride<512, 512, 512, 64, 1> v90 = pto::Stride<512, 512, 512, 64, 1>();
  // pto: %pto18
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 32>, pto::Stride<512, 512, 512, 64, 1>, pto::Layout::ND> v91 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 32>, pto::Stride<512, 512, 512, 64, 1>, pto::Layout::ND>(v88, v89, v90);
  // pto: %pto19
  __gm__ float* v92 = PTOAS__GLOBAL_TENSOR_DATA(v87);
  // pto: %pto19
  unsigned v93 = 32;
  // pto: %pto19
  pto::Shape<1, 1, 1, 8, 32> v94 = pto::Shape<1, 1, 1, 8, 32>();
  // pto: %pto19
  pto::Stride<512, 512, 512, 64, 1> v95 = pto::Stride<512, 512, 512, 64, 1>();
  // pto: %pto19
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 32>, pto::Stride<512, 512, 512, 64, 1>, pto::Layout::ND> v96 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 32>, pto::Stride<512, 512, 512, 64, 1>, pto::Layout::ND>(v92 + v93, v94, v95);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v91, v72);
  pipe_barrier(PIPE_MTE3);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
  TSTORE(v96, v78);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}