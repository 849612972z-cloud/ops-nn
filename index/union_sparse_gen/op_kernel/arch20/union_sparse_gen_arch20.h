/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef UNION_SPARSE_GEN_ARCH20_H
#define UNION_SPARSE_GEN_ARCH20_H

#include "kernel_operator.h"
#include "../union_sparse_gen_tiling_data.h"

namespace UnionSparseGenArch20 {
using namespace AscendC;

static constexpr int32_t kMetaWindow = kUnionSparseGenMetaWindow;
static constexpr int32_t kMetaPrefixStride = kUnionSparseGenPrefixStride;
static constexpr int32_t kMaxRows = 32;
static constexpr int32_t kMinGroupWidth = 8;
static constexpr int32_t kOutputSlots = 2;
static constexpr int32_t kPairWords = 2;
static constexpr int32_t kWordBytes = 4;
static constexpr int32_t kDmaBlockBytes = 32;
static constexpr int32_t kDmaWords = kDmaBlockBytes / kWordBytes;
static constexpr int32_t kBitsPerByte = 8;
static constexpr int32_t kBitsPerWord = kWordBytes * kBitsPerByte;
static constexpr int32_t kTableAlignmentBlocks = 64;
static constexpr int32_t kCompareLanes = 64;
static constexpr int32_t kTableUnroll = 2;
static constexpr int32_t kTableScratchBytes = 1024;
static constexpr int32_t kTableGuardBytes = 512;
static constexpr int32_t kSmallMembershipDomainBlocks = 128;
static constexpr int32_t kMinBatchedEntries = 512;
static constexpr int32_t kTableScanBlocksPerWork = 8;
static constexpr int32_t kSmallTableRowWork = 8;
static constexpr int32_t kLargeTableRowWork = 64;
static constexpr int32_t kScalarEntryWork = 2;
static constexpr int32_t kWorkComparisonScale = 10;
static constexpr int32_t kPreferredWorkScale = 9;
static constexpr uint32_t kAllQueryBits = 0xFFFFFFFFU;
static constexpr int32_t kAdaptiveVectorWidth = 512;
// dav-m200 MTE3 stores whole 32-byte blocks only, while scalar GM stores go
// through a non-coherent data cache and can clobber neighbouring words written
// by MTE3 or another core. Output writes are therefore streamed through small
// aligned UB staging buffers: full blocks are emitted with DataCopy and the
// trailing partial block is emitted as an overlapping block ending at the
// chunk end (every stream chunk is owned by exactly one core).
static constexpr int32_t kStreamWords = 8;
static constexpr int32_t kStreamTailWords = 16;
static constexpr int32_t kStreamStageOffset = 0;
static constexpr int32_t kStreamTailOffset = kStreamWords;
static constexpr int32_t kStreamFinalOffset = kStreamTailOffset + kStreamTailWords;
static constexpr int32_t kStreamWriterWords = kStreamFinalOffset + kStreamWords;
static constexpr int32_t kStreamWriterCount = 3;
static constexpr int32_t kStreamBufWords = kStreamWriterWords * kStreamWriterCount;
static constexpr int32_t kStreamChunkGroups = 8;

enum class Execution { Ordered, MembershipTable, MembershipAdaptive };

template <int32_t GroupWidth = 0, int32_t VectorWidth = 0, Execution Mode = Execution::Ordered>
class UnionSparseGen {
public:
    __aicore__ inline void Init(GM_ADDR sparseBlockIdx, GM_ADDR sparseBlockCount, GM_ADDR cuQ, GM_ADDR cuKv,
                                GM_ADDR usedQ, GM_ADDR usedKv, GM_ADDR unionIdx, GM_ADDR unionCount, GM_ADDR exactMask,
                                GM_ADDR workspace, const UnionSparseGenTilingData& t)
    {
        (void)workspace;
        BindGlobalBuffers(sparseBlockIdx, sparseBlockCount, cuQ, cuKv, usedQ, usedKv, unionIdx, unionCount, exactMask);
        LoadPlan(t, cuQ);
        InitBuffers();
        InitViewsAndState();
    }

    __aicore__ inline void Process() { ProcessGroups<Mode != Execution::Ordered>(); }

private:
    struct StreamWriter {
        int32_t offset;
        int64_t base;
        int64_t total;
        int64_t directEnd;
        int64_t pos;
        int32_t pend;
    };

    template <bool Extended>
    __aicore__ inline void ProcessGroups()
    {
        const int64_t block = GetBlockIdx();
        if (block >= usedCore_ || groups_ == 0) {
            return;
        }
        // Group chunks are boundaries at multiples of 8 groups so that every
        // per-core union_idx/mask/count range starts on a 32-byte boundary and
        // two cores never touch the same 32-byte block. A short tail window is
        // merged into the preceding chunk; each chunk then covers at least 8
        // output words in every tensor.
        const int64_t totalWork = usedCore_ * workPerCore_ + workTail_;
        if (totalWork <= 0) {
            WaitSlot(0);
            WaitSlot(1);
            SetMaskNorm();
            ResetMask();
            return;
        }
        const int64_t fullWindows = totalWork / kStreamChunkGroups;
        const int64_t tailGroups = totalWork % kStreamChunkGroups;
        int64_t chunkCount = 1;
        int64_t lastChunkSize = tailGroups;
        if (fullWindows != 0) {
            chunkCount = fullWindows;
            lastChunkSize = kStreamChunkGroups + tailGroups;
        }
        for (int64_t chunk = block; chunk < chunkCount; chunk += usedCore_) {
            const int64_t chunkStart = chunk * kStreamChunkGroups;
            const int64_t chunkSize = chunk == chunkCount - 1 ? lastChunkSize : kStreamChunkGroups;
            InitChunk(chunkStart, chunkSize);
            for (int64_t i = 0; i < chunkSize; ++i) {
                const int64_t flat = chunkStart + i;
                head_ = flat / groups_;
                outputBase_ = flat * capacity_;
                if (!Locate(flat % groups_)) {
                    rank_ = 0;
                    buffered_ = 0;
                    slot_ = 0;
                    BeginTile();
                    FinishGroupCount();
                    continue;
                }
                if constexpr (Extended) {
                    MergeMembership();
                } else {
                    Merge();
                }
            }
            WaitSlot(0);
            WaitSlot(1);
            FinalizeChunk();
        }
        WaitSlot(0);
        WaitSlot(1);
        SetMaskNorm();
        ResetMask();
    }

    __aicore__ inline void InitChunk(int64_t chunkStart, int64_t chunkSize)
    {
        const int64_t indexBase = chunkStart * capacity_;
        const int64_t indexLength = chunkSize * capacity_;
        InitWriter(writerIdx_, 0, indexBase, indexLength);
        InitWriter(writerMask_, kStreamWriterWords, indexBase * by_, indexLength * by_);
        InitWriter(writerCount_, 2 * kStreamWriterWords, chunkStart, chunkSize);
    }

    __aicore__ inline void FinalizeChunk()
    {
        FinalizeWriter(writerIdx_, indices_);
        FinalizeWriter(writerMask_, mask_);
        FinalizeWriter(writerCount_, outCounts_);
    }

    __aicore__ inline void InitWriter(StreamWriter& w, int32_t offset, int64_t base, int64_t total)
    {
        w.offset = offset;
        w.base = base;
        w.total = total;
        w.pos = 0;
        w.pend = 0;
        w.directEnd = total <= 2 * kStreamWords ?
                          0 :
                          (total - 2 * kStreamWords + kStreamWords - 1) / kStreamWords * kStreamWords;
    }

    __aicore__ inline void FlushStageBlock(StreamWriter& w, GlobalTensor<int32_t>& gm,
                                           LocalTensor<int32_t>& stage, int64_t absoluteWord)
    {
        (void)w;
        SToV();
        Adds(stage, stage, int32_t(0), kStreamWords);
        PipeBarrier<PIPE_V>();
        SToMte3();
        VToS();
        VToMte3();
        PipeBarrier<PIPE_ALL>();
        DataCopy(gm[absoluteWord], stage, uint32_t(kStreamWords));
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void FeedWriter(StreamWriter& w, GlobalTensor<int32_t>& gm, int64_t absoluteStartWord,
                                      LocalTensor<int32_t> src, int32_t n)
    {
        if (n <= 0) {
            return;
        }
        if (w.pos % kStreamWords == 0 && w.pend == 0 && n % kStreamWords == 0 &&
            w.pos + n <= w.directEnd) {
            DataCopy(gm[absoluteStartWord], src, uint32_t(n));
            w.pos += n;
            return;
        }
        auto stage = writeBuf_.Get<int32_t>()[w.offset + kStreamStageOffset];
        auto tail = writeBuf_.Get<int32_t>()[w.offset + kStreamTailOffset];
        int32_t used = 0;
        int64_t p = w.pos;
        int32_t remaining = n;
        while (remaining > 0 && p < w.directEnd) {
            int32_t roomStage = kStreamWords - w.pend;
            int32_t roomDirect = int32_t(w.directEnd - p);
            int32_t take = remaining;
            if (take > roomStage) {
                take = roomStage;
            }
            if (take > roomDirect) {
                take = roomDirect;
            }
            for (int32_t j = 0; j < take; ++j) {
                stage.SetValue(uint32_t(w.pend + j), src.GetValue(uint32_t(used + j)));
            }
            w.pend += take;
            used += take;
            remaining -= take;
            p += take;
            if (w.pend == kStreamWords) {
                FlushStageBlock(w, gm, stage, w.base + p - kStreamWords);
                w.pend = 0;
            }
        }
        if (remaining > 0) {
            const int64_t tailOffset = p - w.directEnd;
            for (int32_t j = 0; j < remaining; ++j) {
                tail.SetValue(int32_t(tailOffset + j), src.GetValue(uint32_t(used + j)));
            }
            p += remaining;
        }
        w.pos = p;
    }

    __aicore__ inline void FeedWriterWord(StreamWriter& w, int64_t absoluteWord, int32_t value)
    {
        // Count streams cover at most kStreamChunkGroups + 7 groups, so they
        // always fit in the 16-word tail buffer.
        const int64_t tailOffset = absoluteWord - w.base - w.directEnd;
        auto tail = writeBuf_.Get<int32_t>()[w.offset + kStreamTailOffset];
        tail.SetValue(int32_t(tailOffset), value);
        w.pos = absoluteWord - w.base + 1;
    }

    __aicore__ inline void FinalizeWriter(StreamWriter& w, GlobalTensor<int32_t>& gm)
    {
        if (w.total == 0) {
            return;
        }
        auto tail = writeBuf_.Get<int32_t>()[w.offset + kStreamTailOffset];
        auto finalStage = writeBuf_.Get<int32_t>()[w.offset + kStreamFinalOffset];
        if (w.total < kStreamWords) {
            // Only the global tail of an output tensor can be shorter than one
            // 32-byte block. Its allocation is a dedicated 32-byte-aligned block,
            // so the padded block stays inside this tensor's own storage.
            for (int32_t j = int32_t(w.total); j < kStreamWords; ++j) {
                tail.SetValue(j, int32_t(0));
            }
            SToV();
            Adds(tail, tail, int32_t(0), kStreamWords);
            PipeBarrier<PIPE_V>();
            SToMte3();
            VToS();
            VToMte3();
            PipeBarrier<PIPE_ALL>();
            DataCopy(gm[w.base], tail, uint32_t(kStreamWords));
            PipeBarrier<PIPE_ALL>();
            return;
        }
        const int64_t fullEnd = w.total / kStreamWords * kStreamWords;
        const int64_t remainder = w.total - fullEnd;
        if (remainder != 0) {
            const int32_t tailOffset = int32_t(w.total - kStreamWords - w.directEnd);
            for (int32_t j = 0; j < kStreamWords; ++j) {
                finalStage.SetValue(j, tail.GetValue(uint32_t(tailOffset + j)));
            }
        }
        SToV();
        Adds(tail, tail, int32_t(0), kStreamTailWords);
        if (remainder != 0) {
            Adds(finalStage, finalStage, int32_t(0), kStreamWords);
        }
        PipeBarrier<PIPE_V>();
        SToMte3();
        VToS();
        VToMte3();
        PipeBarrier<PIPE_ALL>();
        for (int64_t q = w.directEnd; q + kStreamWords <= fullEnd; q += kStreamWords) {
            DataCopy(gm[w.base + q], tail[int32_t(q - w.directEnd)], uint32_t(kStreamWords));
        }
        if (remainder != 0) {
            DataCopy(gm[w.base + w.total - kStreamWords], finalStage, uint32_t(kStreamWords));
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void BindGlobalBuffers(GM_ADDR sparseBlockIdx, GM_ADDR sparseBlockCount, GM_ADDR cuQ,
                                             GM_ADDR cuKv, GM_ADDR usedQ, GM_ADDR usedKv, GM_ADDR unionIdx,
                                             GM_ADDR unionCount, GM_ADDR exactMask)
    {
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sparseBlockIdx));
        counts_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sparseBlockCount));
        cuQ_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(cuQ));
        cuKv_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(cuKv));
        usedQ_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(usedQ));
        usedKv_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(usedKv));
        indices_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(unionIdx));
        outCounts_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(unionCount));
        mask_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(exactMask));
    }

    __aicore__ inline void LoadPlan(const UnionSparseGenTilingData& t, GM_ADDR cuQ)
    {
        batch_ = t.batchSize;
        totalQ_ = t.totalQ;
        topK_ = t.topK;
        groups_ = t.numGroups;
        capacity_ = t.unionCapacity;
        width_ = t.unionSize;
        by_ = t.blockY;
        nonCausal_ = t.maskType == 0;
        usedCore_ = t.usedCoreNum;
        workPerCore_ = t.workPerCore;
        workTail_ = t.workTail;
        hasQ_ = t.hasSeqUsedQ != 0;
        hasKv_ = t.hasSeqUsedKv != 0;
        hasCuQ_ = cuQ != nullptr;
        hasCuKv_ = t.hasCuSqlenKv != 0;
        fixedKv_ = t.fixedKvSeqlen;
        qSlot_ = t.qSlotSize;
        residual_ = t.residualBlockMode != 0;
        window_ = t.simdInputWindow;
        tile_ = t.simdTileBlocks;
        algorithmBytes_ = t.simdAlgorithmBytes;
    }

    __aicore__ inline int64_t MetadataBytes() const
    {
        return (hasCuQ_ ? kMetaPrefixStride * int64_t(sizeof(int64_t)) : 0) +
               (hasQ_ ? kMetaWindow * int64_t(sizeof(int32_t)) : 0) +
               (hasKv_ ? kMetaWindow * int64_t(sizeof(int32_t)) : kMetaPrefixStride * int64_t(sizeof(int64_t)));
    }

    __aicore__ inline void InitBuffers()
    {
        pipe_.InitBuffer(metaBuf_, MetadataBytes());
        pipe_.InitBuffer(inputBuf_, InputRows() * window_ * sizeof(int32_t));
        pipe_.InitBuffer(countBuf_, kMaxRows * sizeof(int32_t));
        pipe_.InitBuffer(pairBuf_, kOutputSlots * tile_ * kPairWords * sizeof(int32_t));
        pipe_.InitBuffer(outputBuf_, kOutputSlots * tile_ * by_ * sizeof(int32_t));
        pipe_.InitBuffer(algorithmBuf_, algorithmBytes_ > 0 ? algorithmBytes_ : kDmaBlockBytes);
        pipe_.InitBuffer(writeBuf_, kStreamBufWords * sizeof(int32_t));
    }

    __aicore__ inline void InitViewsAndState()
    {
        const int32_t prefixWindows = int32_t(hasCuQ_) + int32_t(!hasKv_);
        prefix_ = metaBuf_.Get<int64_t>();
        meta_ = metaBuf_.Get<int32_t>();
        kvPrefixOffset_ = hasCuQ_ ? kMetaPrefixStride : 0;
        usedMetaOffset_ = prefixWindows * 2 * kMetaPrefixStride;
        usedKvOffset_ = usedMetaOffset_ + (hasQ_ ? kMetaWindow : 0);
        rowData_ = inputBuf_.Get<int32_t>();
        cnt_ = countBuf_.Get<int32_t>();
        metaStart_ = -1;
        request_ = 0;
        requestGroup_ = 0;
        pending_[0] = false;
        pending_[1] = false;
        paddingReady_[0] = false;
        paddingReady_[1] = false;
    }

    __aicore__ inline int64_t AlignedCount(int64_t n, int64_t alignment) const
    {
        return (n + alignment - 1) / alignment * alignment;
    }

    __aicore__ inline void SToV()
    {
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
    }
    __aicore__ inline void VToS()
    {
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }
    __aicore__ inline void SToMte2()
    {
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    }
    __aicore__ inline void Mte2ToS()
    {
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    }
    __aicore__ inline void SToMte3()
    {
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    }
    __aicore__ inline void VToMte3()
    {
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    }

    template <typename T>
    __aicore__ inline void CopyInput(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t n)
    {
        if (n == 0) {
            return;
        }
        const uint32_t blockElements = kDmaBlockBytes / sizeof(T);
        const uint32_t aligned = AlignedCount(n, blockElements);
        SToMte2();
        DataCopy(dst, src, aligned);
        Mte2ToS();
        // The aligned transfer can include an over-read tail. Normalize that tail
        // in UB; every consumer still uses only the original logical count.
        for (uint32_t i = n; i < aligned; ++i) {
            dst.SetValue(i, T(0));
        }
    }

    __aicore__ inline void WaitSlot(int32_t slot)
    {
        if (!pending_[slot]) {
            return;
        }
        const event_t event = slot == 0 ? EVENT_ID1 : EVENT_ID2;
        WaitFlag<HardEvent::MTE3_S>(event);
        WaitFlag<HardEvent::MTE3_V>(event);
        pending_[slot] = false;
    }

    __aicore__ inline void BeginTile()
    {
        WaitSlot(slot_);
        auto pairs = pairBuf_.Get<int32_t>();
        pairIdx_ = pairs[slot_ * tile_ * kPairWords];
        pairMask_ = pairs[slot_ * tile_ * kPairWords + tile_].ReinterpretCast<uint32_t>();
        out_ = outputBuf_.Get<uint32_t>()[slot_ * tile_ * by_];
    }

    __aicore__ inline void LoadMeta(int64_t request)
    {
        const int64_t start = (request / kMetaWindow) * kMetaWindow;
        if (start == metaStart_) {
            return;
        }
        const int32_t n = batch_ - start < kMetaWindow ? batch_ - start : kMetaWindow;
        if (hasCuQ_) {
            CopyInput(prefix_, cuQ_[start], n + 1);
        }
        if (!hasKv_ && hasCuKv_) {
            CopyInput(prefix_[kvPrefixOffset_], cuKv_[start], n + 1);
        }
        if (hasQ_) {
            CopyInput(meta_[usedMetaOffset_], usedQ_[start], n);
        }
        if (hasKv_) {
            CopyInput(meta_[usedKvOffset_], usedKv_[start], n);
        }
        metaStart_ = start;
    }

    __aicore__ inline bool Locate(int64_t target)
    {
        if (target < requestGroup_) {
            request_ = 0;
            requestGroup_ = 0;
        }
        while (request_ < batch_) {
            LoadMeta(request_);
            const int32_t r = request_ - metaStart_;
            const int64_t qBase = hasCuQ_ ? prefix_.GetValue(r) : request_ * qSlot_;
            const int64_t remaining = totalQ_ - qBase;
            qLen_ = hasQ_ ? meta_.GetValue(usedMetaOffset_ + r) :
                            (hasCuQ_ ? prefix_.GetValue(r + 1) - qBase : (qSlot_ < remaining ? qSlot_ : remaining));
            kvLen_ = hasKv_ ?
                         meta_.GetValue(usedKvOffset_ + r) :
                         (hasCuKv_ ? prefix_.GetValue(kvPrefixOffset_ + r + 1) - prefix_.GetValue(kvPrefixOffset_ + r) :
                                     fixedKv_);
            const int64_t n = (qLen_ + Width() - 1) / Width();
            if (target < requestGroup_ + n) {
                q0_ = (target - requestGroup_) * Width();
                rows_ = qLen_ - q0_ < Width() ? qLen_ - q0_ : Width();
                qStart_ = qBase + q0_;
                logicalBlocks_ = (kvLen_ + by_ - 1) / by_;
                visibilityBase_ = nonCausal_ ? kvLen_ - 1 : kvLen_ - qLen_ + q0_;
                return true;
            }
            requestGroup_ += n;
            ++request_;
        }
        return false;
    }

    __aicore__ inline int64_t Width() const { return GroupWidth == 0 ? width_ : int64_t(GroupWidth); }
    __aicore__ inline int64_t InputRows() const { return VectorWidth == 0 ? kMaxRows : Width(); }

    __aicore__ inline void BeginGroupMerge()
    {
        rank_ = 0;
        buffered_ = 0;
        slot_ = 0;
        BeginTile();
        CopyInput(cnt_, counts_[head_ * totalQ_ + qStart_], rows_);
    }

    __aicore__ inline void FinishGroupCount()
    {
        const int64_t count = rank_;
        while (rank_ < capacity_) {
            const int32_t n = capacity_ - rank_ < tile_ ? capacity_ - rank_ : tile_;
            Flush(n, true);
        }
        WaitSlot(0);
        WaitSlot(1);
        // outputBase_/capacity_ is the flat (head, group) index owned by this core.
        FeedWriterWord(writerCount_, outputBase_ / capacity_, int32_t(count));
    }

    __aicore__ inline int64_t LoadMergeLimits()
    {
        int64_t entries = 0;
        for (int32_t r = 0; r < Width(); ++r) {
            pos_[r] = 0;
            limit_[r] = r < rows_ ? cnt_.GetValue(r) : 0;
            if (limit_[r] < 0) {
                limit_[r] = 0;
            }
            if (limit_[r] > topK_) {
                limit_[r] = topK_;
            }
            entries += limit_[r];
        }
        return entries;
    }

    __aicore__ inline void Next(int32_t row)
    {
        live_[row] = false;
        while (pos_[row] < limit_[row]) {
            const int32_t s = pos_[row] % window_;
            if (s == 0) {
                const int32_t remain = limit_[row] - pos_[row];
                const int32_t n = remain < window_ ? remain : window_;
                CopyInput(rowData_[row * window_], input_[(head_ * totalQ_ + qStart_ + row) * topK_ + pos_[row]], n);
            }
            const int32_t value = rowData_.GetValue(row * window_ + s);
            ++pos_[row];
            if (value >= 0 && int64_t(value) < logicalBlocks_) {
                value_[row] = value;
                live_[row] = true;
                return;
            }
        }
    }

    __aicore__ inline int32_t Winner(int32_t a, int32_t b)
    {
        if (a < 0) {
            return b;
        }
        if (b < 0) {
            return a;
        }
        return value_[a] <= value_[b] ? a : b;
    }

    __aicore__ inline void Update(int32_t row)
    {
        int32_t node = Width() + row;
        tree_[node] = live_[row] ? row : -1;
        for (node >>= 1; node; node >>= 1) {
            tree_[node] = Winner(tree_[node * 2], tree_[node * 2 + 1]);
        }
    }

    __aicore__ inline int32_t VisibilityRank(int32_t n, bool zero)
    {
        int32_t low = 0, high = n;
        while (low < high) {
            const int32_t mid = (low + high) / 2;
            const int64_t p = int64_t(pairIdx_.GetValue(mid)) * by_;
            const bool before = zero ? p < visibilityBase_ + rows_ : p + by_ - 1 <= visibilityBase_;
            if (before) {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        return low;
    }

    __aicore__ inline void ApplyBoundaryMask(int32_t boundaryFirst, int32_t boundaryEnd)
    {
        VToS();
        for (int32_t i = boundaryFirst; i < boundaryEnd; ++i) {
            const int64_t p = int64_t(pairIdx_.GetValue(i)) * by_;
            if (p + by_ - 1 <= visibilityBase_ && p + by_ - 1 < kvLen_) {
                continue;
            }
            if (p >= visibilityBase_ + rows_ || p >= kvLen_) {
                continue;
            }
            const uint32_t membership = pairMask_.GetValue(i);
            for (int32_t t = 0; t < by_; ++t) {
                const int64_t shift = p + t - visibilityBase_;
                const uint32_t value = p + t >= kvLen_ || shift >= rows_ ?
                                           0U :
                                           (shift <= 0 ? membership : membership & (kAllQueryBits << uint32_t(shift)));
                out_.SetValue(i * by_ + t, value);
            }
        }
    }

    __aicore__ inline void PreparePaddingTile(int32_t n)
    {
        if (!paddingReady_[slot_]) {
            SToV();
            const int32_t aligned = AlignedCount(n, kDmaWords);
            Duplicate(pairIdx_, int32_t(-1), aligned);
            Duplicate(out_, uint32_t(0), aligned * by_);
            paddingReady_[slot_] = n == tile_;
        }
    }

    __aicore__ inline void ExpandOutputMask(int32_t n)
    {
        paddingReady_[slot_] = false;
        const int32_t boundaryFirst = VisibilityRank(n, false);
        const int32_t boundaryEnd = VisibilityRank(n, true);
        const bool boundary = boundaryFirst < boundaryEnd;
        const int32_t zeroAligned = AlignedCount(boundaryEnd, kDmaWords);
        const int32_t end = zeroAligned < n ? zeroAligned : n;
        for (int32_t i = boundaryEnd; i < end; ++i) {
            pairMask_.SetValue(i, 0U);
        }
        const int32_t aligned = AlignedCount(n, kDmaWords);
        for (int32_t i = n; i < aligned; ++i) {
            pairMask_.SetValue(i, 0U);
        }
        SToV();
        if (zeroAligned < aligned) {
            Duplicate(pairMask_[zeroAligned], uint32_t(0), aligned - zeroAligned);
            PipeBarrier<PIPE_V>();
        }

        // The inactive output slot is scratch for byte offsets. Waiting for its
        // previous DMA makes the reuse safe while retaining exact current output.
        WaitSlot(slot_ ^ 1);
        paddingReady_[slot_ ^ 1] = false;
        auto offsets = outputBuf_.Get<uint32_t>()[(slot_ ^ 1) * tile_ * by_];
        Duplicate(out_, uint32_t(0), aligned * by_);
        for (int32_t i = 0; i < aligned * by_; ++i) {
            offsets.SetValue(i, uint32_t(i / by_ * kWordBytes));
        }
        SToV();
        Gather(out_, pairMask_, offsets, 0, uint32_t(aligned * by_));
        if (boundary) {
            ApplyBoundaryMask(boundaryFirst, boundaryEnd);
        }
    }

    __aicore__ inline void Flush(int32_t n, bool padding = false)
    {
        if (n > capacity_ - rank_) {
            Trap();
            return;
        }
        if (padding) {
            PreparePaddingTile(n);
        } else {
            ExpandOutputMask(n);
        }
        const int32_t aligned = AlignedCount(n, kDmaWords);
        // Scalar-written UB must pass through a vector operation before MTE3.
        SToV();
        Adds(pairIdx_, pairIdx_, int32_t(0), aligned);
        Adds(pairMask_.ReinterpretCast<int32_t>(), pairMask_.ReinterpretCast<int32_t>(), int32_t(0), aligned);
        Adds(out_.ReinterpretCast<int32_t>(), out_.ReinterpretCast<int32_t>(), int32_t(0), aligned * by_);
        PipeBarrier<PIPE_V>();
        SToMte3();
        VToS();
        VToMte3();
        PipeBarrier<PIPE_ALL>();
        FeedWriter(writerIdx_, indices_, outputBase_ + rank_, pairIdx_, n);
        FeedWriter(writerMask_, mask_, (outputBase_ + rank_) * by_, out_.ReinterpretCast<int32_t>(), n * by_);
        const event_t event = slot_ == 0 ? EVENT_ID1 : EVENT_ID2;
        SetFlag<HardEvent::MTE3_S>(event);
        SetFlag<HardEvent::MTE3_V>(event);
        pending_[slot_] = true;
        rank_ += n;
        buffered_ = 0;
        slot_ ^= 1;
        BeginTile();
    }

    __aicore__ inline void Emit(int32_t id, uint32_t membership)
    {
        pairIdx_.SetValue(buffered_, id);
        pairMask_.SetValue(buffered_, membership);
        ++buffered_;
        if (buffered_ == tile_) {
            Flush(buffered_);
        }
    }

    __aicore__ inline void Tree()
    {
        for (int32_t r = 0; r < Width(); ++r) {
            tree_[Width() + r] = live_[r] ? r : -1;
        }
        for (int32_t p = Width() - 1; p > 0; --p) {
            tree_[p] = Winner(tree_[2 * p], tree_[2 * p + 1]);
        }
        while (tree_[1] >= 0) {
            const int32_t id = value_[tree_[1]];
            uint32_t bits = 0;
            while (tree_[1] >= 0 && value_[tree_[1]] == id) {
                const int32_t r = tree_[1];
                bits |= 1U << uint32_t(r);
                do {
                    Next(r);
                } while (live_[r] && value_[r] == id);
                Update(r);
            }
            Emit(id, bits);
        }
    }

    __aicore__ inline void VectorMerge() { Tree(); }

    __aicore__ inline int64_t TableWork(int64_t entries, int32_t active) const
    {
        if (logicalBlocks_ <= kSmallMembershipDomainBlocks) {
            return entries + (AlignedCount(logicalBlocks_, kTableAlignmentBlocks) + kTableAlignmentBlocks) /
                                 kTableScanBlocksPerWork +
                   kSmallTableRowWork * active;
        }
        return entries + (logicalBlocks_ + kTableScanBlocksPerWork - 1) / kTableScanBlocksPerWork +
               kLargeTableRowWork * active;
    }

    __aicore__ inline bool PreferTable(int64_t entries, int32_t active)
    {
        if (logicalBlocks_ > kSmallMembershipDomainBlocks && entries < kMinBatchedEntries) {
            return false;
        }
        return kWorkComparisonScale * TableWork(entries, active) < kPreferredWorkScale * (kScalarEntryWork * entries);
    }

    __aicore__ inline void TableUpdate(int32_t id, __ubuf__ uint32_t* table, uint32_t upper, uint32_t bit, int32_t& last)
    {
        if (uint32_t(id) < upper && id != last) {
            table[id] = table[id] | bit;
            last = id;
        }
    }

    __aicore__ inline void TableFast(LocalTensor<uint32_t> table)
    {
        auto* tableAddress = reinterpret_cast<__ubuf__ uint32_t*>(table.GetPhyAddr());
        const uint32_t upper = uint32_t(logicalBlocks_);
        const int32_t windowSize = window_;
        for (int32_t r = 0; r < rows_; ++r) {
            if (!live_[r]) {
                continue;
            }
            const uint32_t bit = 1U << uint32_t(r);
            int32_t last = value_[r];
            tableAddress[last] |= bit;
            auto row = rowData_[r * windowSize];
            auto* rowAddress = reinterpret_cast<__ubuf__ int32_t*>(row.GetPhyAddr());
            const int64_t inputBase = (head_ * totalQ_ + qStart_ + r) * topK_;
            const int32_t limit = limit_[r];
            int32_t at = pos_[r], loaded = (at - 1) / windowSize;
            while (at < limit) {
                const int32_t window = at / windowSize;
                const int32_t start = window * windowSize;
                const int32_t available = limit - start;
                const int32_t n = available < windowSize ? available : windowSize;
                if (window != loaded) {
                    CopyInput(row, input_[inputBase + start], n);
                    loaded = window;
                }
                int32_t i = at - start;
                for (; i + kTableUnroll <= n; i += kTableUnroll) {
#pragma unroll
                    for (int32_t j = 0; j < kTableUnroll; ++j) {
                        TableUpdate(rowAddress[i + j], tableAddress, upper, bit, last);
                    }
                }
                for (; i < n; ++i) {
                    TableUpdate(rowAddress[i], tableAddress, upper, bit, last);
                }
                at = start + n;
            }
        }
    }

    __aicore__ inline void Table()
    {
        auto table = algorithmBuf_.Get<uint32_t>();
        Duplicate(table, uint32_t(0),
                  uint32_t(AlignedCount(logicalBlocks_, kTableAlignmentBlocks) + kTableAlignmentBlocks));
        VToS();
        TableFast(table);
        CompactTableRange(table, int32_t(logicalBlocks_), 0);
    }

    template <typename TableT>
    __aicore__ inline void CompactTableScalar(LocalTensor<TableT> table, int32_t start, int32_t n, int64_t base)
    {
        for (int32_t i = 0; i < n; ++i) {
            const uint32_t membership = uint32_t(table.GetValue(start + i));
            if (membership != 0) {
                Emit(int32_t(base + start + i), membership);
            }
        }
        if (buffered_) {
            Flush(buffered_);
        }
    }

    template <typename TableT>
    __aicore__ inline void CompactTableRange(LocalTensor<TableT> table, int32_t length, int64_t base)
    {
        const int32_t alignedTable = AlignedCount(length, kTableAlignmentBlocks) + kTableAlignmentBlocks;
        LocalTensor<uint8_t> selected = table[alignedTable].template ReinterpretCast<uint8_t>();
        const int32_t inputWords = InputRows() * window_;
        int32_t chunk = tile_ < inputWords / 2 ? tile_ : inputWords / 2;
        chunk = chunk / kCompareLanes * kCompareLanes;
        if (chunk < kCompareLanes) {
            CompactTableScalar(table, 0, length, base);
            return;
        }
        for (int32_t start = 0; start < length; start += chunk) {
            const int32_t n = length - start < chunk ? length - start : chunk;
            // Narrow public groups have membership bits 0..7, whose bit patterns
            // never alias floating negative zero. Wide groups use exact scalar scans.
            if (Width() > kMinGroupWidth) {
                CompactTableScalar(table, start, n, base);
                continue;
            }
            const uint32_t compared = AlignedCount(n, kCompareLanes);
            SToV();
            LocalTensor<uint32_t> memberships;
            if constexpr (sizeof(TableT) == 1) {
                auto halves = rowData_.ReinterpretCast<half>();
                auto numeric = rowData_[chunk].ReinterpretCast<float>();
                Cast(halves, table[start], RoundMode::CAST_NONE, compared);
                PipeBarrier<PIPE_V>();
                Cast(numeric, halves, RoundMode::CAST_NONE, compared);
                PipeBarrier<PIPE_V>();
                CompareScalar(selected, numeric, 0.0f, CMPMODE::NE, compared);
                memberships = rowData_[chunk].ReinterpretCast<uint32_t>();
            } else {
                CompareScalar(selected, table[start].template ReinterpretCast<float>(), 0.0f, CMPMODE::NE, compared);
                memberships = table[start].template ReinterpretCast<uint32_t>();
            }
            PipeBarrier<PIPE_V>();
            CreateVecIndex(rowData_, int32_t(base + start), compared);
            VToS();

            auto flags = selected.ReinterpretCast<uint32_t>();
            int32_t kept = 0;
            for (int32_t i = 0; i < n; ++i) {
                if ((flags.GetValue(i / kBitsPerWord) >> uint32_t(i % kBitsPerWord)) & 1U) {
                    out_.SetValue(kept, uint32_t(i * kWordBytes));
                    ++kept;
                }
            }
            if (kept < kCompareLanes) {
                CompactTableScalar(table, start, n, base);
                continue;
            }

            SToV();
            if constexpr (sizeof(TableT) == 1) {
                Cast(memberships.ReinterpretCast<int32_t>(), memberships.ReinterpretCast<float>(), RoundMode::CAST_NONE,
                     compared);
                PipeBarrier<PIPE_V>();
            }
            Gather(pairIdx_.ReinterpretCast<uint32_t>(), rowData_.ReinterpretCast<uint32_t>(), out_, 0, uint32_t(kept));
            Gather(pairMask_, memberships, out_, 0, uint32_t(kept));
            VToS();
            buffered_ = kept;
            Flush(buffered_);
        }
    }

    __aicore__ inline void MergeMultipleRows(int64_t entries, int32_t active)
    {
        const int64_t tableLength = AlignedCount(logicalBlocks_, kTableAlignmentBlocks) + kTableAlignmentBlocks;
        const int64_t tableBytes = tableLength * kWordBytes +
                                   AlignedCount(tableLength / kBitsPerByte, kDmaBlockBytes);
        if (PreferTable(entries, active) && tableBytes <= algorithmBytes_) {
            Table();
        } else {
            VectorMerge();
        }
    }

    __aicore__ inline void MergeScalarRows(int64_t entries)
    {
        int32_t active = 0, single = -1;
        for (int32_t r = 0; r < Width(); ++r) {
            Next(r);
            if (live_[r]) {
                ++active;
                single = r;
            }
        }
        if (active == 1) {
            while (live_[single]) {
                const int32_t id = value_[single];
                Emit(id, 1U << uint32_t(single));
                do {
                    Next(single);
                } while (live_[single] && value_[single] == id);
            }
        } else if (active > 1) {
            MergeMultipleRows(entries, active);
        }
    }

    template <typename TableT>
    __aicore__ inline void AccumulateMembershipChunk(LocalTensor<TableT> table, int64_t base, int32_t length)
    {
        auto* address = reinterpret_cast<__ubuf__ TableT*>(table.GetPhyAddr());
        for (int32_t row = 0; row < rows_; ++row) {
            const int64_t visible = nonCausal_ ? kvLen_ : kvLen_ - qLen_ + q0_ + row + 1;
            const int64_t bound = residual_ ? (visible > 0 ? visible / by_ : 0) : logicalBlocks_;
            const uint32_t bit = 1U << uint32_t(row);
            const int64_t count = cnt_.GetValue(row);
            const int32_t limit = int32_t(count < 0 ? 0 : (count > topK_ ? topK_ : count));
            const int64_t inputBase = (head_ * totalQ_ + qStart_ + row) * topK_;
            const int32_t readWindow = int32_t(InputRows()) * window_;
            for (int64_t at = 0; at < limit; at += readWindow) {
                const int32_t n = int32_t(limit - at < readWindow ? limit - at : readWindow);
                CopyInput(rowData_, input_[inputBase + at], n);
                auto* values = reinterpret_cast<__ubuf__ int32_t*>(rowData_.GetPhyAddr());
                UpdateMembership(values, n, address, uint32_t(base), uint32_t(length), uint32_t(bound), bit);
            }
            if (residual_ && visible > 0 && visible % by_ != 0) {
                const int64_t tail = visible / by_;
                if (tail >= base && tail < base + length) {
                    address[tail - base] |= TableT(bit);
                }
            }
        }
    }

    template <typename TableT>
    __aicore__ inline void UpdateMembership(__ubuf__ int32_t* values, int32_t n, __ubuf__ TableT* table, uint32_t base,
                                            uint32_t length, uint32_t upper, uint32_t bit)
    {
        if (base == 0 && upper <= length) {
            for (int32_t i = 0; i < n; ++i) {
                const uint32_t id = uint32_t(values[i]);
                if (id < upper) {
                    table[id] |= TableT(bit);
                }
            }
        } else {
            for (int32_t i = 0; i < n; ++i) {
                const uint32_t id = uint32_t(values[i]), offset = id - base;
                if (id < upper && offset < length) {
                    table[offset] |= TableT(bit);
                }
            }
        }
    }

    __aicore__ inline void MergeMembership()
    {
        if (Width() == kMinGroupWidth) {
            MergeMembershipTyped<uint8_t>();
        } else {
            MergeMembershipTyped<uint32_t>();
        }
    }

    template <typename TableT>
    __aicore__ inline void MergeMembershipTyped()
    {
        BeginGroupMerge();
        const int64_t chunkCapacity = ((algorithmBytes_ - kTableScratchBytes) / sizeof(TableT) /
                                       kTableAlignmentBlocks) * kTableAlignmentBlocks;
        auto table = algorithmBuf_.Get<TableT>();
        for (int64_t base = 0; base < logicalBlocks_; base += chunkCapacity) {
            const int32_t length = int32_t(logicalBlocks_ - base < chunkCapacity ? logicalBlocks_ - base : chunkCapacity);
            const int32_t aligned = AlignedCount(length, kTableAlignmentBlocks) + kTableAlignmentBlocks;
            SToV();
            Duplicate(table.template ReinterpretCast<uint32_t>(), uint32_t(0),
                      uint32_t(AlignedCount(aligned * sizeof(TableT) + kTableGuardBytes, kDmaBlockBytes) / kWordBytes));
            VToS();
            AccumulateMembershipChunk(table, base, length);
            CompactTableRange(table, length, base);
        }
        FinishGroupCount();
    }

    __aicore__ inline void Merge()
    {
        BeginGroupMerge();
        const int64_t entries = LoadMergeLimits();
        if (entries != 0) {
            MergeScalarRows(entries);
        }
        if (buffered_) {
            Flush(buffered_);
        }
        FinishGroupCount();
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> metaBuf_, inputBuf_, countBuf_, pairBuf_, outputBuf_, algorithmBuf_, writeBuf_;
    GlobalTensor<int32_t> input_, counts_, usedQ_, usedKv_, indices_, outCounts_, mask_;
    StreamWriter writerIdx_, writerMask_, writerCount_;
    GlobalTensor<int64_t> cuQ_, cuKv_;
    LocalTensor<int64_t> prefix_;
    LocalTensor<int32_t> meta_, rowData_, cnt_, pairIdx_;
    LocalTensor<uint32_t> pairMask_, out_;
    int64_t batch_, totalQ_, topK_, groups_, capacity_, width_, by_, usedCore_, workPerCore_, workTail_;
    int64_t head_, qStart_, q0_, qLen_, kvLen_, logicalBlocks_, visibilityBase_, outputBase_, rank_;
    int64_t metaStart_, request_, requestGroup_, algorithmBytes_, fixedKv_, qSlot_;
    int32_t rows_, window_, tile_, buffered_, slot_;
    int32_t kvPrefixOffset_, usedMetaOffset_, usedKvOffset_;
    bool hasQ_, hasKv_, hasCuQ_, hasCuKv_, residual_, pending_[kOutputSlots], paddingReady_[kOutputSlots], nonCausal_;
    int32_t pos_[kMaxRows], limit_[kMaxRows], value_[kMaxRows], tree_[2 * kMaxRows];
    bool live_[kMaxRows];
};
} // namespace UnionSparseGenArch20
#endif
