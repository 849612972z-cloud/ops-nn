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
static constexpr int32_t kCountSlotWords = 8;
static constexpr int32_t kCountBlockGroups = 8;
static constexpr event_t kBalancedStageEvent = EVENT_ID6;
// Dense sorted membership table lives at algorithmBuf_ offset 0. The largest
// guarded uint32 table (1024 entries + alignment/guard + selected flag bytes)
// fits inside this reserve, and any cached offset table is placed after it.
static constexpr int64_t kDenseTableReserveBytes = 8192;
static constexpr int32_t kDenseTableMaxBlocks = 1024;
static constexpr int32_t kDenseTableWideMaxBlocks = 16384;

enum class Execution { Ordered, MembershipTable, MembershipAdaptive };

template <int32_t GroupWidth = 0, int32_t VectorWidth = 0, Execution Mode = Execution::Ordered>
class UnionSparseGen {
public:
    __aicore__ inline void Init(GM_ADDR sparseBlockIdx, GM_ADDR sparseBlockCount, GM_ADDR cuQ, GM_ADDR cuKv,
                                GM_ADDR usedQ, GM_ADDR usedKv, GM_ADDR unionIdx, GM_ADDR unionCount, GM_ADDR exactMask,
                                GM_ADDR workspace, const UnionSparseGenTilingData& t)
    {
        BindGlobalBuffers(sparseBlockIdx, sparseBlockCount, cuQ, cuKv, usedQ, usedKv, unionIdx, unionCount, exactMask,
                          workspace);
        LoadPlan(t, cuQ);
        InitBuffers();
        InitViewsAndState();
    }

    __aicore__ inline void Process() { ProcessGroups<Mode != Execution::Ordered>(); }

private:
    struct StreamWriter {
        int32_t id;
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
        if (balanced_) {
            ProcessBalancedChunks<Extended>(block);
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
                if (isSorted_ && Width() == kMinGroupWidth) {
                    if (PreferDenseSortedTable()) {
                        DenseSortedTable();
                    } else {
                        SortedMerge();
                    }
                } else if constexpr (Extended) {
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
        WaitAllWriterBuffers();
        SetMaskNorm();
        ResetMask();
    }

    template <bool Extended>
    __aicore__ __attribute__((noinline)) void ProcessBalancedChunks(int64_t block)
    {
        ZeroSyncWorkspace();
        const int64_t baseSize = totalWork_ / usedCore_;
        const int64_t rem = totalWork_ % usedCore_;
        const int64_t chunkSize = baseSize + (block < rem ? 1 : 0);
        const int64_t chunkStart = block * baseSize + (block < rem ? block : rem);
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
            if (isSorted_ && Width() == kMinGroupWidth) {
                if (PreferDenseSortedTable()) {
                    DenseSortedTable();
                } else {
                    SortedMerge();
                }
            } else if constexpr (Extended) {
                MergeMembership();
            } else {
                Merge();
            }
        }
        WaitSlot(0);
        WaitSlot(1);
        FinalizeChunk();
        WaitAllWriterBuffers();
        SyncAll<true>(workspace_, writeBuf_.Get<int32_t>(), usedCore_);
        AssembleCounts(block);
        WaitSlot(0);
        WaitSlot(1);
        SetMaskNorm();
        ResetMask();
    }

    __aicore__ inline void ZeroSyncWorkspace()
    {
        const int32_t words = int32_t(usedCore_) * kCountSlotWords;
        auto ub = writeBuf_.Get<int32_t>();
        Duplicate(ub, int32_t(0), uint32_t(words));
        VToMte3();
        DataCopy(workspace_, ub, uint32_t(words));
        SetFlag<HardEvent::MTE3_S>(kBalancedStageEvent);
        WaitFlag<HardEvent::MTE3_S>(kBalancedStageEvent);
    }

    __aicore__ inline void AssembleCounts(int64_t block)
    {
        const int64_t countBlocks = (totalWork_ + kCountBlockGroups - 1) / kCountBlockGroups;
        const int64_t syncWords = usedCore_ * kCountSlotWords;
        auto ubIn = rowData_;
        auto stage = writeBuf_.Get<int32_t>()[2 * kStreamWriterWords];
        for (int64_t b = block; b < countBlocks; b += usedCore_) {
            const int64_t first = b * kCountBlockGroups;
            const int64_t remain = totalWork_ - first;
            const int32_t n = int32_t(remain < kCountBlockGroups ? remain : kCountBlockGroups);
            const int64_t srcWord = syncWords + first * kCountSlotWords;
            CopyInput(ubIn, workspace_[srcWord], uint32_t(n * kCountSlotWords));
            for (int32_t j = 0; j < kCountBlockGroups; ++j) {
                stage.SetValue(j, int32_t(0));
            }
            for (int32_t i = 0; i < n; ++i) {
                stage.SetValue(i, ubIn.GetValue(uint32_t(i * kCountSlotWords)));
            }
            SToV();
            Adds(stage, stage, int32_t(0), kCountBlockGroups);
            VToMte3();
            DataCopy(outCounts_[first], stage, uint32_t(kCountBlockGroups));
            SetFlag<HardEvent::MTE3_S>(kBalancedStageEvent);
            WaitFlag<HardEvent::MTE3_S>(kBalancedStageEvent);
        }
    }

    __aicore__ inline void InitChunk(int64_t chunkStart, int64_t chunkSize)
    {
        const int64_t indexBase = chunkStart * capacity_;
        const int64_t indexLength = chunkSize * capacity_;
        InitWriter(writerIdx_, 0, 0, indexBase, indexLength);
        InitWriter(writerMask_, 1, kStreamWriterWords, indexBase * by_, indexLength * by_);
        if (!balanced_) {
            InitWriter(writerCount_, 2, 2 * kStreamWriterWords, chunkStart, chunkSize);
        } else {
            InitWriter(writerCount_, 2, 2 * kStreamWriterWords, chunkStart, 0);
        }
    }

    __aicore__ inline void FinalizeChunk()
    {
        FinalizeWriter(writerIdx_, indices_);
        FinalizeWriter(writerMask_, mask_);
        if (!balanced_) {
            FinalizeWriter(writerCount_, outCounts_);
        }
    }

    __aicore__ inline void InitWriter(StreamWriter& w, int32_t id, int32_t offset, int64_t base, int64_t total)
    {
        w.id = id;
        w.offset = offset;
        w.base = base;
        w.total = total;
        w.pos = 0;
        w.pend = 0;
        w.directEnd = total <= 2 * kStreamWords ?
                          0 :
                          (total - 2 * kStreamWords + kStreamWords - 1) / kStreamWords * kStreamWords;
    }

    __aicore__ inline event_t WriterEvent(int32_t id)
    {
        if (id == 0) {
            return EVENT_ID3;
        }
        if (id == 1) {
            return EVENT_ID4;
        }
        return EVENT_ID5;
    }

    __aicore__ inline void WaitWriterBuffer(const StreamWriter& w)
    {
        if (writerDirty_[w.id]) {
            WaitFlag<HardEvent::MTE3_S>(WriterEvent(w.id));
            writerDirty_[w.id] = false;
        }
    }

    __aicore__ inline void MarkWriterBuffer(StreamWriter& w)
    {
        SetFlag<HardEvent::MTE3_S>(WriterEvent(w.id));
        writerDirty_[w.id] = true;
    }

    __aicore__ inline void FeedDirect(StreamWriter& w, GlobalTensor<int32_t>& gm,
                                      LocalTensor<int32_t>& src, int32_t d)
    {
        if (d <= 0) {
            return;
        }
        const int64_t p = w.pos;
        auto stage = writeBuf_.Get<int32_t>()[w.offset + kStreamStageOffset];
        if (w.pend > 0) {
            const int32_t oldPend = w.pend;
            const int32_t need = kStreamWords - oldPend;
            if (d < need) {
                WaitWriterBuffer(w);
                for (int32_t j = 0; j < d; ++j) {
                    stage.SetValue(uint32_t(oldPend + j), src.GetValue(uint32_t(j)));
                }
                w.pend = oldPend + d;
                w.pos += d;
                return;
            }
            WaitWriterBuffer(w);
            for (int32_t j = 0; j < need; ++j) {
                stage.SetValue(uint32_t(oldPend + j), src.GetValue(uint32_t(j)));
            }
            SToV();
            Adds(stage, stage, int32_t(0), kStreamWords);
            VToMte3();
            DataCopy(gm[w.base + p - oldPend], stage, uint32_t(kStreamWords));
            MarkWriterBuffer(w);
            w.pend = 0;
            if (d >= kStreamWords) {
                const int32_t bulk = (d / kStreamWords) * kStreamWords;
                DataCopy(gm[w.base + p], src, uint32_t(bulk));
                const int32_t r = d - bulk;
                if (r > 0) {
                    WaitWriterBuffer(w);
                    for (int32_t j = 0; j < r; ++j) {
                        stage.SetValue(uint32_t(j), src.GetValue(uint32_t(bulk + j)));
                    }
                    w.pend = r;
                }
                w.pos += d;
            } else {
                const int32_t rem = d - need;
                if (rem > 0) {
                    WaitWriterBuffer(w);
                    for (int32_t j = 0; j < rem; ++j) {
                        stage.SetValue(uint32_t(j), src.GetValue(uint32_t(need + j)));
                    }
                    w.pend = rem;
                }
                w.pos += d;
            }
            return;
        }
        const int32_t bulk = (d / kStreamWords) * kStreamWords;
        if (bulk > 0) {
            DataCopy(gm[w.base + p], src, uint32_t(bulk));
        }
        const int32_t r = d - bulk;
        if (r > 0) {
            WaitWriterBuffer(w);
            for (int32_t j = 0; j < r; ++j) {
                stage.SetValue(uint32_t(j), src.GetValue(uint32_t(bulk + j)));
            }
            w.pend = r;
        }
        w.pos += d;
    }

    __aicore__ inline void FeedWriter(StreamWriter& w, GlobalTensor<int32_t>& gm, int64_t absoluteStartWord,
                                      LocalTensor<int32_t> src, int32_t n)
    {
        (void)absoluteStartWord;
        if (n <= 0) {
            return;
        }
        int32_t consumed = 0;
        if (w.pos < w.directEnd) {
            const int64_t directAvailable = w.directEnd - w.pos;
            const int32_t d = directAvailable < n ? int32_t(directAvailable) : n;
            FeedDirect(w, gm, src, d);
            consumed = d;
        }
        if (consumed < n) {
            const int32_t rem = n - consumed;
            const int64_t tailPos = w.pos - w.directEnd;
            WaitWriterBuffer(w);
            auto tail = writeBuf_.Get<int32_t>()[w.offset + kStreamTailOffset];
            for (int32_t j = 0; j < rem; ++j) {
                tail.SetValue(int32_t(tailPos + j), src.GetValue(uint32_t(consumed + j)));
            }
            w.pos += rem;
        }
    }

    __aicore__ inline void FeedWriterWord(StreamWriter& w, int64_t absoluteWord, int32_t value)
    {
        // Count streams cover at most kStreamChunkGroups + 7 groups, so they
        // always fit in the 16-word tail buffer.
        const int64_t tailOffset = absoluteWord - w.base - w.directEnd;
        WaitWriterBuffer(w);
        auto tail = writeBuf_.Get<int32_t>()[w.offset + kStreamTailOffset];
        tail.SetValue(int32_t(tailOffset), value);
        w.pos = absoluteWord - w.base + 1;
    }

    __aicore__ inline void FinalizeWriter(StreamWriter& w, GlobalTensor<int32_t>& gm)
    {
        if (w.total == 0) {
            return;
        }
        auto stage = writeBuf_.Get<int32_t>()[w.offset + kStreamStageOffset];
        auto tail = writeBuf_.Get<int32_t>()[w.offset + kStreamTailOffset];
        auto finalStage = writeBuf_.Get<int32_t>()[w.offset + kStreamFinalOffset];
        if (w.pend > 0) {
            WaitWriterBuffer(w);
            SToV();
            Adds(stage, stage, int32_t(0), kStreamWords);
            VToMte3();
            DataCopy(gm[w.base + w.directEnd - w.pend], stage, uint32_t(kStreamWords));
            MarkWriterBuffer(w);
            w.pend = 0;
        }
        WaitWriterBuffer(w);
        if (w.total < kStreamWords) {
            // Only the global tail of an output tensor can be shorter than one
            // 32-byte block. Its allocation is a dedicated 32-byte-aligned block,
            // so the padded block stays inside this tensor's own storage.
            for (int32_t j = int32_t(w.total); j < kStreamWords; ++j) {
                tail.SetValue(j, int32_t(0));
            }
            SToV();
            Adds(tail, tail, int32_t(0), kStreamWords);
            VToMte3();
            DataCopy(gm[w.base], tail, uint32_t(kStreamWords));
            MarkWriterBuffer(w);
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
        VToMte3();
        for (int64_t q = w.directEnd; q + kStreamWords <= fullEnd; q += kStreamWords) {
            DataCopy(gm[w.base + q], tail[int32_t(q - w.directEnd)], uint32_t(kStreamWords));
        }
        if (remainder != 0) {
            DataCopy(gm[w.base + w.total - kStreamWords], finalStage, uint32_t(kStreamWords));
        }
        MarkWriterBuffer(w);
    }

    __aicore__ inline void BindGlobalBuffers(GM_ADDR sparseBlockIdx, GM_ADDR sparseBlockCount, GM_ADDR cuQ,
                                             GM_ADDR cuKv, GM_ADDR usedQ, GM_ADDR usedKv, GM_ADDR unionIdx,
                                             GM_ADDR unionCount, GM_ADDR exactMask, GM_ADDR workspace)
    {
        hasWorkspace_ = workspace != nullptr;
        if (hasWorkspace_) {
            workspace_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace));
        }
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
        isSorted_ = t.isInputIdxSorted != 0;
        window_ = t.simdInputWindow;
        tile_ = t.simdTileBlocks;
        algorithmBytes_ = t.simdAlgorithmBytes;
        maxLogicalBlocks_ = t.maxLogicalBlocks;
        totalWork_ = usedCore_ * workPerCore_ + workTail_;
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
        rowDataPtr_ = reinterpret_cast<__ubuf__ int32_t*>(rowData_.GetPhyAddr());
        metaStart_ = -1;
        request_ = 0;
        requestGroup_ = 0;
        pending_[0] = false;
        pending_[1] = false;
        paddingReady_[0] = false;
        paddingReady_[1] = false;
        scalarOutDirty_ = false;
        offsetsCached_ = false;
        writerDirty_[0] = false;
        writerDirty_[1] = false;
        writerDirty_[2] = false;
        balanced_ = false;
        if (hasWorkspace_ && usedCore_ > 1 && totalWork_ > 0 && capacity_ > 0 &&
            (capacity_ % kCountBlockGroups) == 0 && groups_ > 0) {
            const int64_t fullWindows = totalWork_ / kStreamChunkGroups;
            const int64_t tailGroups = totalWork_ % kStreamChunkGroups;
            int64_t chunkCount = 1;
            int64_t lastChunkSize = tailGroups;
            if (fullWindows != 0) {
                chunkCount = fullWindows;
                lastChunkSize = kStreamChunkGroups + tailGroups;
            }
            int64_t oldMaxGroupsPerCore = 0;
            for (int64_t b = 0; b < usedCore_ && b < chunkCount; ++b) {
                int64_t groups = 0;
                for (int64_t c = b; c < chunkCount; c += usedCore_) {
                    groups += (c == chunkCount - 1) ? lastChunkSize : kStreamChunkGroups;
                }
                oldMaxGroupsPerCore = groups > oldMaxGroupsPerCore ? groups : oldMaxGroupsPerCore;
            }
            const int64_t balancedMaxGroupsPerCore = (totalWork_ + usedCore_ - 1) / usedCore_;
            balanced_ = balancedMaxGroupsPerCore < oldMaxGroupsPerCore;
        }
        denseTableReserveBytes_ = kDenseTableReserveBytes;
        if (isSorted_ && Width() == kMinGroupWidth && maxLogicalBlocks_ > kDenseTableMaxBlocks &&
            maxLogicalBlocks_ <= kDenseTableWideMaxBlocks) {
            const int64_t alignedTable = AlignedCount(maxLogicalBlocks_, kCompareLanes) + kCompareLanes;
            const int64_t needReserve = AlignedCount(
                alignedTable * int64_t(sizeof(uint32_t)) + kTableGuardBytes, kDmaBlockBytes);
            const int64_t entries = AlignedCount(tile_, kStreamWords) * by_;
            const int64_t offsetBytes = entries * int64_t(sizeof(uint32_t));
            const int64_t readWindow = int64_t(InputRows()) * window_;
            const int64_t countCap = AlignedCount(readWindow, kDmaWords);
            if (entries > 0 && needReserve + offsetBytes <= algorithmBytes_ &&
                (needReserve + offsetBytes) / kWordBytes + 2 * countCap <= algorithmBytes_ / kWordBytes) {
                denseTableReserveBytes_ = needReserve;
            }
        }
        if (isSorted_ && Width() == kMinGroupWidth) {
            const int64_t entries = AlignedCount(tile_, kStreamWords) * by_;
            const int64_t offsetBytes = entries * int64_t(sizeof(uint32_t));
            const int64_t offsetWords = denseTableReserveBytes_ / int64_t(sizeof(uint32_t));
            // The first denseTableReserveBytes_ of algorithmBuf_ are reserved for
            // the dense sorted membership table. If the cached offset table does not
            // fit after that reserve, keep offsetsCached_ false so Flush() uses the
            // exact scalar-offset expansion path without overlapping the table.
            const bool offsetFits =
                entries > 0 && offsetBytes + denseTableReserveBytes_ <= algorithmBytes_;
            if (offsetFits && entries <= int64_t(tile_) * by_) {
                offsetTable_ = algorithmBuf_.Get<uint32_t>()[int32_t(offsetWords)];
                auto tmpInt = outputBuf_.Get<int32_t>();
                auto tmpFloat = outputBuf_.Get<float>()[int32_t(entries)];
                auto offInt = offsetTable_.ReinterpretCast<int32_t>();
                CreateVecIndex(tmpInt, int32_t(0), uint32_t(entries));
                PipeBarrier<PIPE_V>();
                Cast(tmpFloat, tmpInt, RoundMode::CAST_NONE, int32_t(entries));
                PipeBarrier<PIPE_V>();
                Muls(tmpFloat, tmpFloat, float(1.0f) / float(by_), int32_t(entries));
                PipeBarrier<PIPE_V>();
                Cast(offInt, tmpFloat, RoundMode::CAST_TRUNC, int32_t(entries));
                PipeBarrier<PIPE_V>();
                Muls(offInt, offInt, int32_t(kWordBytes), int32_t(entries));
                PipeBarrier<PIPE_V>();
                offsetsCached_ = true;
            } else if (offsetFits) {
                offsetTable_ = algorithmBuf_.Get<uint32_t>()[int32_t(offsetWords)];
                auto* offPtr = reinterpret_cast<__ubuf__ uint32_t*>(offsetTable_.GetPhyAddr());
                for (int64_t i = 0; i < entries; ++i) {
                    offPtr[i] = uint32_t(i / by_) * uint32_t(kWordBytes);
                }
                SToV();
                offsetsCached_ = true;
            }
        }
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
        pairIdxPtr_ = reinterpret_cast<__ubuf__ int32_t*>(pairIdx_.GetPhyAddr());
        pairMaskPtr_ = reinterpret_cast<__ubuf__ uint32_t*>(pairMask_.GetPhyAddr());
        outPtr_ = reinterpret_cast<__ubuf__ uint32_t*>(out_.GetPhyAddr());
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

    __aicore__ inline bool PreferDenseSortedTable() const
    {
        // Keep the round2/round3 narrow dense geometry unchanged. Extend the
        // dense vector route only to geometries whose logical domain is at least
        // one compare vector and at least topK (avoids duplicate-padded small
        // domains), and whose dense table + offset table + scratch fit UB:
        // single-row groups, wide domains (e.g. Lmax=16384) and Y128 groups.
        if (!isSorted_ || Width() != kMinGroupWidth || rows_ < 1 || logicalBlocks_ <= 0 ||
            logicalBlocks_ > kDenseTableWideMaxBlocks) {
            return false;
        }
        const bool legacy = rows_ >= 2 && tile_ >= kCompareLanes && logicalBlocks_ <= kDenseTableMaxBlocks &&
                            logicalBlocks_ <= tile_ &&
                            algorithmBytes_ >= kDenseTableReserveBytes + kTableScratchBytes;
        if (legacy) {
            return true;
        }
        return logicalBlocks_ >= kCompareLanes && logicalBlocks_ >= topK_ &&
               DenseVectorAccumulationFits<uint32_t>(0, int32_t(logicalBlocks_));
    }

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
        if (balanced_) {
            const int64_t flat = outputBase_ / capacity_;
            const int64_t slotWord = usedCore_ * kCountSlotWords + flat * kCountSlotWords;
            auto stage = writeBuf_.Get<int32_t>()[2 * kStreamWriterWords];
            for (int32_t j = 0; j < kCountSlotWords; ++j) {
                stage.SetValue(j, int32_t(0));
            }
            stage.SetValue(0, int32_t(count));
            SToV();
            Adds(stage, stage, int32_t(0), kCountSlotWords);
            VToMte3();
            DataCopy(workspace_[slotWord], stage, uint32_t(kCountSlotWords));
            SetFlag<HardEvent::MTE3_S>(kBalancedStageEvent);
            WaitFlag<HardEvent::MTE3_S>(kBalancedStageEvent);
            return;
        }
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
            const int64_t p = int64_t(pairIdxPtr_[mid]) * by_;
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
            const int64_t p = int64_t(pairIdxPtr_[i]) * by_;
            if (p + by_ - 1 <= visibilityBase_ && p + by_ - 1 < kvLen_) {
                continue;
            }
            if (p >= visibilityBase_ + rows_ || p >= kvLen_) {
                continue;
            }
            const uint32_t membership = pairMaskPtr_[i];
            for (int32_t t = 0; t < by_; ++t) {
                const int64_t shift = p + t - visibilityBase_;
                const uint32_t value = p + t >= kvLen_ || shift >= rows_ ?
                                           0U :
                                           (shift <= 0 ? membership : membership & (kAllQueryBits << uint32_t(shift)));
                outPtr_[i * by_ + t] = value;
            }
        }
    }

    __aicore__ inline void PreparePaddingTile(int32_t n)
    {
        if (!paddingReady_[slot_]) {
            const int32_t aligned = AlignedCount(n, kDmaWords);
            Duplicate(pairIdx_, int32_t(-1), aligned);
            Duplicate(out_, uint32_t(0), aligned * by_);
            paddingReady_[slot_] = n == tile_;
        }
    }

    __aicore__ inline void ExpandOutputMaskCached(int32_t n)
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
        Gather(out_, pairMask_, offsetTable_, 0, uint32_t(aligned * by_));
        if (boundary) {
            VToS();
            ApplyBoundaryMask(boundaryFirst, boundaryEnd);
            scalarOutDirty_ = true;
        } else {
            scalarOutDirty_ = false;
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
            VToS();
            ApplyBoundaryMask(boundaryFirst, boundaryEnd);
            scalarOutDirty_ = true;
        } else {
            scalarOutDirty_ = false;
        }
    }

    __aicore__ __attribute__((noinline)) void Flush(int32_t n, bool padding = false)
    {
        if (n > capacity_ - rank_) {
            Trap();
            return;
        }
        if (padding) {
            PreparePaddingTile(n);
            scalarOutDirty_ = false;
        } else if (offsetsCached_) {
            ExpandOutputMaskCached(n);
        } else {
            ExpandOutputMask(n);
        }
        const int32_t aligned = AlignedCount(n, kDmaWords);
        // Scalar-written UB must pass through a vector operation before MTE3.
        SToV();
        Adds(pairIdx_, pairIdx_, int32_t(0), aligned);
        if (scalarOutDirty_) {
            Adds(out_.ReinterpretCast<int32_t>(), out_.ReinterpretCast<int32_t>(), int32_t(0), aligned * by_);
        }
        VToS();
        VToMte3();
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
        pairIdxPtr_[buffered_] = id;
        pairMaskPtr_[buffered_] = membership;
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

    __aicore__ __attribute__((noinline)) bool SortedRowNext(int32_t r, int32_t stride,
        int32_t& p, int32_t& e, int32_t& outVal)
    {
        __ubuf__ int32_t* base = rowDataPtr_ + r * stride;
        while (true) {
            if (p < e) {
                outVal = base[p];
                ++p;
                return true;
            }
            const int32_t limit = sortedLim_[r];
            if (sortedLoaded_[r] < limit) {
                const int32_t remain = limit - sortedLoaded_[r];
                const int32_t n = remain < stride ? remain : stride;
                CopyInput(rowData_[r * stride], input_[sortedInputBase_[r] + sortedLoaded_[r]], n);
                sortedLoaded_[r] += n;
                int32_t lo = 0, hi = n;
                while (lo < hi) {
                    const int32_t mid = (lo + hi) >> 1;
                    if (base[mid] < 0) {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                if (lo >= n) {
                    continue;
                }
                const int32_t bound = sortedBound_[r];
                if (base[lo] >= bound) {
                    sortedLoaded_[r] = limit;
                    continue;
                }
                int32_t l2 = lo, h2 = n;
                while (l2 < h2) {
                    const int32_t mid = (l2 + h2) >> 1;
                    if (base[mid] < bound) {
                        l2 = mid + 1;
                    } else {
                        h2 = mid;
                    }
                }
                p = lo;
                e = l2;
                continue;
            }
            if (sortedTailPend_[r]) {
                sortedTailPend_[r] = false;
                outVal = sortedTailId_[r];
                p = 0;
                e = 0;
                return true;
            }
            return false;
        }
    }

    __aicore__ inline void DenseSortedTable()
    {
        // Exact uint32 membership table at algorithmBuf_ offset 0: accumulate
        // per-row membership bits with legacy clamp/visibility semantics, then
        // compact the single logicalBlocks_<=min(tile_,kDenseTableMaxBlocks)
        // chunk with CompareScalar/CreateVecIndex + Gather. Membership values
        // stay exact uint32/int32 (no uint8->half->float Cast).
        MergeMembershipTyped<uint32_t>();
    }

    __aicore__ inline void SortedMerge()
    {
        BeginGroupMerge();
        constexpr int32_t kW = kMinGroupWidth;
        const int32_t stride = int32_t(InputRows()) * window_ / kW;
        const int32_t kInf = 0x7FFFFFFF;
        for (int32_t r = 0; r < kW; ++r) {
            int32_t limit = (r < rows_) ? cnt_.GetValue(r) : 0;
            if (limit < 0) {
                limit = 0;
            }
            if (int64_t(limit) > topK_) {
                limit = int32_t(topK_);
            }
            sortedLim_[r] = limit;
            bool tail = false;
            int64_t bound = logicalBlocks_;
            int64_t tid = 0;
            if (r < rows_ && residual_) {
                const int64_t visible = nonCausal_ ? kvLen_ : kvLen_ - qLen_ + q0_ + r + 1;
                bound = visible > 0 ? visible / by_ : 0;
                if (visible > 0 && (visible % by_) != 0) {
                    tail = true;
                    tid = visible / by_;
                }
            }
            sortedBound_[r] = int32_t(bound);
            sortedTailId_[r] = tail ? int32_t(tid) : 0;
            sortedTailPend_[r] = tail;
            sortedLoaded_[r] = 0;
            sortedInputBase_[r] = (head_ * totalQ_ + qStart_ + r) * topK_;
        }
        int32_t c0 = kInf, c1 = kInf, c2 = kInf, c3 = kInf;
        int32_t c4 = kInf, c5 = kInf, c6 = kInf, c7 = kInf;
        int32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0, p4 = 0, p5 = 0, p6 = 0, p7 = 0;
        int32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0, e4 = 0, e5 = 0, e6 = 0, e7 = 0;
        __ubuf__ int32_t* data = rowDataPtr_;
#define SORTED_INIT_ROW(N) \
        do { \
            int32_t v = 0; \
            if (SortedRowNext(N, stride, p##N, e##N, v)) { \
                c##N = v; \
            } \
        } while (0)
        SORTED_INIT_ROW(0);
        SORTED_INIT_ROW(1);
        SORTED_INIT_ROW(2);
        SORTED_INIT_ROW(3);
        SORTED_INIT_ROW(4);
        SORTED_INIT_ROW(5);
        SORTED_INIT_ROW(6);
        SORTED_INIT_ROW(7);
#undef SORTED_INIT_ROW
        while (true) {
            const int32_t m01 = c0 < c1 ? c0 : c1;
            const int32_t m23 = c2 < c3 ? c2 : c3;
            const int32_t m45 = c4 < c5 ? c4 : c5;
            const int32_t m67 = c6 < c7 ? c6 : c7;
            const int32_t m03 = m01 < m23 ? m01 : m23;
            const int32_t m47 = m45 < m67 ? m45 : m67;
            const int32_t minVal = m03 < m47 ? m03 : m47;
            if (minVal == kInf) {
                break;
            }
            uint32_t bits = 0;
#define SORTED_ADVANCE_ROW(N) \
            if (c##N == minVal) { \
                bits |= (1U << N); \
                int32_t v = c##N; \
                int32_t pp = p##N; \
                int32_t ee = e##N; \
                while (true) { \
                    if (pp < ee) { \
                        v = data[(N) * stride + pp]; \
                        ++pp; \
                        if (v == minVal) { \
                            int32_t lo = pp; \
                            int32_t hi = ee; \
                            while (lo < hi) { \
                                const int32_t mid = (lo + hi) >> 1; \
                                if (data[(N) * stride + mid] == minVal) { \
                                    lo = mid + 1; \
                                } else { \
                                    hi = mid; \
                                } \
                            } \
                            if (lo < ee) { \
                                v = data[(N) * stride + lo]; \
                                pp = lo + 1; \
                            } else { \
                                pp = ee; \
                                v = minVal; \
                                continue; \
                            } \
                        } \
                    } else { \
                        int32_t nv = 0; \
                        if (SortedRowNext(N, stride, pp, ee, nv)) { \
                            v = nv; \
                            if (v == minVal) { \
                                continue; \
                            } \
                        } else { \
                            v = kInf; \
                        } \
                    } \
                    break; \
                } \
                p##N = pp; \
                e##N = ee; \
                c##N = v; \
            }
            SORTED_ADVANCE_ROW(0);
            SORTED_ADVANCE_ROW(1);
            SORTED_ADVANCE_ROW(2);
            SORTED_ADVANCE_ROW(3);
            SORTED_ADVANCE_ROW(4);
            SORTED_ADVANCE_ROW(5);
            SORTED_ADVANCE_ROW(6);
            SORTED_ADVANCE_ROW(7);
#undef SORTED_ADVANCE_ROW
            Emit(minVal, bits);
        }
        if (buffered_) {
            Flush(buffered_);
        }
        FinishGroupCount();
    }

    __aicore__ inline void WaitAllWriterBuffers()
    {
        for (int32_t id = 0; id < kStreamWriterCount; ++id) {
            if (writerDirty_[id]) {
                WaitFlag<HardEvent::MTE3_S>(WriterEvent(id));
                writerDirty_[id] = false;
            }
        }
    }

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
            if constexpr (sizeof(TableT) == 1) {
                if (int64_t(2) * chunk + compared > int64_t(InputRows()) * window_) {
                    CompactTableScalar(table, start, n, base);
                    continue;
                }
                auto halves = rowData_.ReinterpretCast<half>();
                auto numeric = rowData_[chunk].ReinterpretCast<float>();
                auto values = rowData_[2 * chunk].ReinterpretCast<int32_t>();
                Cast(halves, table[start], RoundMode::CAST_NONE, compared);
                PipeBarrier<PIPE_V>();
                Cast(numeric, halves, RoundMode::CAST_NONE, compared);
                Cast(values, halves, RoundMode::CAST_RINT, compared);
                PipeBarrier<PIPE_V>();
                CompareScalar(selected, numeric, 0.0f, CMPMODE::NE, compared);
                PipeBarrier<PIPE_V>();
                CreateVecIndex(rowData_, int32_t(base + start), compared);
                VToS();
                auto flags = selected.ReinterpretCast<uint32_t>();
                auto* flagPtr = reinterpret_cast<__ubuf__ uint32_t*>(flags.GetPhyAddr());
                auto* outWrite = outPtr_;
                int32_t kept = 0;
                for (int32_t wordIdx = 0; wordIdx < n; wordIdx += kBitsPerWord) {
                    uint32_t word = flagPtr[wordIdx / kBitsPerWord];
                    const int32_t wordEnd = n - wordIdx < kBitsPerWord ? n - wordIdx : kBitsPerWord;
                    for (int32_t bitIdx = 0; bitIdx < wordEnd; ++bitIdx) {
                        if (word & 1U) {
                            outWrite[kept++] = uint32_t((wordIdx + bitIdx) * kWordBytes);
                        }
                        word >>= 1;
                    }
                }
                if (kept < kCompareLanes) {
                    CompactTableScalar(table, start, n, base);
                    continue;
                }
                SToV();
                auto memberships = rowData_[2 * chunk].ReinterpretCast<uint32_t>();
                Gather(pairIdx_.ReinterpretCast<uint32_t>(), rowData_.ReinterpretCast<uint32_t>(), out_, 0,
                       uint32_t(kept));
                Gather(pairMask_, memberships, out_, 0, uint32_t(kept));
                VToS();
                buffered_ = kept;
                Flush(buffered_);
            } else {
                CompareScalar(selected, table[start].template ReinterpretCast<float>(), 0.0f, CMPMODE::NE, compared);
                PipeBarrier<PIPE_V>();
                CreateVecIndex(rowData_, int32_t(base + start), compared);
                PipeBarrier<PIPE_V>();
                auto pattern = selected.ReinterpretCast<uint32_t>();
                uint64_t keptIdx = 0, keptMask = 0;
                GatherMask(pairIdx_, rowData_, pattern, true, uint32_t(n), GatherMaskParams{1, 1, 8, 8}, keptIdx);
                PipeBarrier<PIPE_V>();
                GatherMask(pairMask_, table[start].template ReinterpretCast<uint32_t>(), pattern, true, uint32_t(n),
                           GatherMaskParams{1, 1, 8, 8}, keptMask);
                VToS();
                if (keptIdx == 0 && keptMask == 0) {
                    continue;
                }
                if (keptIdx == 0 || keptIdx != keptMask) {
                    CompactTableScalar(table, start, n, base);
                    continue;
                }
                buffered_ = int32_t(keptIdx);
                Flush(buffered_);
            }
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

    __aicore__ inline int64_t DenseVectorScratchWord() const
    {
        // offsetTable_ (when cached) starts at denseTableReserveBytes_ and uses
        // AlignedCount(tile_, kStreamWords)*by_ words. Place vector scratch after it.
        int64_t word = denseTableReserveBytes_ / kWordBytes;
        if (offsetsCached_) {
            word += AlignedCount(tile_, kStreamWords) * by_;
        }
        return AlignedCount(word, kDmaWords);
    }

    template <typename TableT>
    __aicore__ inline bool DenseVectorAccumulationFits(int64_t base, int32_t length) const
    {
        if constexpr (sizeof(TableT) != sizeof(uint32_t)) {
            return false;
        }
        if (!isSorted_ || Width() != kMinGroupWidth || rows_ < 1 || base != 0 || length != int32_t(logicalBlocks_) ||
            logicalBlocks_ <= 0 || logicalBlocks_ > kDenseTableWideMaxBlocks) {
            return false;
        }
        const int64_t alignedTable = AlignedCount(length, kCompareLanes) + kCompareLanes;
        const int64_t tableBytes =
            AlignedCount(alignedTable * int64_t(sizeof(uint32_t)) + kTableGuardBytes, kDmaBlockBytes);
        if (tableBytes > denseTableReserveBytes_) {
            return false;
        }
        const int64_t chunkCapacity = ((algorithmBytes_ - kTableScratchBytes) / int64_t(sizeof(uint32_t)) /
                                       kTableAlignmentBlocks) * kTableAlignmentBlocks;
        if (chunkCapacity <= 0 || int64_t(length) > chunkCapacity) {
            return false;
        }
        const int64_t readWindow = int64_t(InputRows()) * window_;
        if (readWindow <= 0) {
            return false;
        }
        const int64_t countCap = AlignedCount(readWindow, kDmaWords);
        const int64_t scratchWord = DenseVectorScratchWord();
        if (scratchWord * kWordBytes < alignedTable * kWordBytes + kTableGuardBytes) {
            return false;
        }
        return scratchWord + 2 * countCap <= algorithmBytes_ / kWordBytes;
    }

    template <typename TableT>
    __aicore__ inline void AccumulateMembershipChunkVector(LocalTensor<TableT> table, int64_t base, int32_t length)
    {
        if constexpr (sizeof(TableT) == sizeof(uint32_t)) {
            auto tableU32 = table.template ReinterpretCast<uint32_t>();
            auto* tablePtr = reinterpret_cast<__ubuf__ uint32_t*>(tableU32.GetPhyAddr());
            auto* values = reinterpret_cast<__ubuf__ int32_t*>(rowData_.GetPhyAddr());
            const int64_t readWindow = int64_t(InputRows()) * window_;
            const int64_t countCap = AlignedCount(readWindow, kDmaWords);
            const int64_t scratchWord = DenseVectorScratchWord();
            auto scratch = algorithmBuf_.Get<uint32_t>();
            auto offInt = scratch[int32_t(scratchWord)].ReinterpretCast<int32_t>();
            auto offU32 = offInt.ReinterpretCast<uint32_t>();
            auto oldU32 = scratch[int32_t(scratchWord + countCap)];
            auto old16 = oldU32.ReinterpretCast<uint16_t>();
            auto bit16 = rowData_.ReinterpretCast<uint16_t>();
            const int64_t upperLimit = int64_t(base) + int64_t(length);
            for (int32_t row = 0; row < rows_; ++row) {
                const int64_t visible = nonCausal_ ? kvLen_ : kvLen_ - qLen_ + q0_ + row + 1;
                const int64_t boundRaw = residual_ ? (visible > 0 ? visible / by_ : 0) : logicalBlocks_;
                const int64_t bound = boundRaw < upperLimit ? boundRaw : upperLimit;
                const uint32_t bit = 1U << uint32_t(row);
                const int64_t count = cnt_.GetValue(row);
                const int32_t limit = int32_t(count < 0 ? 0 : (count > topK_ ? topK_ : count));
                const int64_t inputBase = (head_ * totalQ_ + qStart_ + row) * topK_;
                for (int64_t at = 0; at < limit; at += readWindow) {
                    const int32_t n = int32_t(limit - at < readWindow ? limit - at : readWindow);
                    CopyInput(rowData_, input_[inputBase + at], n);
                    int32_t lo = 0;
                    {
                        int32_t l = 0, h = n;
                        while (l < h) {
                            const int32_t mid = (l + h) >> 1;
                            if (values[mid] < 0) {
                                l = mid + 1;
                            } else {
                                h = mid;
                            }
                        }
                        lo = l;
                    }
                    int32_t hi = lo;
                    {
                        int32_t l = lo, h = n;
                        while (l < h) {
                            const int32_t mid = (l + h) >> 1;
                            if (int64_t(values[mid]) < bound) {
                                l = mid + 1;
                            } else {
                                h = mid;
                            }
                        }
                        hi = l;
                    }
                    if (hi <= lo) {
                        continue;
                    }
                    const int32_t vStart = int32_t(AlignedCount(lo, kDmaWords));
                    const int32_t vEnd = (hi / kDmaWords) * kDmaWords;
                    if (vStart < vEnd) {
                        if (vStart > lo || hi > vEnd) {
                            VToS();
                            for (int32_t i = lo; i < vStart; ++i) {
                                tablePtr[uint32_t(values[i])] |= bit;
                            }
                            for (int32_t i = vEnd; i < hi; ++i) {
                                tablePtr[uint32_t(values[i])] |= bit;
                            }
                        }
                        const int32_t vecCount = vEnd - vStart;
                        SToV();
                        Muls(offInt, rowData_[uint32_t(vStart)], int32_t(kWordBytes), int32_t(vecCount));
                        PipeBarrier<PIPE_V>();
                        Duplicate(rowData_.ReinterpretCast<uint32_t>(), bit, int32_t(vecCount));
                        PipeBarrier<PIPE_V>();
                        Gather(oldU32, tableU32, offU32, 0, uint32_t(vecCount));
                        PipeBarrier<PIPE_V>();
                        Or(old16, old16, bit16, int32_t(vecCount * 2));
                        PipeBarrier<PIPE_V>();
                        Scatter(tableU32, oldU32, offU32, 0, uint32_t(vecCount));
                        PipeBarrier<PIPE_V>();
                        VToS();
                    } else {
                        VToS();
                        for (int32_t i = lo; i < hi; ++i) {
                            tablePtr[uint32_t(values[i])] |= bit;
                        }
                    }
                }
                if (residual_ && visible > 0 && visible % by_ != 0) {
                    const int64_t tail = visible / by_;
                    if (tail >= base && tail < base + length) {
                        VToS();
                        tablePtr[tail - base] |= bit;
                    }
                }
            }
            SToV();
        }
    }

    template <typename TableT>
    __aicore__ inline void AccumulateMembershipChunk(LocalTensor<TableT> table, int64_t base, int32_t length)
    {
        if constexpr (sizeof(TableT) == sizeof(uint32_t)) {
            if (DenseVectorAccumulationFits<TableT>(base, length)) {
                AccumulateMembershipChunkVector(table, base, length);
                return;
            }
        }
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
    GlobalTensor<int32_t> input_, counts_, usedQ_, usedKv_, indices_, outCounts_, mask_, workspace_;
    StreamWriter writerIdx_, writerMask_, writerCount_;
    GlobalTensor<int64_t> cuQ_, cuKv_;
    LocalTensor<int64_t> prefix_;
    LocalTensor<int32_t> meta_, rowData_, cnt_, pairIdx_;
    LocalTensor<uint32_t> pairMask_, out_, offsetTable_;
    __ubuf__ int32_t* rowDataPtr_ = nullptr;
    __ubuf__ int32_t* pairIdxPtr_ = nullptr;
    __ubuf__ uint32_t* pairMaskPtr_ = nullptr;
    __ubuf__ uint32_t* outPtr_ = nullptr;
    int64_t batch_, totalQ_, topK_, groups_, capacity_, width_, by_, usedCore_, workPerCore_, workTail_;
    int64_t head_, qStart_, q0_, qLen_, kvLen_, logicalBlocks_, visibilityBase_, outputBase_, rank_;
    int64_t metaStart_, request_, requestGroup_, algorithmBytes_, fixedKv_, qSlot_;
    int64_t maxLogicalBlocks_ = 0, denseTableReserveBytes_ = kDenseTableReserveBytes;
    int64_t totalWork_ = 0;
    int32_t rows_, window_, tile_, buffered_, slot_;
    int32_t kvPrefixOffset_, usedMetaOffset_, usedKvOffset_;
    bool hasQ_, hasKv_, hasCuQ_, hasCuKv_, residual_, pending_[kOutputSlots], paddingReady_[kOutputSlots], nonCausal_;
    bool isSorted_, offsetsCached_, scalarOutDirty_, writerDirty_[kStreamWriterCount];
    bool balanced_ = false, hasWorkspace_ = false;
    int32_t sortedLim_[kMinGroupWidth], sortedBound_[kMinGroupWidth], sortedTailId_[kMinGroupWidth];
    int32_t sortedLoaded_[kMinGroupWidth];
    int64_t sortedInputBase_[kMinGroupWidth];
    bool sortedTailPend_[kMinGroupWidth];
    int64_t bound_[kMaxRows];
    int32_t tailId_[kMaxRows];
    bool tailPending_[kMaxRows];
    int32_t pos_[kMaxRows], limit_[kMaxRows], value_[kMaxRows], tree_[2 * kMaxRows];
    bool live_[kMaxRows];
};
} // namespace UnionSparseGenArch20
#endif
