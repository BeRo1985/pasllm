(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                        Version 2025-10-11-13-19-0000                       *
 ******************************************************************************
 *                                   License                                  *
 *============================================================================*
 *                                                                            *
 * It is dual-licensed under the terms of the AGPL 3.0 license and            *
 * a commercial license for proprietary use. See the license.txt file in the  *
 * project root for details.                                                  *
 *                                                                            *
 ******************************************************************************
 *                               AGPL 3.0 license                             *
 *============================================================================*
 *                                                                            *
 * PasLLM - A LLM interference engine                                         *
 * Copyright (C) 2025-2025, Benjamin Rosseaux (benjamin@rosseaux.com)         *
 *                                                                            *
 *  This program is free software: you can redistribute it and/or modify      *
 *  it under the terms of the GNU Affero General Public License as published  *
 *  by the Free Software Foundation, either version 3 of the License, or      *
 *  (at your option) any later version.                                       *
 *                                                                            *
 *  This program is distributed in the hope that it will be useful,           *
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of            *
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the             *
 *  GNU Affero General Public License for more details.                       *
 *                                                                            *
 *  You should have received a copy of the GNU Affero General Public License  *
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.    *
 *                                                                            *
 ******************************************************************************
 *                              Commercial license                            *
 *============================================================================*
 *                                                                            *
 * Contact the author (benjamin@rosseaux.com) for details, as it is custom    *
 * for every use case.                                                        *
 *                                                                            *
 ******************************************************************************
 *                  General guidelines for code contributors                  *
 *============================================================================*
 *                                                                            *
 * 1. Make sure you are legally allowed to make a contribution under the same *
 *    license(s).                                                             *
 * 2. The license headers goes at the top of each source file, with           *
 *    appropriate copyright notice.                                           *
 * 3. After a pull request, check the status of your pull request on          *
      http://github.com/BeRo1985/PasLLM                                       *
 * 4. Write code, which is compatible with Delphi >=11.2 and FreePascal       *
 *    >= 3.3.1                                                                *
 * 5. Don't use Delphi-only, FreePascal-only or Lazarus-only libraries/units, *
 *    but if needed, make it out-ifdef-able.                                  *
 * 6. No use of third-party libraries/units as possible, but if needed, make  *
 *    it out-ifdef-able.                                                      *
 * 7. Try to use const when possible.                                         *
 * 8. Make sure to comment out writeln, used while debugging.                 *
 * 9. Make sure the code compiles on 32-bit and 64-bit platforms (x86-32,     *
 *    x86-64, ARM, ARM64, etc.).                                              *
 * 10. Make sure the code runs on platforms with weak and strong memory       *
 *     models without any issues.                                             *
 *                                                                            *
 ******************************************************************************)
unit PasLLM.Vulkan.MemoryManager;
{$i PasLLM.inc}

// The device memory manager of the Vulkan compute backend. It is the allocator, not the backend: it
// hands out a piece of a memory object, and the framework binds its buffers to it.
//
// A driver gives out only so many memory objects (maxMemoryAllocationCount, 4096 on most devices), and
// each one costs a call into the kernel. So the manager asks for a few large chunks and cuts the pieces
// out of them itself. Large buffers, such as weight tensors of several gigabytes, get a memory object
// of their own instead (a dedicated allocation), where the driver asks for one or where the size makes
// it worthwhile.
//
// The classes keep the structure of PasVulkan's device memory manager, so that fixes can be carried
// over in both directions:
//
//   PasVulkan                                         PasLLM
//   EpvVulkanException                                EPasLLMVulkan
//   EpvVulkanResultException                          EPasLLMVulkanResult
//   EpvVulkanMemoryAllocationException                EPasLLMVulkanMemoryAllocation
//   TpvVulkanDeviceMemoryChunkBlockRedBlackTreeNode   TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode
//   TpvVulkanDeviceMemoryChunkBlockRedBlackTree       TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTree
//   TpvVulkanDeviceMemoryChunkBlock                   TPasLLMVulkanDeviceMemoryChunkBlock
//   TpvVulkanDeviceMemoryChunk                        TPasLLMVulkanDeviceMemoryChunk
//   TpvVulkanDeviceMemoryBlock                        TPasLLMVulkanDeviceMemoryBlock
//   TpvVulkanDeviceMemoryManager                      TPasLLMVulkanDeviceMemoryManager
//   VulkanErrorToString                               PasLLMVulkanResultToString
//   VulkanCheckResult                                 PasLLMVulkanCheckResult
//
// Left out, because compute has no use for them: images and everything about them, the
// defragmentation passes, the allocation group IDs, the device address of a chunk, the dumps and the
// lazily allocated memory.
//
// The unit speaks to the driver through the dispatch table and the handles it is given at creation,
// not through a device class, so that it does not depend on the framework.

interface

uses SysUtils,
     Classes,
     Math,
     PasMP,
     Vulkan,
     PasLLM.Types;

const // The chunk sizes and the thresholds of the manager
      PasLLMVulkanDeviceMemoryHeapAlignChunkSize=TVkDeviceSize(1) shl 5;   // 32 bytes
      PasLLMVulkanDeviceMemoryMinimumChunkSize=TVkDeviceSize(1) shl 24;    // 16 MB
      PasLLMVulkanDeviceMemorySmallMaximumHeapSize=TVkDeviceSize(1) shl 30;// 1024 MB
      PasLLMVulkanDeviceMemoryDefaultSmallHeapChunkSize=TVkDeviceSize(1) shl 25; // 32 MB
      PasLLMVulkanDeviceMemoryDefaultLargeHeapChunkSize=TVkDeviceSize(1) shl 28; // 256 MB
      PasLLMVulkanDeviceMemoryMinimumPreferredDedicatedAllocationSize=TVkDeviceSize(1) shl 20; // 1 MB

      PasLLMVulkanDeviceMemoryHostVisibleCoherentFlags=
       TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) or
       TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);

      PasLLMVulkanDeviceMemoryDeviceLocalHostVisibleCoherentFlags=
       TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) or
       TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) or
       TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);

type EPasLLMVulkan=class(Exception);

     { EPasLLMVulkanResult }

     // A Vulkan call which did not succeed; the message carries the name of the result code
     EPasLLMVulkanResult=class(EPasLLMVulkan)
      private
       fResultCode:TVkResult;
      public
       constructor Create(const aResultCode:TVkResult;const aWhere:string=''); reintroduce;
       destructor Destroy; override;
       property ResultCode:TVkResult read fResultCode;
     end;

     EPasLLMVulkanMemoryAllocation=class(EPasLLMVulkan);

     // What lies in a piece of a chunk. A piece of unknown kind may not share a page of
     // bufferImageGranularity with a used neighbour, which is what these are for
     TPasLLMVulkanDeviceMemoryAllocationType=
      (
       Free,
       Unknown,
       Buffer
      );

     TPasLLMVulkanDeviceMemoryChunkFlag=
      (
       PersistentMapped,
       PersistentMappedIfPossibe,
       OwnSingleMemoryChunk,
       DedicatedAllocation
      );

     TPasLLMVulkanDeviceMemoryChunkFlags=set of TPasLLMVulkanDeviceMemoryChunkFlag;

     TPasLLMVulkanDeviceMemoryBlockFlag=
      (
       PersistentMapped,
       PersistentMappedIfPossibe,
       OwnSingleMemoryChunk,
       PreferDedicatedAllocation,
       DedicatedAllocation
      );

     TPasLLMVulkanDeviceMemoryBlockFlags=set of TPasLLMVulkanDeviceMemoryBlockFlag;

     TPasLLMVulkanDeviceMemoryChunk=class;

     TPasLLMVulkanDeviceMemoryChunkBlock=class;

     TPasLLMVulkanDeviceMemoryBlock=class;

     TPasLLMVulkanDeviceMemoryManager=class;

     // Links a chunk block into an ordered index.
     { TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode }

     TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode=class
      private
       fKey:TVkDeviceSize;
       fValue:TPasLLMVulkanDeviceMemoryChunkBlock;
       fLeft:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
       fRight:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
       fParent:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
       fColor:boolean;
      public
       constructor Create(const aKey:TPasLLMUInt64=0;
                          const aValue:TPasLLMVulkanDeviceMemoryChunkBlock=nil;
                          const aLeft:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode=nil;
                          const aRight:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode=nil;
                          const aParent:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode=nil;
                          const aColor:boolean=false); reintroduce;
       destructor Destroy; override;
       procedure Clear;
       function Minimum:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
       function Maximum:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
       function Predecessor:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
       function Successor:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
       property Key:TVkDeviceSize read fKey write fKey;
       property Value:TPasLLMVulkanDeviceMemoryChunkBlock read fValue write fValue;
       property Left:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode read fLeft write fLeft;
       property Right:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode read fRight write fRight;
       property Parent:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode read fParent write fParent;
       property Color:boolean read fColor write fColor;
     end;

     // Indexes suballocation blocks for lookup and coalescing.
     { TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTree }

     TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTree=class
      private
       fRoot:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
      protected
       procedure RotateLeft(x:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode);
       procedure RotateRight(x:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode);
      public
       constructor Create; reintroduce;
       destructor Destroy; override;
       procedure Clear;
       function Find(const aKey:TVkDeviceSize):TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
       function Insert(const aKey:TVkDeviceSize;
                       const aValue:TPasLLMVulkanDeviceMemoryChunkBlock):TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
       procedure Remove(const aNode:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode);
       procedure Delete(const aKey:TVkDeviceSize);
       function LeftMost:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
       function RightMost:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
       property Root:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode read fRoot;
     end;

     // An aligned subrange within a device memory chunk.
     { TPasLLMVulkanDeviceMemoryChunkBlock }

     TPasLLMVulkanDeviceMemoryChunkBlock=class
      private
       fMemoryChunk:TPasLLMVulkanDeviceMemoryChunk;
       fOffset:TVkDeviceSize;
       fSize:TVkDeviceSize;
       fAlignment:TVkDeviceSize;
       fAllocationType:TPasLLMVulkanDeviceMemoryAllocationType;
       fOffsetRedBlackTreeNode:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
       fSizeRedBlackTreeNode:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
       fMemoryBlock:TPasLLMVulkanDeviceMemoryBlock;
      public
       constructor Create(const aMemoryChunk:TPasLLMVulkanDeviceMemoryChunk;
                          const aOffset:TVkDeviceSize;
                          const aSize:TVkDeviceSize;
                          const aAlignment:TVkDeviceSize;
                          const aAllocationType:TPasLLMVulkanDeviceMemoryAllocationType;
                          const aMemoryBlock:TPasLLMVulkanDeviceMemoryBlock=nil); reintroduce;
       destructor Destroy; override;
       procedure Update(const aOffset:TVkDeviceSize;
                        const aSize:TVkDeviceSize;
                        const aAlignment:TVkDeviceSize;
                        const aAllocationType:TPasLLMVulkanDeviceMemoryAllocationType);
       property MemoryChunk:TPasLLMVulkanDeviceMemoryChunk read fMemoryChunk;
       property Offset:TVkDeviceSize read fOffset;
       property Size:TVkDeviceSize read fSize;
       property Alignment:TVkDeviceSize read fAlignment write fAlignment;
       property AllocationType:TPasLLMVulkanDeviceMemoryAllocationType read fAllocationType;
       property MemoryBlock:TPasLLMVulkanDeviceMemoryBlock read fMemoryBlock write fMemoryBlock;
     end;

     PPasLLMVulkanDeviceMemoryChunkBlock=^TPasLLMVulkanDeviceMemoryChunkBlock;

     TPasLLMVulkanDeviceMemoryChunkList=record
      First:TPasLLMVulkanDeviceMemoryChunk;
      Last:TPasLLMVulkanDeviceMemoryChunk;
     end;

     PPasLLMVulkanDeviceMemoryChunkList=^TPasLLMVulkanDeviceMemoryChunkList;

     TPasLLMVulkanDeviceMemoryChunkLists=array[0..VK_MAX_MEMORY_TYPES-1] of TPasLLMVulkanDeviceMemoryChunkList;

     PPasLLMVulkanDeviceMemoryChunkLists=^TPasLLMVulkanDeviceMemoryChunkLists;

     // Backing allocation with ordered indices for its occupied and free subranges.
     { TPasLLMVulkanDeviceMemoryChunk }

     TPasLLMVulkanDeviceMemoryChunk=class
      private
       fMemoryManager:TPasLLMVulkanDeviceMemoryManager;
       fPreviousMemoryChunk:TPasLLMVulkanDeviceMemoryChunk;
       fNextMemoryChunk:TPasLLMVulkanDeviceMemoryChunk;
       fLock:TPasMPCriticalSection;
       fMemoryChunkFlags:TPasLLMVulkanDeviceMemoryChunkFlags;
       fMemoryChunkList:PPasLLMVulkanDeviceMemoryChunkList;
       fSize:TVkDeviceSize;
       fUsed:TVkDeviceSize;
       fAllocationCount:TVkDeviceSize;
       fAllocationBytes:TVkDeviceSize;
       fAllocationSizeMin:TVkDeviceSize;
       fAllocationSizeMax:TVkDeviceSize;
       fUnusedRangeCount:TVkDeviceSize;
       fUnusedRangeSizeMin:TVkDeviceSize;
       fUnusedRangeSizeMax:TVkDeviceSize;
       fMappedOffset:TVkDeviceSize;
       fMappedSize:TVkDeviceSize;
       fOffsetRedBlackTree:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTree;
       fSizeRedBlackTree:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTree;
       fMemoryTypeIndex:TPasLLMUInt32;
       fMemoryTypeBits:TPasLLMUInt32;
       fMemoryHeapIndex:TPasLLMUInt32;
       fMemoryPropertyFlags:TVkMemoryPropertyFlags;
       fMemoryHeapFlags:TVkMemoryHeapFlags;
       fMemoryHandle:TVkDeviceMemory;
       fMemoryMinimumAlignment:TVkDeviceSize;
       fBufferImageGranularity:TVkDeviceSize;
       fMemoryMustBeAwareOfNonCoherentAtomSize:boolean;
       fMemory:PVkVoid;
       class procedure InitializeMemoryAllocateInfo(var aMemoryAllocateInfo:TVkMemoryAllocateInfo;
                                                    const aSize:TVkDeviceSize;
                                                    const aMemoryTypeIndex:TPasLLMUInt32;
                                                    const aMemoryDedicatedAllocateInfo:PVkMemoryDedicatedAllocateInfoKHR); static;
       procedure AdjustMappedMemoryRange(var aMappedMemoryRange:TVkMappedMemoryRange);
       procedure UpdateStatistics;
      public
       // An empty chunk, which TryCreate then fills: the manager makes one to reckon what a fresh
       // chunk would cost before it takes it
       constructor Create(const aMemoryManager:TPasLLMVulkanDeviceMemoryManager;
                          const aMemoryChunkList:PPasLLMVulkanDeviceMemoryChunkList); reintroduce; overload;
       constructor Create(const aMemoryManager:TPasLLMVulkanDeviceMemoryManager;
                          const aMemoryChunkFlags:TPasLLMVulkanDeviceMemoryChunkFlags;
                          const aSize:TVkDeviceSize;
                          const aSizeIsMinimumSize:boolean;
                          const aMemoryTypeBits:TPasLLMUInt32;
                          const aMemoryRequiredPropertyFlags:TVkMemoryPropertyFlags;
                          const aMemoryPreferredPropertyFlags:TVkMemoryPropertyFlags;
                          const aMemoryAvoidPropertyFlags:TVkMemoryPropertyFlags;
                          const aMemoryPreferredNotPropertyFlags:TVkMemoryPropertyFlags;
                          const aMemoryRequiredHeapFlags:TVkMemoryHeapFlags;
                          const aMemoryPreferredHeapFlags:TVkMemoryHeapFlags;
                          const aMemoryAvoidHeapFlags:TVkMemoryHeapFlags;
                          const aMemoryPreferredNotHeapFlags:TVkMemoryHeapFlags;
                          const aMemoryChunkList:PPasLLMVulkanDeviceMemoryChunkList;
                          const aMemoryDedicatedAllocateInfo:PVkMemoryDedicatedAllocateInfoKHR); reintroduce; overload;
       destructor Destroy; override;
       function TryCreate(const aMemoryChunkFlags:TPasLLMVulkanDeviceMemoryChunkFlags;
                          const aSize:TVkDeviceSize;
                          const aSizeIsMinimumSize:boolean;
                          const aMemoryTypeBits:TPasLLMUInt32;
                          const aMemoryRequiredPropertyFlags:TVkMemoryPropertyFlags;
                          const aMemoryPreferredPropertyFlags:TVkMemoryPropertyFlags;
                          const aMemoryAvoidPropertyFlags:TVkMemoryPropertyFlags;
                          const aMemoryPreferredNotPropertyFlags:TVkMemoryPropertyFlags;
                          const aMemoryRequiredHeapFlags:TVkMemoryHeapFlags;
                          const aMemoryPreferredHeapFlags:TVkMemoryHeapFlags;
                          const aMemoryAvoidHeapFlags:TVkMemoryHeapFlags;
                          const aMemoryPreferredNotHeapFlags:TVkMemoryHeapFlags;
                          const aMemoryDedicatedAllocateInfo:PVkMemoryDedicatedAllocateInfoKHR;
                          const aRaiseExceptions:boolean=true;
                          const aCostThreshold:PPasLLMUInt32=nil):boolean;
       function AllocateMemory(aChunkBlock:PPasLLMVulkanDeviceMemoryChunkBlock;aOffset:PVkDeviceSize;const aSize,aAlignment:TVkDeviceSize;const aAllocationType:TPasLLMVulkanDeviceMemoryAllocationType):boolean; overload;
       function AllocateMemory(out aChunkBlock:TPasLLMVulkanDeviceMemoryChunkBlock;out aOffset:TVkDeviceSize;const aSize,aAlignment:TVkDeviceSize;const aAllocationType:TPasLLMVulkanDeviceMemoryAllocationType):boolean; overload;
       function FreeMemory(const aOffset:TVkDeviceSize):boolean;
       function MapMemory(const aOffset:TVkDeviceSize=0;const aSize:TVkDeviceSize=TVkDeviceSize(VK_WHOLE_SIZE)):PVkVoid;
       procedure UnmapMemory;
       procedure FlushMappedMemory;
       procedure FlushMappedMemoryRange(const aBase:pointer;const aSize:TVkDeviceSize);
       procedure InvalidateMappedMemory;
       procedure InvalidateMappedMemoryRange(const aBase:pointer;const aSize:TVkDeviceSize);
       property Memory:PVkVoid read fMemory;
       property MemoryManager:TPasLLMVulkanDeviceMemoryManager read fMemoryManager;
       property Size:TVkDeviceSize read fSize;
       property MemoryChunkFlags:TPasLLMVulkanDeviceMemoryChunkFlags read fMemoryChunkFlags;
       property MemoryPropertyFlags:TVkMemoryPropertyFlags read fMemoryPropertyFlags;
       property MemoryHeapFlags:TVkMemoryHeapFlags read fMemoryHeapFlags;
       property MemoryTypeIndex:TPasLLMUInt32 read fMemoryTypeIndex;
       property MemoryTypeBits:TPasLLMUInt32 read fMemoryTypeBits;
       property MemoryHeapIndex:TPasLLMUInt32 read fMemoryHeapIndex;
       property MemoryMinimumAlignment:TVkDeviceSize read fMemoryMinimumAlignment;
       property Handle:TVkDeviceMemory read fMemoryHandle;
     end;

     // Connects a resource allocation to its owning chunk and block.
     { TPasLLMVulkanDeviceMemoryBlock }

     TPasLLMVulkanDeviceMemoryBlock=class
      private
       fMemoryManager:TPasLLMVulkanDeviceMemoryManager;
       fMemoryChunk:TPasLLMVulkanDeviceMemoryChunk;
       fMemoryChunkBlock:TPasLLMVulkanDeviceMemoryChunkBlock;
       fOffset:TVkDeviceSize;
       fSize:TVkDeviceSize;
       fPreviousMemoryBlock:TPasLLMVulkanDeviceMemoryBlock;
       fNextMemoryBlock:TPasLLMVulkanDeviceMemoryBlock;
       fAssociatedObject:TObject;
       fInUse:Boolean;
       fName:TPasLLMRawByteString;
      public
       constructor Create(const aMemoryManager:TPasLLMVulkanDeviceMemoryManager;
                          const aMemoryChunk:TPasLLMVulkanDeviceMemoryChunk;
                          const aMemoryChunkBlock:TPasLLMVulkanDeviceMemoryChunkBlock;
                          const aOffset:TVkDeviceSize;
                          const aSize:TVkDeviceSize;
                          const aName:TPasLLMRawByteString=''); reintroduce;
       destructor Destroy; override;
       function MapMemory(const aOffset:TVkDeviceSize=0;const aSize:TVkDeviceSize=TVkDeviceSize(VK_WHOLE_SIZE)):PVkVoid;
       procedure UnmapMemory;
       procedure FlushMappedMemory;
       procedure FlushMappedMemoryRange(const aBase:pointer;const aSize:TVkDeviceSize);
       procedure InvalidateMappedMemory;
       procedure InvalidateMappedMemoryRange(const aBase:pointer;const aSize:TVkDeviceSize);
       function Fill(const aData:PVkVoid;const aSize:TVkDeviceSize):TVkDeviceSize;
       procedure FreeMemory;
       class procedure FreeMemoryAndNil(var aMemoryBlock:TPasLLMVulkanDeviceMemoryBlock); static;
       property MemoryManager:TPasLLMVulkanDeviceMemoryManager read fMemoryManager;
       property MemoryChunk:TPasLLMVulkanDeviceMemoryChunk read fMemoryChunk;
       property MemoryChunkBlock:TPasLLMVulkanDeviceMemoryChunkBlock read fMemoryChunkBlock;
       property Offset:TVkDeviceSize read fOffset;
       property Size:TVkDeviceSize read fSize;
       property AssociatedObject:TObject read fAssociatedObject write fAssociatedObject;
       property Name:TPasLLMRawByteString read fName write fName;
     end;

     // Allocates and reclaims device memory across the supported memory types.
     { TPasLLMVulkanDeviceMemoryManager }

     TPasLLMVulkanDeviceMemoryManager=class
      private
       // Whether the driver can be asked whether a buffer wants a memory object of its own: through
       // VK_KHR_dedicated_allocation, through the core call of Vulkan 1.1, or not at all
       type TDedicatedAllocationSupport=
             (
              None,
              KHR,
              Core
             );
      private
       fVulkan:TVulkan;
       fDeviceHandle:TVkDevice;
       fMemoryProperties:TVkPhysicalDeviceMemoryProperties;
       fLimits:TVkPhysicalDeviceLimits;
       fLock:TPasMPCriticalSection;
       fMemoryChunkList:TPasLLMVulkanDeviceMemoryChunkList;
       fFirstMemoryBlock:TPasLLMVulkanDeviceMemoryBlock;
       fLastMemoryBlock:TPasLLMVulkanDeviceMemoryBlock;
       fDedicatedAllocationSupport:TDedicatedAllocationSupport;
       fTryToUseNewChunksWithLessCosts:boolean;
       fCountAllocations:TPasLLMSizeInt;
       fPeakAllocations:TPasLLMSizeInt;
       // How many pieces are given out at this moment and how many at the most: with one memory object
       // per piece, this is what the driver would have been asked for
       fCountBlocks:TPasLLMSizeInt;
       fPeakBlocks:TPasLLMSizeInt;
      public
       constructor Create(const aVulkan:TVulkan;
                          const aDeviceHandle:TVkDevice;
                          const aMemoryProperties:TVkPhysicalDeviceMemoryProperties;
                          const aLimits:TVkPhysicalDeviceLimits;
                          const aDedicatedAllocation:boolean); reintroduce;
       destructor Destroy; override;

       function GetBufferMemoryRequirements(const aBufferHandle:TVkBuffer;
                                            out aRequiresDedicatedAllocation:boolean;
                                            out aPrefersDedicatedAllocation:boolean):TVkMemoryRequirements;

       // Whether an allocation of this shape would get a memory object of its own
       function WouldUseDedicatedAllocation(const aMemoryBlockFlags:TPasLLMVulkanDeviceMemoryBlockFlags;
                                            const aMemoryBlockSize:TVkDeviceSize;
                                            const aMemoryAllocationType:TPasLLMVulkanDeviceMemoryAllocationType;
                                            const aHasDedicatedAllocationData:boolean):boolean;

       function AllocateMemoryBlock(const aMemoryBlockFlags:TPasLLMVulkanDeviceMemoryBlockFlags;
                                    const aMemoryBlockSize:TVkDeviceSize;
                                    const aMemoryBlockAlignment:TVkDeviceSize;
                                    const aMemoryTypeBits:TPasLLMUInt32;
                                    const aMemoryRequiredPropertyFlags:TVkMemoryPropertyFlags;
                                    const aMemoryPreferredPropertyFlags:TVkMemoryPropertyFlags;
                                    const aMemoryAvoidPropertyFlags:TVkMemoryPropertyFlags;
                                    const aMemoryPreferredNotPropertyFlags:TVkMemoryPropertyFlags;
                                    const aMemoryRequiredHeapFlags:TVkMemoryHeapFlags;
                                    const aMemoryPreferredHeapFlags:TVkMemoryHeapFlags;
                                    const aMemoryAvoidHeapFlags:TVkMemoryHeapFlags;
                                    const aMemoryPreferredNotHeapFlags:TVkMemoryHeapFlags;
                                    const aMemoryAllocationType:TPasLLMVulkanDeviceMemoryAllocationType;
                                    const aMemoryDedicatedAllocationDataHandle:pointer=nil;
                                    const aName:TPasLLMRawByteString=''):TPasLLMVulkanDeviceMemoryBlock;
       function FreeMemoryBlock(const aMemoryBlock:TPasLLMVulkanDeviceMemoryBlock;const aDoFree:Boolean=true):boolean;

       property TryToUseNewChunksWithLessCosts:boolean read fTryToUseNewChunksWithLessCosts write fTryToUseNewChunksWithLessCosts;
       // How many memory objects of the driver are held at this moment, and how many at the most.
       // maxMemoryAllocationCount is what these are measured against
       property CountAllocations:TPasLLMSizeInt read fCountAllocations;
       property PeakAllocations:TPasLLMSizeInt read fPeakAllocations;
       property CountBlocks:TPasLLMSizeInt read fCountBlocks;
       property PeakBlocks:TPasLLMSizeInt read fPeakBlocks;
     end;

// The name of a result code, such as VK_ERROR_OUT_OF_DEVICE_MEMORY
function PasLLMVulkanResultToString(const aResultCode:TVkResult):string;

// Raises EPasLLMVulkanResult on an error code; the positive codes (VK_TIMEOUT, VK_INCOMPLETE, ...) are no
// errors and pass
procedure PasLLMVulkanCheckResult(const aResultCode:TVkResult;const aWhere:string='');

implementation

function MinUInt64(const a,b:TPasLLMUInt64):TPasLLMUInt64; inline;
begin
 if a<b then begin
  result:=a;
 end else begin
  result:=b;
 end;
end;

function MaxUInt64(const a,b:TPasLLMUInt64):TPasLLMUInt64; inline;
begin
 if a>b then begin
  result:=a;
 end else begin
  result:=b;
 end;
end;

function MaxInt64(const a,b:TPasLLMInt64):TPasLLMInt64; inline;
begin
 if a>b then begin
  result:=a;
 end else begin
  result:=b;
 end;
end;

function VulkanDeviceSizeRoundUpToPowerOfTwo(Value:TVkDeviceSize):TVkDeviceSize;
begin
 dec(Value);
 Value:=Value or (Value shr 1);
 Value:=Value or (Value shr 2);
 Value:=Value or (Value shr 4);
 Value:=Value or (Value shr 8);
 Value:=Value or (Value shr 16);
 Value:=Value or (Value shr 32);
 result:=Value+1;
end;

function VulkanDeviceSizeAlignDown(Value,Alignment:TVkDeviceSize):TVkDeviceSize;
begin
 result:=(Value div Alignment)*Alignment;
end;

function VulkanDeviceSizeAlignUp(Value,Alignment:TVkDeviceSize):TVkDeviceSize;
begin
 result:=((Value+(Alignment-1)) div Alignment)*Alignment;
end;

function PasLLMVulkanResultToString(const aResultCode:TVkResult):string;
begin
 case aResultCode of
  VK_SUCCESS:begin
   result:='VK_SUCCESS';
  end;
  VK_NOT_READY:begin
   result:='VK_NOT_READY';
  end;
  VK_TIMEOUT:begin
   result:='VK_TIMEOUT';
  end;
  VK_EVENT_SET:begin
   result:='VK_EVENT_SET';
  end;
  VK_EVENT_RESET:begin
   result:='VK_EVENT_RESET';
  end;
  VK_INCOMPLETE:begin
   result:='VK_INCOMPLETE';
  end;
  VK_ERROR_OUT_OF_HOST_MEMORY:begin
   result:='VK_ERROR_OUT_OF_HOST_MEMORY';
  end;
  VK_ERROR_OUT_OF_DEVICE_MEMORY:begin
   result:='VK_ERROR_OUT_OF_DEVICE_MEMORY';
  end;
  VK_ERROR_INITIALIZATION_FAILED:begin
   result:='VK_ERROR_INITIALIZATION_FAILED';
  end;
  VK_ERROR_DEVICE_LOST:begin
   result:='VK_ERROR_DEVICE_LOST';
  end;
  VK_ERROR_MEMORY_MAP_FAILED:begin
   result:='VK_ERROR_MEMORY_MAP_FAILED';
  end;
  VK_ERROR_LAYER_NOT_PRESENT:begin
   result:='VK_ERROR_LAYER_NOT_PRESENT';
  end;
  VK_ERROR_EXTENSION_NOT_PRESENT:begin
   result:='VK_ERROR_EXTENSION_NOT_PRESENT';
  end;
  VK_ERROR_FEATURE_NOT_PRESENT:begin
   result:='VK_ERROR_FEATURE_NOT_PRESENT';
  end;
  VK_ERROR_INCOMPATIBLE_DRIVER:begin
   result:='VK_ERROR_INCOMPATIBLE_DRIVER';
  end;
  VK_ERROR_TOO_MANY_OBJECTS:begin
   result:='VK_ERROR_TOO_MANY_OBJECTS';
  end;
  VK_ERROR_FORMAT_NOT_SUPPORTED:begin
   result:='VK_ERROR_FORMAT_NOT_SUPPORTED';
  end;
  VK_ERROR_FRAGMENTED_POOL:begin
   result:='VK_ERROR_FRAGMENTED_POOL';
  end;
  VK_ERROR_UNKNOWN:begin
   result:='VK_ERROR_UNKNOWN';
  end;
  VK_ERROR_OUT_OF_POOL_MEMORY:begin
   result:='VK_ERROR_OUT_OF_POOL_MEMORY';
  end;
  VK_ERROR_INVALID_EXTERNAL_HANDLE:begin
   result:='VK_ERROR_INVALID_EXTERNAL_HANDLE';
  end;
  VK_ERROR_FRAGMENTATION:begin
   result:='VK_ERROR_FRAGMENTATION';
  end;
  VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS:begin
   result:='VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS';
  end;
  VK_ERROR_NOT_PERMITTED:begin
   result:='VK_ERROR_NOT_PERMITTED';
  end;
  VK_ERROR_VALIDATION_FAILED:begin
   result:='VK_ERROR_VALIDATION_FAILED';
  end;
  VK_ERROR_INVALID_SHADER_NV:begin
   result:='VK_ERROR_INVALID_SHADER_NV';
  end;
  VK_ERROR_SURFACE_LOST_KHR:begin
   result:='VK_ERROR_SURFACE_LOST_KHR';
  end;
  VK_ERROR_OUT_OF_DATE_KHR:begin
   result:='VK_ERROR_OUT_OF_DATE_KHR';
  end;
  VK_SUBOPTIMAL_KHR:begin
   result:='VK_SUBOPTIMAL_KHR';
  end;
  VK_PIPELINE_COMPILE_REQUIRED:begin
   result:='VK_PIPELINE_COMPILE_REQUIRED';
  end;
  else begin
   result:='VkResult '+IntToStr(TPasLLMInt32(aResultCode));
  end;
 end;
end;

procedure PasLLMVulkanCheckResult(const aResultCode:TVkResult;const aWhere:string);
begin
 if TPasLLMInt32(aResultCode)<0 then begin
  raise EPasLLMVulkanResult.Create(aResultCode,aWhere);
 end;
end;

{ EPasLLMVulkanResult }

// Format the result code and the operation that returned it.
constructor EPasLLMVulkanResult.Create(const aResultCode:TVkResult;const aWhere:string);
begin
 fResultCode:=aResultCode;
 if length(aWhere)>0 then begin
  inherited Create((aWhere+': ')+PasLLMVulkanResultToString(aResultCode));
 end else begin
  inherited Create(PasLLMVulkanResultToString(aResultCode));
 end;
end;

destructor EPasLLMVulkanResult.Destroy;
begin
 inherited Destroy;
end;

{ TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode }

constructor TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode.Create(const aKey:TPasLLMUInt64=0;
                                                                       const aValue:TPasLLMVulkanDeviceMemoryChunkBlock=nil;
                                                                       const aLeft:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode=nil;
                                                                       const aRight:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode=nil;
                                                                       const aParent:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode=nil;
                                                                       const aColor:boolean=false);
begin
 inherited Create;
 fKey:=aKey;
 fValue:=aValue;
 fLeft:=aLeft;
 fRight:=aRight;
 fParent:=aParent;
 fColor:=aColor;
end;

destructor TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode.Destroy;
begin
 FreeAndNil(fLeft);
 FreeAndNil(fRight);
 inherited Destroy;
end;

procedure TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode.Clear;
begin
 fKey:=0;
 fLeft:=nil;
 fRight:=nil;
 fParent:=nil;
 fColor:=false;
end;

function TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode.Minimum:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
begin
 result:=self;
 while assigned(result.fLeft) do begin
  result:=result.fLeft;
 end;
end;

function TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode.Maximum:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
begin
 result:=self;
 while assigned(result.fRight) do begin
  result:=result.fRight;
 end;
end;

// Find the preceding block in the tree's ordering.
function TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode.Predecessor:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
var Last:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
begin

 if assigned(fLeft) then begin
  result:=fLeft;

  while assigned(result) and assigned(result.fRight) do begin
   result:=result.fRight;
  end;
 end else begin

  Last:=self;
  result:=fParent;

  while assigned(result) and (result.fLeft=Last) do begin
   Last:=result;
   result:=result.Parent;
  end;

 end;

end;

// Find the following block in the tree's ordering.
function TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode.Successor:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
var Last:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
begin

 if assigned(fRight) then begin
  result:=fRight;

  while assigned(result) and assigned(result.fLeft) do begin
   result:=result.fLeft;
  end;
 end else begin

  Last:=self;
  result:=fParent;

  while assigned(result) and (result.fRight=Last) do begin
   Last:=result;
   result:=result.Parent;
  end;

 end;

end;

{ TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTree }

constructor TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTree.Create;
begin
 inherited Create;
 fRoot:=nil;
end;

destructor TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTree.Destroy;
begin
 Clear;
 inherited Destroy;
end;

procedure TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTree.Clear;
begin
 FreeAndNil(fRoot);
end;

// Rotate the subtree left and reconnect its parent links.
procedure TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTree.RotateLeft(x:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode);
var y:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
begin

 y:=x.fRight;
 x.fRight:=y.fLeft;

 if assigned(y.fLeft) then begin
  y.fLeft.fParent:=x;
 end;

 y.fParent:=x.fParent;

 if x=fRoot then begin
  fRoot:=y;
 end else if x=x.fParent.fLeft then begin
  x.fparent.fLeft:=y;
 end else begin
  x.fParent.fRight:=y;
 end;

 y.fLeft:=x;
 x.fParent:=y;

end;

// Rotate the subtree right and reconnect its parent links.
procedure TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTree.RotateRight(x:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode);
var y:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
begin

 y:=x.fLeft;
 x.fLeft:=y.fRight;

 if assigned(y.fRight) then begin
  y.fRight.fParent:=x;
 end;

 y.fParent:=x.fParent;

 if x=fRoot then begin
  fRoot:=y;
 end else if x=x.fParent.fRight then begin
  x.fParent.fRight:=y;
 end else begin
  x.fParent.fLeft:=y;
 end;

 y.fRight:=x;
 x.fParent:=y;

end;

// Locate the block with the requested ordering key.
function TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTree.Find(const aKey:TVkDeviceSize):TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
begin

 result:=fRoot;

 while assigned(result) do begin
  if aKey<result.fKey then begin
   result:=result.fLeft;
  end else if aKey>result.fKey then begin
   result:=result.fRight;
  end else begin
   exit;
  end;
 end;

 result:=nil;

end;

// Insert the allocation range into the ordered tree.
function TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTree.Insert(const aKey:TVkDeviceSize;
                                                                const aValue:TPasLLMVulkanDeviceMemoryChunkBlock):TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
var x,y,xParentParent:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
begin

 // Down to the leaf position for the key
 x:=fRoot;
 y:=nil;

 while assigned(x) do begin

  y:=x;

  if aKey<x.fKey then begin
   x:=x.fLeft;
  end else begin
   x:=x.fRight;
  end;

 end;

 // A new red node hung in there, or as the root
 result:=TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode.Create(aKey,aValue,nil,nil,y,true);

 if assigned(y) then begin
  if aKey<y.fKey then begin
   y.Left:=result;
  end else begin
   y.Right:=result;
  end;
 end else begin
  fRoot:=result;
 end;

 // The red-black rules restored on the way up, by recoloring and rotating
 x:=result;

 while (((x<>fRoot) and assigned(x.fParent)) and assigned(x.fParent.fParent)) and x.fParent.fColor do begin

  xParentParent:=x.fParent.fParent;

  if x.fParent=xParentParent.fLeft then begin

   y:=xParentParent.fRight;

   if assigned(y) and y.fColor then begin
    x.fParent.fColor:=false;
    y.fColor:=false;
    xParentParent.fColor:=true;
    x:=xParentParent;
   end else begin

    if x=x.fParent.fRight then begin
     x:=x.fParent;
     RotateLeft(x);
    end;

    x.fParent.fColor:=false;
    xParentParent.fColor:=true;
    RotateRight(xParentParent);

   end;

  end else begin

   y:=xParentParent.fLeft;

   if assigned(y) and y.fColor then begin
    x.fParent.fColor:=false;
    y.fColor:=false;
    x.fParent.fParent.fColor:=true;
    x:=x.fParent.fParent;
   end else begin

    if x=x.fParent.fLeft then begin
     x:=x.fParent;
     RotateRight(x);
    end;

    x.fParent.fColor:=false;
    xParentParent.fColor:=true;
    RotateLeft(xParentParent);

   end;

  end;

 end;

 fRoot.fColor:=false;

end;

// Remove the range and restore the tree links.
procedure TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTree.Remove(const aNode:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode);
var w,x,y,z,xParent:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
    TemporaryColor:boolean;
begin

 z:=aNode;
 y:=z;
 x:=nil;
 xParent:=nil;

 if assigned(x) and assigned(xParent) then begin

  // For to suppress "Value assigned to '*' never used" hints
 end;

 // The node actually unlinked, itself or its in-order successor, and the child taking its place
 if assigned(y.fLeft) then begin

  if assigned(y.fRight) then begin

   y:=y.fRight;

   while assigned(y.fLeft) do begin
    y:=y.fLeft;
   end;

   x:=y.fRight;

  end else begin
   x:=y.fLeft;
  end;

 end else begin
  x:=y.fRight;
 end;

 // Spliced out, a successor taking over the node's place and color
 if y<>z then begin

  z.fLeft.fParent:=y;
  y.fLeft:=z.fLeft;

  if y<>z.fRight then begin

   xParent:=y.fParent;

   if assigned(x) then begin
    x.fParent:=y.fParent;
   end;

   y.fParent.fLeft:=x;
   y.fRight:=z.fRight;
   z.fRight.fParent:=y;

  end else begin
   xParent:=y;
  end;

  if fRoot=z then begin
   fRoot:=y;
  end else if z.fParent.fLeft=z then begin
   z.fParent.fLeft:=y;
  end else begin
   z.fParent.fRight:=y;
  end;

  y.fParent:=z.fParent;
  TemporaryColor:=y.fColor;
  y.fColor:=z.fColor;
  z.fColor:=TemporaryColor;
  y:=z;

 end else begin

  xParent:=y.fParent;

  if assigned(x) then begin
   x.fParent:=y.fParent;
  end;

  if fRoot=z then begin
   fRoot:=x;
  end else if z.fParent.fLeft=z then begin
   z.fParent.fLeft:=x;
  end else begin
   z.fParent.fRight:=x;
  end;

 end;

 // The red-black rules restored where a black node went, then the node freed
 if assigned(y) then begin

  if not y.fColor then begin

   while (x<>fRoot) and (not (assigned(x) and x.fColor)) do begin

    if x=xParent.fLeft then begin

     w:=xParent.fRight;

     if w.fColor then begin
      w.fColor:=false;
      xParent.fColor:=true;
      RotateLeft(xParent);
      w:=xParent.fRight;
     end;

     if not ((assigned(w.fLeft) and w.fLeft.fColor) or (assigned(w.fRight) and w.fRight.fColor)) then begin
      w.fColor:=true;
      x:=xParent;
      xParent:=xParent.fParent;
     end else begin

      if not (assigned(w.fRight) and w.fRight.fColor) then begin
       w.fLeft.fColor:=false;
       w.fColor:=true;
       RotateRight(w);
       w:=xParent.fRight;
      end;

      w.fColor:=xParent.fColor;
      xParent.fColor:=false;

      if assigned(w.fRight) then begin
       w.fRight.fColor:=false;
      end;

      RotateLeft(xParent);
      x:=fRoot;

     end;

    end else begin

     w:=xParent.fLeft;

     if w.fColor then begin
      w.fColor:=false;
      xParent.fColor:=true;
      RotateRight(xParent);
      w:=xParent.fLeft;
     end;

     if not ((assigned(w.fLeft) and w.fLeft.fColor) or (assigned(w.fRight) and w.fRight.fColor)) then begin
      w.fColor:=true;
      x:=xParent;
      xParent:=xParent.fParent;
     end else begin

      if not (assigned(w.fLeft) and w.fLeft.fColor) then begin
       w.fRight.fColor:=false;
       w.fColor:=true;
       RotateLeft(w);
       w:=xParent.fLeft;
      end;

      w.fColor:=xParent.fColor;
      xParent.fColor:=false;

      if assigned(w.fLeft) then begin
       w.fLeft.fColor:=false;
      end;

      RotateRight(xParent);
      x:=fRoot;

     end;

    end;

   end;

   if assigned(x) then begin
    x.fColor:=false;
   end;

  end;

  y.Clear;
  y.Free;

 end;

end;

procedure TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTree.Delete(const aKey:TVkDeviceSize);
var Node:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
begin
 Node:=Find(aKey);
 if assigned(Node) then begin
  Remove(Node);
 end;
end;

function TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTree.LeftMost:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
begin
 result:=fRoot;
 while assigned(result) and assigned(result.fLeft) do begin
  result:=result.fLeft;
 end;
end;

function TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTree.RightMost:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
begin
 result:=fRoot;
 while assigned(result) and assigned(result.fRight) do begin
  result:=result.fRight;
 end;
end;

{ TPasLLMVulkanDeviceMemoryChunkBlock }

// Index the suballocation by offset and, for a free block, by size.
constructor TPasLLMVulkanDeviceMemoryChunkBlock.Create(const aMemoryChunk:TPasLLMVulkanDeviceMemoryChunk;
                                                       const aOffset:TVkDeviceSize;
                                                       const aSize:TVkDeviceSize;
                                                       const aAlignment:TVkDeviceSize;
                                                       const aAllocationType:TPasLLMVulkanDeviceMemoryAllocationType;
                                                       const aMemoryBlock:TPasLLMVulkanDeviceMemoryBlock=nil);
begin

 inherited Create;
 fMemoryChunk:=aMemoryChunk;
 fOffset:=aOffset;
 fSize:=aSize;
 fAlignment:=aAlignment;
 fAllocationType:=aAllocationType;
 fOffsetRedBlackTreeNode:=fMemoryChunk.fOffsetRedBlackTree.Insert(aOffset,self);

 if fAllocationType=TPasLLMVulkanDeviceMemoryAllocationType.Free then begin
  fSizeRedBlackTreeNode:=fMemoryChunk.fSizeRedBlackTree.Insert(aSize,self);
 end;

 fMemoryBlock:=aMemoryBlock;

 if assigned(fMemoryBlock) then begin
  fMemoryBlock.fMemoryChunk:=fMemoryChunk;
  fMemoryBlock.fMemoryChunkBlock:=self;
 end;

end;

// Remove the block from the chunk's offset and free-size indices.
destructor TPasLLMVulkanDeviceMemoryChunkBlock.Destroy;
begin

 fMemoryChunk.fOffsetRedBlackTree.Remove(fOffsetRedBlackTreeNode);

 if fAllocationType=TPasLLMVulkanDeviceMemoryAllocationType.Free then begin
  fMemoryChunk.fSizeRedBlackTree.Remove(fSizeRedBlackTreeNode);
 end;

 if assigned(fMemoryBlock) then begin

  if fMemoryBlock.fMemoryChunk=fMemoryChunk then begin
   fMemoryBlock.fMemoryChunk:=nil;
  end;

  if fMemoryBlock.fMemoryChunkBlock=self then begin
   fMemoryBlock.fMemoryChunkBlock:=nil;
  end;

  fMemoryBlock:=nil;

 end;

 inherited Destroy;

end;

// Refresh the allocation block's stored bounds.
procedure TPasLLMVulkanDeviceMemoryChunkBlock.Update(const aOffset:TVkDeviceSize;
                                                     const aSize:TVkDeviceSize;
                                                     const aAlignment:TVkDeviceSize;
                                                     const aAllocationType:TPasLLMVulkanDeviceMemoryAllocationType);
begin

 if fOffset<>aOffset then begin
  fMemoryChunk.fOffsetRedBlackTree.Remove(fOffsetRedBlackTreeNode);
  fOffsetRedBlackTreeNode:=fMemoryChunk.fOffsetRedBlackTree.Insert(aOffset,self);
 end;

 if ((fAllocationType=TPasLLMVulkanDeviceMemoryAllocationType.Free)<>(aAllocationType=TPasLLMVulkanDeviceMemoryAllocationType.Free)) or (fSize<>aSize) then begin

  if fAllocationType=TPasLLMVulkanDeviceMemoryAllocationType.Free then begin
   fMemoryChunk.fSizeRedBlackTree.Remove(fSizeRedBlackTreeNode);
  end;

  if aAllocationType=TPasLLMVulkanDeviceMemoryAllocationType.Free then begin
   fSizeRedBlackTreeNode:=fMemoryChunk.fSizeRedBlackTree.Insert(aSize,self);
  end;

 end;

 fOffset:=aOffset;
 fSize:=aSize;
 fAlignment:=aAlignment;
 fAllocationType:=aAllocationType;

 if fAllocationType=TPasLLMVulkanDeviceMemoryAllocationType.Free then begin
  if assigned(fMemoryBlock) then begin

   if fMemoryBlock.fMemoryChunk=fMemoryChunk then begin
    fMemoryBlock.fMemoryChunk:=nil;
   end;

   if fMemoryBlock.fMemoryChunkBlock=self then begin
    fMemoryBlock.fMemoryChunkBlock:=nil;
   end;

   fMemoryBlock:=nil;

  end;
 end;

end;

{ TPasLLMVulkanDeviceMemoryChunk }

constructor TPasLLMVulkanDeviceMemoryChunk.Create(const aMemoryManager:TPasLLMVulkanDeviceMemoryManager;
                                                  const aMemoryChunkList:PPasLLMVulkanDeviceMemoryChunkList);
begin
 inherited Create;
 fMemoryManager:=aMemoryManager;
 fLock:=nil;
 fMemory:=nil;
 fOffsetRedBlackTree:=nil;
 fPreviousMemoryChunk:=nil;
 fNextMemoryChunk:=nil;
 fMemoryChunkList:=aMemoryChunkList;
 fMemoryHandle:=VK_NULL_HANDLE;
 fBufferImageGranularity:=1;
end;

// Prepare a device-memory chunk and its allocation indices.
constructor TPasLLMVulkanDeviceMemoryChunk.Create(const aMemoryManager:TPasLLMVulkanDeviceMemoryManager;
                                                  const aMemoryChunkFlags:TPasLLMVulkanDeviceMemoryChunkFlags;
                                                  const aSize:TVkDeviceSize;
                                                  const aSizeIsMinimumSize:boolean;
                                                  const aMemoryTypeBits:TPasLLMUInt32;
                                                  const aMemoryRequiredPropertyFlags:TVkMemoryPropertyFlags;
                                                  const aMemoryPreferredPropertyFlags:TVkMemoryPropertyFlags;
                                                  const aMemoryAvoidPropertyFlags:TVkMemoryPropertyFlags;
                                                  const aMemoryPreferredNotPropertyFlags:TVkMemoryPropertyFlags;
                                                  const aMemoryRequiredHeapFlags:TVkMemoryHeapFlags;
                                                  const aMemoryPreferredHeapFlags:TVkMemoryHeapFlags;
                                                  const aMemoryAvoidHeapFlags:TVkMemoryHeapFlags;
                                                  const aMemoryPreferredNotHeapFlags:TVkMemoryHeapFlags;
                                                  const aMemoryChunkList:PPasLLMVulkanDeviceMemoryChunkList;
                                                  const aMemoryDedicatedAllocateInfo:PVkMemoryDedicatedAllocateInfoKHR);
begin

 inherited Create;

 fMemoryManager:=aMemoryManager;

 fLock:=nil;

 fMemory:=nil;

 fOffsetRedBlackTree:=nil;

 fPreviousMemoryChunk:=nil;

 fNextMemoryChunk:=nil;

 fMemoryChunkList:=aMemoryChunkList;

 fMemoryHandle:=VK_NULL_HANDLE;

 fBufferImageGranularity:=1;

 TryCreate(aMemoryChunkFlags,
           aSize,
           aSizeIsMinimumSize,
           aMemoryTypeBits,
           aMemoryRequiredPropertyFlags,
           aMemoryPreferredPropertyFlags,
           aMemoryAvoidPropertyFlags,
           aMemoryPreferredNotPropertyFlags,
           aMemoryRequiredHeapFlags,
           aMemoryPreferredHeapFlags,
           aMemoryAvoidHeapFlags,
           aMemoryPreferredNotHeapFlags,
           aMemoryDedicatedAllocateInfo,
           true,
           nil);

end;

// Release the mapped memory and the chunk's allocation indices.
destructor TPasLLMVulkanDeviceMemoryChunk.Destroy;
begin

 // A persistent mapping undone
 if (((TPasLLMVulkanDeviceMemoryChunkFlag.PersistentMapped in fMemoryChunkFlags) and
    assigned(fLock)) and
    assigned(fMemory)) and
    ((fMemoryPropertyFlags and TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))<>0) then begin
  fLock.Acquire;

  try
   fMemoryManager.fVulkan.UnmapMemory(fMemoryManager.fDeviceHandle,fMemoryHandle);
   fMemory:=nil;
  finally
   fLock.Release;
  end;
 end;

 // Every piece freed
 if assigned(fOffsetRedBlackTree) then begin
  while assigned(fOffsetRedBlackTree.fRoot) do begin
   fOffsetRedBlackTree.fRoot.fValue.Free;
  end;
 end;

 // Out of the manager's list of chunks
 if assigned(fPreviousMemoryChunk) then begin
  fPreviousMemoryChunk.fNextMemoryChunk:=fNextMemoryChunk;
 end else if assigned(fMemoryChunkList) and (fMemoryChunkList^.First=self) then begin
  fMemoryChunkList^.First:=fNextMemoryChunk;
 end;

 if assigned(fNextMemoryChunk) then begin
  fNextMemoryChunk.fPreviousMemoryChunk:=fPreviousMemoryChunk;
 end else if assigned(fMemoryChunkList) and (fMemoryChunkList^.Last=self) then begin
  fMemoryChunkList^.Last:=fPreviousMemoryChunk;
 end;

 // The memory object back to the driver
 if fMemoryHandle<>VK_NULL_HANDLE then begin

  if ((fMemoryPropertyFlags and TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))<>0) and assigned(fMemory) then begin
   fMemoryManager.fVulkan.UnmapMemory(fMemoryManager.fDeviceHandle,fMemoryHandle);
   fMemory:=nil;
  end;

  fMemoryManager.fVulkan.FreeMemory(fMemoryManager.fDeviceHandle,fMemoryHandle,nil);
  dec(fMemoryManager.fCountAllocations);

 end;

 FreeAndNil(fOffsetRedBlackTree);
 FreeAndNil(fSizeRedBlackTree);

 FreeAndNil(fLock);

 fMemoryHandle:=VK_NULL_HANDLE;

 inherited Destroy;

end;

// Accumulate the memory manager's allocation and usage counters.
procedure TPasLLMVulkanDeviceMemoryChunk.UpdateStatistics;
var Node:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
    MemoryChunkBlock:TPasLLMVulkanDeviceMemoryChunkBlock;
begin

 fLock.Acquire;

 try

  fUsed:=0;
  fAllocationCount:=0;
  fAllocationBytes:=0;
  fAllocationSizeMin:=TVkDeviceSize(VK_WHOLE_SIZE);
  fAllocationSizeMax:=0;
  fUnusedRangeCount:=0;
  fUnusedRangeSizeMin:=TVkDeviceSize(VK_WHOLE_SIZE);
  fUnusedRangeSizeMax:=0;

  // Free and used pieces counted in the order of their offsets
  Node:=fOffsetRedBlackTree.LeftMost;

  while assigned(Node) do begin

   MemoryChunkBlock:=Node.fValue;

   if MemoryChunkBlock.fAllocationType=TPasLLMVulkanDeviceMemoryAllocationType.Free then begin
    inc(fUnusedRangeCount);
    fUnusedRangeSizeMin:=Min(fUnusedRangeSizeMin,MemoryChunkBlock.fSize);
    fUnusedRangeSizeMax:=Max(fUnusedRangeSizeMax,MemoryChunkBlock.fSize);
   end else begin
    inc(fUsed,MemoryChunkBlock.fSize);
    inc(fAllocationCount);
    inc(fAllocationBytes,MemoryChunkBlock.fSize);
    fAllocationSizeMin:=Min(fAllocationSizeMin,MemoryChunkBlock.fSize);
    fAllocationSizeMax:=Max(fAllocationSizeMax,MemoryChunkBlock.fSize);
   end;

   Node:=Node.Successor;

  end;

  // No minimum or maximum where there is nothing
  if fAllocationCount=0 then begin
   fAllocationSizeMin:=0;
   fAllocationSizeMax:=0;
  end;

  if fUnusedRangeCount=0 then begin
   fUnusedRangeSizeMin:=0;
   fUnusedRangeSizeMax:=0;
  end;

 finally
  fLock.Release;
 end;

end;

// The allocate info of a chunk's memory object
class procedure TPasLLMVulkanDeviceMemoryChunk.InitializeMemoryAllocateInfo(var aMemoryAllocateInfo:TVkMemoryAllocateInfo;
                                                                            const aSize:TVkDeviceSize;
                                                                            const aMemoryTypeIndex:TPasLLMUInt32;
                                                                            const aMemoryDedicatedAllocateInfo:PVkMemoryDedicatedAllocateInfoKHR);
begin
 // Where the driver asked for a memory object of its own, its wish rides along as the tail
 FillChar(aMemoryAllocateInfo,SizeOf(TVkMemoryAllocateInfo),#0);
 aMemoryAllocateInfo.sType:=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
 aMemoryAllocateInfo.pNext:=aMemoryDedicatedAllocateInfo;
 aMemoryAllocateInfo.allocationSize:=aSize;
 aMemoryAllocateInfo.memoryTypeIndex:=aMemoryTypeIndex;
end;

// Create the device memory chunk if the allocation succeeds.
function TPasLLMVulkanDeviceMemoryChunk.TryCreate(const aMemoryChunkFlags:TPasLLMVulkanDeviceMemoryChunkFlags;
                                                  const aSize:TVkDeviceSize;
                                                  const aSizeIsMinimumSize:boolean;
                                                  const aMemoryTypeBits:TPasLLMUInt32;
                                                  const aMemoryRequiredPropertyFlags:TVkMemoryPropertyFlags;
                                                  const aMemoryPreferredPropertyFlags:TVkMemoryPropertyFlags;
                                                  const aMemoryAvoidPropertyFlags:TVkMemoryPropertyFlags;
                                                  const aMemoryPreferredNotPropertyFlags:TVkMemoryPropertyFlags;
                                                  const aMemoryRequiredHeapFlags:TVkMemoryHeapFlags;
                                                  const aMemoryPreferredHeapFlags:TVkMemoryHeapFlags;
                                                  const aMemoryAvoidHeapFlags:TVkMemoryHeapFlags;
                                                  const aMemoryPreferredNotHeapFlags:TVkMemoryHeapFlags;
                                                  const aMemoryDedicatedAllocateInfo:PVkMemoryDedicatedAllocateInfoKHR;
                                                  const aRaiseExceptions:boolean;
                                                  const aCostThreshold:PPasLLMUInt32):boolean;
type TBlacklistedHeaps=array of TPasLLMUInt32;
var Index,HeapIndex,CountBlacklistedHeaps,BlacklistedHeapIndex:TPasLLMInt32;
    CurrentCost,BestCost,MemoryTypeBits:TPasLLMUInt32;
    MemoryAllocateInfo:TVkMemoryAllocateInfo;
    CurrentSize,BestSize,CurrentWantedChunkSize,BestWantedChunkSize,ChunkSize:TVkDeviceSize;
    Found,OK:boolean;
    ResultCode,LastResultCode:TVkResult;
    PropertyFlags:TVkMemoryPropertyFlags;
    HeapFlags:TVkMemoryHeapFlags;
    BlacklistedHeaps:TBlacklistedHeaps;
begin

 // Nothing allocated yet
 fMemoryChunkFlags:=aMemoryChunkFlags;

 fSize:=aSize;

 fUsed:=0;

 fAllocationCount:=0;

 fAllocationBytes:=0;

 fAllocationSizeMin:=VK_WHOLE_SIZE;

 fAllocationSizeMax:=0;

 fUnusedRangeCount:=0;

 fUnusedRangeSizeMin:=VK_WHOLE_SIZE;

 fUnusedRangeSizeMax:=0;

 fMappedOffset:=0;

 fMappedSize:=fSize;

 fMemoryHandle:=VK_NULL_HANDLE;

 fMemory:=nil;

 fMemoryMustBeAwareOfNonCoherentAtomSize:=false;

 fMemoryMinimumAlignment:=1;

 LastResultCode:=VK_SUCCESS;

 // Memory type after memory type until one gives a memory object, heaps that ran full left out
 BlacklistedHeaps:=nil;
 CountBlacklistedHeaps:=0;

 try

  repeat

   // The best type: required flags present, avoided ones absent, the chunk fitting its heap, the fewest wishes missed
   fMemoryTypeIndex:=0;
   fMemoryTypeBits:=0;
   fMemoryHeapIndex:=0;
   BestSize:=0;
   BestCost:=High(TPasLLMUInt32);
   BestWantedChunkSize:=aSize;
   Found:=false;
   MemoryTypeBits:=aMemoryTypeBits;

   while MemoryTypeBits<>0 do begin

    Index:=TPasMPMath.BitScanForward32(MemoryTypeBits);
    MemoryTypeBits:=MemoryTypeBits and (MemoryTypeBits-1);

    if Index>=length(fMemoryManager.fMemoryProperties.memoryTypes) then begin
     break;
    end;

    if (aMemoryTypeBits and (TPasLLMUInt32(1) shl Index))<>0 then begin

     PropertyFlags:=fMemoryManager.fMemoryProperties.memoryTypes[Index].propertyFlags;

     if ((aMemoryRequiredPropertyFlags=0) or ((PropertyFlags and aMemoryRequiredPropertyFlags)=aMemoryRequiredPropertyFlags)) and
        ((aMemoryAvoidPropertyFlags=0) or ((PropertyFlags and aMemoryAvoidPropertyFlags)=0)) then begin
      HeapIndex:=fMemoryManager.fMemoryProperties.memoryTypes[Index].heapIndex;
      CurrentSize:=fMemoryManager.fMemoryProperties.memoryHeaps[HeapIndex].size;

      if aSizeIsMinimumSize then begin
{$ifdef Android}
       if aSize<PasLLMVulkanDeviceMemoryDefaultSmallHeapChunkSize then begin
        CurrentWantedChunkSize:=PasLLMVulkanDeviceMemoryDefaultSmallHeapChunkSize;
       end else begin
        CurrentWantedChunkSize:=aSize;
       end;
{$else}
       if CurrentSize<=PasLLMVulkanDeviceMemorySmallMaximumHeapSize then begin
        if CurrentSize>=PasLLMVulkanDeviceMemoryDefaultSmallHeapChunkSize then begin
         CurrentWantedChunkSize:=MinUInt64(MaxUInt64(VulkanDeviceSizeAlignUp(CurrentSize shr 3,PasLLMVulkanDeviceMemoryHeapAlignChunkSize),aSize),CurrentSize);
        end else begin
         if aSize<PasLLMVulkanDeviceMemoryDefaultSmallHeapChunkSize then begin
          CurrentWantedChunkSize:=PasLLMVulkanDeviceMemoryDefaultSmallHeapChunkSize;
         end else begin
          CurrentWantedChunkSize:=aSize;
         end;
        end;
       end else begin
        if aSize<PasLLMVulkanDeviceMemoryDefaultLargeHeapChunkSize then begin
         CurrentWantedChunkSize:=PasLLMVulkanDeviceMemoryDefaultLargeHeapChunkSize;
        end else begin
         CurrentWantedChunkSize:=aSize;
        end;
       end;
{$endif}
      end else begin
       CurrentWantedChunkSize:=aSize;
      end;

      if CurrentWantedChunkSize<=CurrentSize then begin

       HeapFlags:=fMemoryManager.fMemoryProperties.memoryHeaps[HeapIndex].flags;

       if ((aMemoryRequiredHeapFlags=0) or ((HeapFlags and aMemoryRequiredHeapFlags)=aMemoryRequiredHeapFlags)) and
          ((aMemoryAvoidHeapFlags=0) or ((HeapFlags and aMemoryAvoidHeapFlags)=0)) then begin
        CurrentCost:=((TPasMPMath.PopulationCount(aMemoryPreferredPropertyFlags and (not PropertyFlags))+
                     TPasMPMath.PopulationCount(PropertyFlags and aMemoryPreferredNotPropertyFlags))+
                     TPasMPMath.PopulationCount(aMemoryPreferredHeapFlags and (not HeapFlags)))+
                     TPasMPMath.PopulationCount(HeapFlags and aMemoryPreferredNotHeapFlags);

        if (
            (CurrentCost<BestCost) or
            (
             (CurrentCost=BestCost) and
             (BestSize<CurrentSize)
            )
           ) and
           (
            (not assigned(aCostThreshold)) or
            (CurrentCost<aCostThreshold^)
           ) then begin
         OK:=true;

         for BlacklistedHeapIndex:=0 to CountBlacklistedHeaps-1 do begin
          if BlacklistedHeaps[BlacklistedHeapIndex]=fMemoryManager.fMemoryProperties.memoryTypes[Index].heapIndex then begin
           OK:=false;
           break;
          end;
         end;

         if OK then begin

          BestCost:=CurrentCost;
          BestSize:=CurrentSize;
          BestWantedChunkSize:=CurrentWantedChunkSize;
          fMemoryTypeIndex:=Index;
          fMemoryTypeBits:=TPasLLMUInt32(1) shl Index;
          fMemoryHeapIndex:=fMemoryManager.fMemoryProperties.memoryTypes[Index].heapIndex;
          Found:=true;

          if BestCost=0 then begin
           break;
          end;

         end;
        end;
       end;

      end;
     end;

    end;

   end;

   // Nothing fitting left
   if not Found then begin
    if aRaiseExceptions then begin
     if LastResultCode<>VK_SUCCESS then begin
      PasLLMVulkanCheckResult(LastResultCode);
     end;

     raise EPasLLMVulkanMemoryAllocation.Create('No suitable device memory heap available');
    end else begin
     result:=false;
     exit;
    end;
   end;

   // The chosen type's flags and the alignment rules that come with it
   fMemoryPropertyFlags:=fMemoryManager.fMemoryProperties.memoryTypes[fMemoryTypeIndex].propertyFlags;

   fMemoryHeapFlags:=fMemoryManager.fMemoryProperties.memoryHeaps[fMemoryHeapIndex].flags;

   fBufferImageGranularity:=MaxUInt64(1,VulkanDeviceSizeRoundUpToPowerOfTwo(fMemoryManager.fLimits.bufferImageGranularity));

   fMemoryMustBeAwareOfNonCoherentAtomSize:=fMemoryManager.fLimits.nonCoherentAtomSize>1;

   if ((fMemoryPropertyFlags and
        (aMemoryRequiredPropertyFlags or aMemoryPreferredPropertyFlags)) and
       (TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) or
        TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)))=
      TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) then begin
    if fMemoryMinimumAlignment<fMemoryManager.fLimits.nonCoherentAtomSize then begin
     fMemoryMinimumAlignment:=fMemoryManager.fLimits.nonCoherentAtomSize;
    end;
   end;

   // The memory object asked for, unless the driver's count of them is exhausted
   InitializeMemoryAllocateInfo(MemoryAllocateInfo,
                                BestWantedChunkSize,
                                fMemoryTypeIndex,
                                aMemoryDedicatedAllocateInfo);

   if TPasLLMUInt64(fMemoryManager.fCountAllocations)>=fMemoryManager.fLimits.maxMemoryAllocationCount then begin

    LastResultCode:=VK_ERROR_TOO_MANY_OBJECTS;

    if aRaiseExceptions then begin
     raise EPasLLMVulkanMemoryAllocation.Create('Maximum Vulkan device memory allocation count reached');
    end else begin
     result:=false;
     exit;
    end;

   end;

   ResultCode:=fMemoryManager.fVulkan.AllocateMemory(fMemoryManager.fDeviceHandle,@MemoryAllocateInfo,nil,@fMemoryHandle);

   // A heap which ran out is left out on the next round, anything else ends the search
   case ResultCode of
    VK_ERROR_FRAGMENTED_POOL,
    VK_ERROR_OUT_OF_POOL_MEMORY,
    VK_ERROR_OUT_OF_HOST_MEMORY,
    VK_ERROR_OUT_OF_DEVICE_MEMORY:begin
     LastResultCode:=ResultCode;

     if length(BlacklistedHeaps)<(CountBlacklistedHeaps+1) then begin
      SetLength(BlacklistedHeaps,(CountBlacklistedHeaps+1)*2);
     end;

     BlacklistedHeaps[CountBlacklistedHeaps]:=fMemoryHeapIndex;
     inc(CountBlacklistedHeaps);
     continue;
    end;
    else begin
     PasLLMVulkanCheckResult(ResultCode);
     inc(fMemoryManager.fCountAllocations);

     if fMemoryManager.fCountAllocations>fMemoryManager.fPeakAllocations then begin
      fMemoryManager.fPeakAllocations:=fMemoryManager.fCountAllocations;
     end;

     if assigned(aCostThreshold) then begin
      aCostThreshold^:=BestCost;
     end;

     break;
    end;
   end;

  until false;

 finally
  BlacklistedHeaps:=nil;
 end;

 // The whole chunk as one free piece
 fOffsetRedBlackTree:=TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTree.Create;
 fSizeRedBlackTree:=TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTree.Create;

 TPasLLMVulkanDeviceMemoryChunkBlock.Create(self,0,BestWantedChunkSize,1,TPasLLMVulkanDeviceMemoryAllocationType.Free);

 fLock:=TPasMPCriticalSection.Create;

 // At the front of the manager's list of chunks
 if assigned(fMemoryChunkList^.First) then begin
  fMemoryChunkList^.First.fPreviousMemoryChunk:=self;
  fNextMemoryChunk:=fMemoryChunkList^.First;
 end else begin
  fMemoryChunkList^.Last:=self;
  fNextMemoryChunk:=nil;
 end;

 fMemoryChunkList^.First:=self;
 fPreviousMemoryChunk:=nil;

 // Mapped for good where asked for, the "if possible" wish only where the memory is host visible
 if TPasLLMVulkanDeviceMemoryChunkFlag.PersistentMappedIfPossibe in fMemoryChunkFlags then begin
  Exclude(fMemoryChunkFlags,TPasLLMVulkanDeviceMemoryChunkFlag.PersistentMappedIfPossibe);

  if (fMemoryPropertyFlags and TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))<>0 then begin
   Include(fMemoryChunkFlags,TPasLLMVulkanDeviceMemoryChunkFlag.PersistentMapped);
  end;
 end;

 if TPasLLMVulkanDeviceMemoryChunkFlag.PersistentMapped in fMemoryChunkFlags then begin

  fLock.Acquire;

  try
   if (fMemoryPropertyFlags and TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))<>0 then begin
    if assigned(fMemory) then begin
     if aRaiseExceptions then begin
      raise EPasLLMVulkanMemoryAllocation.Create('Memory is already mapped');
     end else begin
      result:=false;
      exit;
     end;
    end else begin
     fMappedOffset:=0;
     fMappedSize:=BestWantedChunkSize;
     PasLLMVulkanCheckResult(fMemoryManager.fVulkan.MapMemory(fMemoryManager.fDeviceHandle,fMemoryHandle,fMappedOffset,fMappedSize,0,@fMemory));
    end;
   end else begin
    if aRaiseExceptions then begin
     raise EPasLLMVulkanMemoryAllocation.Create('Memory can''t mapped');
    end else begin
     result:=false;
     exit;
    end;
   end;
  finally
   fLock.Release;
  end;

 end;

 fSize:=BestWantedChunkSize;

 result:=true;

end;

// Choose a suitable memory range for the allocation.
function TPasLLMVulkanDeviceMemoryChunk.AllocateMemory(aChunkBlock:PPasLLMVulkanDeviceMemoryChunkBlock;aOffset:PVkDeviceSize;const aSize,aAlignment:TVkDeviceSize;const aAllocationType:TPasLLMVulkanDeviceMemoryAllocationType):boolean;
var Node,OtherNode,LastNode:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
    MemoryChunkBlock:TPasLLMVulkanDeviceMemoryChunkBlock;
    Alignment,MemoryChunkBlockBeginOffset,MemoryChunkBlockEndOffset,PayloadBeginOffset,PayloadEndOffset,
    BufferImageGranularity,BufferImageGranularityInvertedMask,UsedSize:TVkDeviceSize;
    TryAgain:boolean;
begin

 result:=false;

 if assigned(aChunkBlock) then begin
  aChunkBlock^:=nil;
 end;

 if aSize>0 then begin

  // The alignment, at least the type's own, and the mask of a granularity page
  Alignment:=MaxUInt64(fMemoryMinimumAlignment,VulkanDeviceSizeRoundUpToPowerOfTwo(aAlignment));

  BufferImageGranularity:=fBufferImageGranularity;

  BufferImageGranularityInvertedMask:=not (BufferImageGranularity-1);

  fLock.Acquire;

  try

   // Best-fit search
   Node:=fSizeRedBlackTree.fRoot;

   while assigned(Node) do begin
    if aSize<Node.fKey then begin
     if assigned(Node.fLeft) then begin

      // If free block is too big, then go to left
      Node:=Node.fLeft;
      continue;
     end else begin

      // If free block is too big and there is no left children node, then try to find suitable smaller but not too small free blocks
      while assigned(Node) and (Node.fKey>aSize) do begin

       OtherNode:=Node.Predecessor;

       if assigned(OtherNode) and (OtherNode.fKey>=aSize) then begin
        Node:=OtherNode;
       end else begin
        break;
       end;

      end;

      break;

     end;
    end else if aSize>Node.fKey then begin
     if assigned(Node.fRight) then begin

      // If free block is too small, go to right
      Node:=Node.fRight;
      continue;
     end else begin

      // If free block is too small and there is no right children node, then try to find suitable bigger but not too small free blocks
      while assigned(Node) and (Node.fKey<aSize) do begin

       OtherNode:=Node.Successor;

       if assigned(OtherNode) then begin
        Node:=OtherNode;
       end else begin
        break;
       end;

      end;

      break;

     end;
    end else begin

     // Perfect match
     break;
    end;
   end;

   // Move on until a piece fits both the alignment and the buffer-image granularity
   LastNode:=nil;

   repeat

    TryAgain:=false;

    // Check block for if it fits to the desired alignment, otherwise search for a better suitable block
    if Alignment>1 then begin
     while assigned(Node) and (Node.fKey>=aSize) do begin

      MemoryChunkBlock:=Node.fValue;

      if ((MemoryChunkBlock.Offset and (Alignment-1))<>0) and
         (((MemoryChunkBlock.Offset+(Alignment-(MemoryChunkBlock.Offset and (Alignment-1))))+aSize)>(MemoryChunkBlock.Offset+MemoryChunkBlock.Size)) then begin

       // If free block is alignment-technical too small, then try to find with-alignment-technical suitable bigger blocks
       LastNode:=nil;
       Node:=Node.Successor;
      end else begin
       break;
      end;

     end;
    end;

    // Check block for BufferImageGranularity satisfaction
    if ((BufferImageGranularity>1) and
      assigned(Node)) and
      assigned(Node.fValue) then begin

     MemoryChunkBlock:=Node.fValue;

     MemoryChunkBlockBeginOffset:=MemoryChunkBlock.Offset;

     PayloadBeginOffset:=MemoryChunkBlockBeginOffset;

     if (Alignment>1) and ((PayloadBeginOffset and (Alignment-1))<>0) then begin
      inc(PayloadBeginOffset,Alignment-(PayloadBeginOffset and (Alignment-1)));
     end;

     PayloadEndOffset:=PayloadBeginOffset+aSize;

     // No page shared with a used neighbour of unknown kind before it
     OtherNode:=Node.fValue.fOffsetRedBlackTreeNode.Predecessor;

     while (assigned(OtherNode) and
           assigned(OtherNode.fValue)) and
           (OtherNode.fValue.fAllocationType=TPasLLMVulkanDeviceMemoryAllocationType.Free) do begin
      OtherNode:=OtherNode.Value.fOffsetRedBlackTreeNode.Predecessor;
     end;

     if (assigned(OtherNode) and
        assigned(OtherNode.fValue)) and
        ((OtherNode.fValue.fAllocationType<>TPasLLMVulkanDeviceMemoryAllocationType.Free) and
         ((OtherNode.fValue.fAllocationType=TPasLLMVulkanDeviceMemoryAllocationType.Unknown) or
          (aAllocationType=TPasLLMVulkanDeviceMemoryAllocationType.Unknown))) then begin
      if (PayloadBeginOffset and BufferImageGranularityInvertedMask)=((OtherNode.fValue.fOffset+(OtherNode.fValue.fSize-1)) and BufferImageGranularityInvertedMask) then begin
       if LastNode=Node then begin
        LastNode:=nil;
        Node:=Node.Successor;
       end else begin
        LastNode:=Node;

        if Alignment<BufferImageGranularity then begin
         Alignment:=BufferImageGranularity;
        end;
       end;

       TryAgain:=true;
      end;
     end;

     // Nor with one after it
     if not TryAgain then begin

      OtherNode:=Node.fValue.fOffsetRedBlackTreeNode.Successor;

      while (assigned(OtherNode) and
            assigned(OtherNode.fValue)) and
            (OtherNode.fValue.fAllocationType=TPasLLMVulkanDeviceMemoryAllocationType.Free) do begin
       OtherNode:=OtherNode.Value.fOffsetRedBlackTreeNode.Successor;
      end;

      if (assigned(OtherNode) and
         assigned(OtherNode.fValue)) and
         ((OtherNode.fValue.fAllocationType<>TPasLLMVulkanDeviceMemoryAllocationType.Free) and
          ((OtherNode.fValue.fAllocationType=TPasLLMVulkanDeviceMemoryAllocationType.Unknown) or
           (aAllocationType=TPasLLMVulkanDeviceMemoryAllocationType.Unknown))) then begin
       if ((PayloadEndOffset-1) and BufferImageGranularityInvertedMask)=(OtherNode.fValue.fOffset and BufferImageGranularityInvertedMask) then begin
        LastNode:=nil;
        Node:=Node.Successor;
        TryAgain:=true;
       end;
      end;

     end;

    end;

   until not TryAgain;

   // The piece found, cut to the payload
   if assigned(Node) and (Node.fKey>=aSize) then begin

    if assigned(aChunkBlock) then begin

     MemoryChunkBlock:=Node.fValue;

     MemoryChunkBlockBeginOffset:=MemoryChunkBlock.Offset;

     MemoryChunkBlockEndOffset:=MemoryChunkBlockBeginOffset+MemoryChunkBlock.Size;

{$if false}

     // Prefer to allocate from the end of the memory chunk block
     PayloadBeginOffset:=MemoryChunkBlockEndOffset-aSize;

     if (Alignment>1) and ((PayloadBeginOffset and (Alignment-1))<>0) then begin
      dec(PayloadBeginOffset,PayloadBeginOffset and (Alignment-1));

      if PayloadBeginOffset<MemoryChunkBlockBeginOffset then begin
       PayloadBeginOffset:=MemoryChunkBlockBeginOffset; // For just to be sure
      end;
     end;

{$else}

     // Prefer to allocate from the beginning of the memory chunk block
     PayloadBeginOffset:=MemoryChunkBlockBeginOffset;

     if (Alignment>1) and ((PayloadBeginOffset and (Alignment-1))<>0) then begin
      inc(PayloadBeginOffset,Alignment-(PayloadBeginOffset and (Alignment-1)));
     end;

{$ifend}

     PayloadEndOffset:=PayloadBeginOffset+aSize;

     if (PayloadBeginOffset<PayloadEndOffset) and
        (PayloadEndOffset<=MemoryChunkBlockEndOffset) then begin

      // The payload into the piece, the rest before and after it as new free pieces
      MemoryChunkBlock.Update(PayloadBeginOffset,PayloadEndOffset-PayloadBeginOffset,Alignment,aAllocationType);

      aChunkBlock^:=MemoryChunkBlock;

      if MemoryChunkBlockBeginOffset<PayloadBeginOffset then begin
       TPasLLMVulkanDeviceMemoryChunkBlock.Create(self,MemoryChunkBlockBeginOffset,PayloadBeginOffset-MemoryChunkBlockBeginOffset,1,TPasLLMVulkanDeviceMemoryAllocationType.Free);
      end;

      if PayloadEndOffset<MemoryChunkBlockEndOffset then begin
       TPasLLMVulkanDeviceMemoryChunkBlock.Create(self,PayloadEndOffset,MemoryChunkBlockEndOffset-PayloadEndOffset,1,TPasLLMVulkanDeviceMemoryAllocationType.Free);
      end;

      if assigned(aOffset) then begin
       aOffset^:=PayloadBeginOffset;
      end;

      // The chunk's statistics
      UsedSize:=PayloadEndOffset-PayloadBeginOffset;

      if UsedSize>0 then begin

       inc(fUsed,UsedSize);

       inc(fAllocationCount);
       inc(fAllocationBytes,UsedSize);
       fAllocationSizeMin:=Min(fAllocationSizeMin,UsedSize);
       fAllocationSizeMax:=Max(fAllocationSizeMax,UsedSize);

      end;

     end;

    end;

    result:=true;

   end;

  finally
   fLock.Release;
  end;

 end;

end;

function TPasLLMVulkanDeviceMemoryChunk.AllocateMemory(out aChunkBlock:TPasLLMVulkanDeviceMemoryChunkBlock;out aOffset:TVkDeviceSize;const aSize,aAlignment:TVkDeviceSize;const aAllocationType:TPasLLMVulkanDeviceMemoryAllocationType):boolean;
begin
 result:=AllocateMemory(@aChunkBlock,@aOffset,aSize,aAlignment,aAllocationType);
end;

// Return the allocation to its containing memory chunk.
function TPasLLMVulkanDeviceMemoryChunk.FreeMemory(const aOffset:TVkDeviceSize):boolean;
var Node,OtherNode:TPasLLMVulkanDeviceMemoryChunkBlockRedBlackTreeNode;
    MemoryChunkBlock,OtherMemoryChunkBlock:TPasLLMVulkanDeviceMemoryChunkBlock;
    TempOffset,TempSize:TVkDeviceSize;
begin

 result:=false;

 fLock.Acquire;

 try

  Node:=fOffsetRedBlackTree.Find(aOffset);

  if assigned(Node) then begin

   MemoryChunkBlock:=Node.fValue;

   if MemoryChunkBlock.fAllocationType<>TPasLLMVulkanDeviceMemoryAllocationType.Free then begin

    // The chunk's statistics
    dec(fUsed,MemoryChunkBlock.fSize);
    dec(fAllocationBytes,MemoryChunkBlock.Size);
    dec(fAllocationCount);

    // Freeing including coalescing free blocks
    while assigned(Node) do begin

     // Coalescing previous free block with current block
     OtherNode:=MemoryChunkBlock.fOffsetRedBlackTreeNode.Predecessor;

     if assigned(OtherNode) and (OtherNode.fValue.fAllocationType=TPasLLMVulkanDeviceMemoryAllocationType.Free) then begin
      OtherMemoryChunkBlock:=OtherNode.fValue;
      TempOffset:=OtherMemoryChunkBlock.fOffset;
      TempSize:=(MemoryChunkBlock.fOffset+MemoryChunkBlock.fSize)-TempOffset;
      MemoryChunkBlock.Free;
      OtherMemoryChunkBlock.Update(TempOffset,TempSize,1,TPasLLMVulkanDeviceMemoryAllocationType.Free);
      MemoryChunkBlock:=OtherMemoryChunkBlock;
      Node:=OtherNode;
      continue;
     end;

     // Coalescing current block with next free block
     OtherNode:=MemoryChunkBlock.fOffsetRedBlackTreeNode.Successor;

     if assigned(OtherNode) and (OtherNode.fValue.fAllocationType=TPasLLMVulkanDeviceMemoryAllocationType.Free) then begin
      OtherMemoryChunkBlock:=OtherNode.fValue;
      TempOffset:=MemoryChunkBlock.fOffset;
      TempSize:=(OtherMemoryChunkBlock.fOffset+OtherMemoryChunkBlock.fSize)-TempOffset;
      OtherMemoryChunkBlock.Free;
      MemoryChunkBlock.Update(TempOffset,TempSize,1,TPasLLMVulkanDeviceMemoryAllocationType.Free);
      continue;
     end;

     if MemoryChunkBlock.fAllocationType<>TPasLLMVulkanDeviceMemoryAllocationType.Free then begin

      // Mark block as free
      MemoryChunkBlock.Update(MemoryChunkBlock.fOffset,MemoryChunkBlock.fSize,1,TPasLLMVulkanDeviceMemoryAllocationType.Free);
     end;

     break;

    end;

    result:=true;

   end;

  end;

 finally
  fLock.Release;
 end;

end;

// Map the device allocation for host access.
function TPasLLMVulkanDeviceMemoryChunk.MapMemory(const aOffset:TVkDeviceSize=0;const aSize:TVkDeviceSize=TVkDeviceSize(VK_WHOLE_SIZE)):PVkVoid;
var NonCoherentAtomSize,EndOffset:TVkDeviceSize;
begin

 result:=nil;

 if TPasLLMVulkanDeviceMemoryChunkFlag.PersistentMapped in fMemoryChunkFlags then begin
  if (fMemoryPropertyFlags and TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))<>0 then begin
   if assigned(fMemory) then begin
    result:=pointer(TPasLLMPtrUInt(TPasLLMPtrUInt(fMemory)+TPasLLMPtrUInt(aOffset)));
   end else begin
    raise EPasLLMVulkanMemoryAllocation.Create('Persistent mapped memory is not mapped?');
   end;
  end else begin
   raise EPasLLMVulkanMemoryAllocation.Create('Memory can''t mapped');
  end;
 end else begin

  fLock.Acquire;

  try
   if (fMemoryPropertyFlags and TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))<>0 then begin
    if assigned(fMemory) then begin
     raise EPasLLMVulkanMemoryAllocation.Create('Memory is already mapped');
    end else begin

     if aOffset<fSize then begin

      // The range widened to whole atoms, but kept within the chunk
      NonCoherentAtomSize:=fMemoryManager.fLimits.nonCoherentAtomSize;
      fMappedOffset:=VulkanDeviceSizeAlignDown(aOffset,NonCoherentAtomSize);

      if (aSize=TVkDeviceSize(VK_WHOLE_SIZE)) or (aSize>(fSize-aOffset)) then begin
       EndOffset:=fSize;
      end else begin

       EndOffset:=aOffset+aSize;

       if EndOffset<fSize then begin

        EndOffset:=VulkanDeviceSizeAlignUp(EndOffset,NonCoherentAtomSize);

        // Rounding up to the atom size can reach past the end of the chunk, because the chunk's own size
        // follows the allocation's alignment and not the atom size - which is the everyday case for a
        // small buffer. Mapping past the end is invalid, so it is clamped back.
        if EndOffset>fSize then begin
         EndOffset:=fSize;
        end;

       end else begin
        EndOffset:=fSize;
       end;

      end;

      // Mapped, the pointer moved on to the offset asked for
      fMappedSize:=EndOffset-fMappedOffset;
      PasLLMVulkanCheckResult(fMemoryManager.fVulkan.MapMemory(fMemoryManager.fDeviceHandle,fMemoryHandle,fMappedOffset,fMappedSize,0,@fMemory));
      result:=fMemory;
      inc(TPasLLMPtrInt(result),TPasLLMPtrInt(aOffset)-TPasLLMPtrInt(fMappedOffset));

     end else begin
      raise EPasLLMVulkanMemoryAllocation.Create('Mapped memory offset is out of range');
     end;

    end;
   end else begin
    raise EPasLLMVulkanMemoryAllocation.Create('Memory can''t mapped');
   end;
  finally
   fLock.Release;
  end;

 end;

end;

// Release the host mapping for the allocation.
procedure TPasLLMVulkanDeviceMemoryChunk.UnmapMemory;
begin

 if TPasLLMVulkanDeviceMemoryChunkFlag.PersistentMapped in fMemoryChunkFlags then begin
  if assigned(fMemory) then begin

   // Do nothing in this case
  end else begin
   raise EPasLLMVulkanMemoryAllocation.Create('Persistent mapped memory is not mapped?');
  end;
 end else begin

  fLock.Acquire;

  try
   if (fMemoryPropertyFlags and TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))<>0 then begin
    if assigned(fMemory) then begin
     fMemoryManager.fVulkan.UnmapMemory(fMemoryManager.fDeviceHandle,fMemoryHandle);
     fMemory:=nil;
    end else begin
     raise EPasLLMVulkanMemoryAllocation.Create('Non-mapped memory can''t unmapped');
    end;
   end;
  finally
   fLock.Release;
  end;

 end;

end;

// Align the mapped range to the device's non-coherent atom size.
procedure TPasLLMVulkanDeviceMemoryChunk.AdjustMappedMemoryRange(var aMappedMemoryRange:TVkMappedMemoryRange);
var NonCoherentAtomSize,
    Offset,Size,
    EndOffset,NewOffset,NewEndOffset,
    MappedEndOffset:TVkDeviceSize;
begin

 if fMemoryMustBeAwareOfNonCoherentAtomSize then begin

  NonCoherentAtomSize:=fMemoryManager.fLimits.nonCoherentAtomSize;
  Offset:=aMappedMemoryRange.offset;
  Size:=aMappedMemoryRange.size;
  MappedEndOffset:=fMappedOffset+fMappedSize;
  Assert((Offset>=fMappedOffset) and (Offset<=MappedEndOffset));

  // Start and end widened to whole atoms, but kept within the mapping
  NewOffset:=VulkanDeviceSizeAlignDown(Offset,NonCoherentAtomSize);

  if Size=TVkDeviceSize(VK_WHOLE_SIZE) then begin
   EndOffset:=MappedEndOffset;
  end else begin
   if Size>(MappedEndOffset-Offset) then begin
    EndOffset:=MappedEndOffset;
   end else begin
    EndOffset:=Offset+Size;
   end;
  end;

  if EndOffset>=fSize then begin
   NewEndOffset:=fSize;
  end else begin
   NewEndOffset:=VulkanDeviceSizeAlignUp(EndOffset,NonCoherentAtomSize);

   if NewEndOffset>MappedEndOffset then begin
    NewEndOffset:=MappedEndOffset;
   end;
  end;

  if NewOffset<fMappedOffset then begin
   NewOffset:=fMappedOffset;
  end;

  // The size gets a variable of its own before the record is written: FPC 3.3.1 up to revision f731b72110 (August
  // 2026) turned the clamp "if NewEndOffset<NewOffset then NewEndOffset:=NewOffset" at -O3 into a conditional move into
  // a register which the store into the record then reused for the address of the record, so the size became that
  // address; later trunk compiles it right
  if NewEndOffset>NewOffset then begin
   Size:=NewEndOffset-NewOffset;
  end else begin
   Size:=0;
  end;

  aMappedMemoryRange.offset:=NewOffset;
  aMappedMemoryRange.size:=Size;

 end;

end;

// Make CPU writes to mapped device memory visible.
procedure TPasLLMVulkanDeviceMemoryChunk.FlushMappedMemory;
var MappedMemoryRange:TVkMappedMemoryRange;
begin

 fLock.Acquire;

 try
  if assigned(fMemory) then begin
   FillChar(MappedMemoryRange,SizeOf(TVkMappedMemoryRange),#0);
   MappedMemoryRange.sType:=VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
   MappedMemoryRange.pNext:=nil;
   MappedMemoryRange.memory:=fMemoryHandle;
   MappedMemoryRange.offset:=fMappedOffset;
   MappedMemoryRange.size:=fMappedSize;
   AdjustMappedMemoryRange(MappedMemoryRange);
   PasLLMVulkanCheckResult(fMemoryManager.fVulkan.FlushMappedMemoryRanges(fMemoryManager.fDeviceHandle,1,@MappedMemoryRange));
  end else begin
   raise EPasLLMVulkanMemoryAllocation.Create('Non-mapped memory can''t be flushed');
  end;
 finally
  fLock.Release;
 end;

end;

// Flush the requested portion of mapped memory.
procedure TPasLLMVulkanDeviceMemoryChunk.FlushMappedMemoryRange(const aBase:pointer;const aSize:TVkDeviceSize);
var MappedMemoryRange:TVkMappedMemoryRange;
    Offset,Size:TVkDeviceSize;
begin

 fLock.Acquire;

 try

  if assigned(fMemory) then begin

   Offset:=fMappedOffset+TVkDeviceSize(TPasLLMPtrUInt(aBase)-TPasLLMPtrUInt(fMemory));

   if aSize=TVkDeviceSize(VK_WHOLE_SIZE) then begin
    Size:=TPasLLMUInt64(MaxInt64(0,TPasLLMInt64((fMappedOffset+fMappedSize)-Offset)));
   end else begin
    Size:=MinUInt64(aSize,TPasLLMUInt64(MaxInt64(0,TPasLLMInt64((fMappedOffset+fMappedSize)-Offset))));
   end;

   FillChar(MappedMemoryRange,SizeOf(TVkMappedMemoryRange),#0);
   MappedMemoryRange.sType:=VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
   MappedMemoryRange.pNext:=nil;
   MappedMemoryRange.memory:=fMemoryHandle;
   MappedMemoryRange.offset:=Offset;
   MappedMemoryRange.size:=Size;
   AdjustMappedMemoryRange(MappedMemoryRange);
   PasLLMVulkanCheckResult(fMemoryManager.fVulkan.FlushMappedMemoryRanges(fMemoryManager.fDeviceHandle,1,@MappedMemoryRange));

  end else begin
   raise EPasLLMVulkanMemoryAllocation.Create('Non-mapped memory can''t be flushed');
  end;

 finally
  fLock.Release;
 end;

end;

// Refresh the host view of mapped device memory.
procedure TPasLLMVulkanDeviceMemoryChunk.InvalidateMappedMemory;
var MappedMemoryRange:TVkMappedMemoryRange;
begin

 fLock.Acquire;

 try
  if assigned(fMemory) then begin
   FillChar(MappedMemoryRange,SizeOf(TVkMappedMemoryRange),#0);
   MappedMemoryRange.sType:=VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
   MappedMemoryRange.pNext:=nil;
   MappedMemoryRange.memory:=fMemoryHandle;
   MappedMemoryRange.offset:=fMappedOffset;
   MappedMemoryRange.size:=fMappedSize;
   AdjustMappedMemoryRange(MappedMemoryRange);
   PasLLMVulkanCheckResult(fMemoryManager.fVulkan.InvalidateMappedMemoryRanges(fMemoryManager.fDeviceHandle,1,@MappedMemoryRange));
  end else begin
   raise EPasLLMVulkanMemoryAllocation.Create('Non-mapped memory can''t be invalidated');
  end;
 finally
  fLock.Release;
 end;

end;

// Invalidate the requested portion of mapped memory.
procedure TPasLLMVulkanDeviceMemoryChunk.InvalidateMappedMemoryRange(const aBase:pointer;const aSize:TVkDeviceSize);
var MappedMemoryRange:TVkMappedMemoryRange;
    Offset,Size:TVkDeviceSize;
begin

 fLock.Acquire;

 try

  if assigned(fMemory) then begin

   Offset:=fMappedOffset+TVkDeviceSize(TPasLLMPtrUInt(aBase)-TPasLLMPtrUInt(fMemory));

   if aSize=TVkDeviceSize(VK_WHOLE_SIZE) then begin
    Size:=TPasLLMUInt64(MaxInt64(0,TPasLLMInt64((fMappedOffset+fMappedSize)-Offset)));
   end else begin
    Size:=MinUInt64(aSize,TPasLLMUInt64(MaxInt64(0,TPasLLMInt64((fMappedOffset+fMappedSize)-Offset))));
   end;

   FillChar(MappedMemoryRange,SizeOf(TVkMappedMemoryRange),#0);
   MappedMemoryRange.sType:=VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
   MappedMemoryRange.pNext:=nil;
   MappedMemoryRange.memory:=fMemoryHandle;
   MappedMemoryRange.offset:=Offset;
   MappedMemoryRange.size:=Size;
   AdjustMappedMemoryRange(MappedMemoryRange);
   PasLLMVulkanCheckResult(fMemoryManager.fVulkan.InvalidateMappedMemoryRanges(fMemoryManager.fDeviceHandle,1,@MappedMemoryRange));

  end else begin
   raise EPasLLMVulkanMemoryAllocation.Create('Non-mapped memory can''t be invalidated');
  end;

 finally
  fLock.Release;
 end;

end;

{ TPasLLMVulkanDeviceMemoryBlock }

// Associate the resource allocation with its chunk and subrange.
constructor TPasLLMVulkanDeviceMemoryBlock.Create(const aMemoryManager:TPasLLMVulkanDeviceMemoryManager;
                                                  const aMemoryChunk:TPasLLMVulkanDeviceMemoryChunk;
                                                  const aMemoryChunkBlock:TPasLLMVulkanDeviceMemoryChunkBlock;
                                                  const aOffset:TVkDeviceSize;
                                                  const aSize:TVkDeviceSize;
                                                  const aName:TPasLLMRawByteString);
begin

 inherited Create;

 fAssociatedObject:=nil;

 fMemoryManager:=aMemoryManager;

 fMemoryChunk:=aMemoryChunk;

 fMemoryChunkBlock:=aMemoryChunkBlock;

 if assigned(fMemoryChunkBlock) then begin
  fMemoryChunkBlock.fMemoryBlock:=self;
 end;

 fOffset:=aOffset;

 fSize:=aSize;

 // At the end of the manager's list of blocks, and counted
 if assigned(fMemoryManager.fLastMemoryBlock) then begin
  fMemoryManager.fLastMemoryBlock.fNextMemoryBlock:=self;
  fPreviousMemoryBlock:=fMemoryManager.fLastMemoryBlock;
 end else begin
  fMemoryManager.fFirstMemoryBlock:=self;
  fPreviousMemoryBlock:=nil;
 end;

 fMemoryManager.fLastMemoryBlock:=self;
 fNextMemoryBlock:=nil;
 inc(fMemoryManager.fCountBlocks);

 if fMemoryManager.fCountBlocks>fMemoryManager.fPeakBlocks then begin
  fMemoryManager.fPeakBlocks:=fMemoryManager.fCountBlocks;
 end;

 fName:=aName;

 if length(fName)=0 then begin
  fName:=aName;
 end;

 fInUse:=true;

end;

// Return the allocation to its manager and unlink the block.
destructor TPasLLMVulkanDeviceMemoryBlock.Destroy;
begin

 if fInUse then begin
  try
   fMemoryManager.FreeMemoryBlock(self,false);
  finally
   fInUse:=false;
  end;
 end;

 // Out of the manager's list of blocks
 if assigned(fPreviousMemoryBlock) then begin
  fPreviousMemoryBlock.fNextMemoryBlock:=fNextMemoryBlock;
 end else if fMemoryManager.fFirstMemoryBlock=self then begin
  fMemoryManager.fFirstMemoryBlock:=fNextMemoryBlock;
 end;

 if assigned(fNextMemoryBlock) then begin
  fNextMemoryBlock.fPreviousMemoryBlock:=fPreviousMemoryBlock;
 end else if fMemoryManager.fLastMemoryBlock=self then begin
  fMemoryManager.fLastMemoryBlock:=fPreviousMemoryBlock;
 end;

 dec(fMemoryManager.fCountBlocks);

 // Chunk and piece let go of
 fMemoryChunk:=nil;

 if assigned(fMemoryChunkBlock) then begin
  fMemoryChunkBlock.fMemoryBlock:=nil;
  fMemoryChunkBlock:=nil;
 end;

 fName:='';
 inherited Destroy;

end;

function TPasLLMVulkanDeviceMemoryBlock.MapMemory(const aOffset:TVkDeviceSize=0;const aSize:TVkDeviceSize=TVkDeviceSize(VK_WHOLE_SIZE)):PVkVoid;
var Offset,Size:TVkDeviceSize;
begin
 Offset:=fOffset+aOffset;
 if aSize=TVkDeviceSize(VK_WHOLE_SIZE) then begin
  Size:=Int64(MaxInt64(0,TPasLLMInt64((fOffset+fSize)-Offset)));
 end else begin
  Size:=MinUInt64(aSize,TPasLLMUInt64(MaxInt64(0,TPasLLMInt64((fOffset+fSize)-Offset))));
 end;
 result:=fMemoryChunk.MapMemory(Offset,Size);
end;

procedure TPasLLMVulkanDeviceMemoryBlock.UnmapMemory;
begin
 fMemoryChunk.UnmapMemory;
end;

procedure TPasLLMVulkanDeviceMemoryBlock.FlushMappedMemory;
begin
 fMemoryChunk.FlushMappedMemory;
end;

procedure TPasLLMVulkanDeviceMemoryBlock.FlushMappedMemoryRange(const aBase:pointer;const aSize:TVkDeviceSize);
begin
 fMemoryChunk.FlushMappedMemoryRange(aBase,aSize);
end;

procedure TPasLLMVulkanDeviceMemoryBlock.InvalidateMappedMemory;
begin
 fMemoryChunk.InvalidateMappedMemory;
end;

procedure TPasLLMVulkanDeviceMemoryBlock.InvalidateMappedMemoryRange(const aBase:pointer;const aSize:TVkDeviceSize);
begin
 fMemoryChunk.InvalidateMappedMemoryRange(aBase,aSize);
end;

// Fill the selected memory range with the supplied value.
function TPasLLMVulkanDeviceMemoryBlock.Fill(const aData:PVkVoid;const aSize:TVkDeviceSize):TVkDeviceSize;
var Memory:PVkVoid;
begin

 if aSize<=0 then begin
  result:=0;
 end else if aSize>fSize then begin
  result:=fSize;
 end else begin
  result:=aSize;
 end;

 Memory:=MapMemory;

 try
  Move(aData^,Memory^,result);
 finally
  UnmapMemory;
 end;

end;

procedure TPasLLMVulkanDeviceMemoryBlock.FreeMemory;
begin
 if assigned(self) then begin
  if not fMemoryManager.FreeMemoryBlock(self) then begin
   Free;
  end;
 end;
end;

class procedure TPasLLMVulkanDeviceMemoryBlock.FreeMemoryAndNil(var aMemoryBlock:TPasLLMVulkanDeviceMemoryBlock);
begin
 if assigned(aMemoryBlock) then begin
  try
   if not aMemoryBlock.MemoryManager.FreeMemoryBlock(aMemoryBlock) then begin
    try
     aMemoryBlock.fInUse:=false;
    finally
     aMemoryBlock.Free;
    end;
   end;
  finally
   aMemoryBlock:=nil;
  end;
 end;
end;

{ TPasLLMVulkanDeviceMemoryManager }

// Store the device limits and prepare allocation lists for its memory types.
constructor TPasLLMVulkanDeviceMemoryManager.Create(const aVulkan:TVulkan;
                                                    const aDeviceHandle:TVkDevice;
                                                    const aMemoryProperties:TVkPhysicalDeviceMemoryProperties;
                                                    const aLimits:TVkPhysicalDeviceLimits;
                                                    const aDedicatedAllocation:boolean);
begin

 inherited Create;

 fVulkan:=aVulkan;
 fDeviceHandle:=aDeviceHandle;
 fMemoryProperties:=aMemoryProperties;
 fLimits:=aLimits;

 fLock:=TPasMPCriticalSection.Create;

 FillChar(fMemoryChunkList,SizeOf(TPasLLMVulkanDeviceMemoryChunkList),#0);

 fFirstMemoryBlock:=nil;
 fLastMemoryBlock:=nil;

 // Only where the framework says that it asked for it: a command which the driver happens to have
 // loaded may not be called where the extension behind it was not switched on
 fDedicatedAllocationSupport:=TDedicatedAllocationSupport.None;

 if aDedicatedAllocation and assigned(fVulkan) then begin
  if assigned(fVulkan.Commands.GetBufferMemoryRequirements2) then begin
   fDedicatedAllocationSupport:=TDedicatedAllocationSupport.Core;
  end else if assigned(fVulkan.Commands.GetBufferMemoryRequirements2KHR) then begin
   fDedicatedAllocationSupport:=TDedicatedAllocationSupport.KHR;
  end;
 end;

 fTryToUseNewChunksWithLessCosts:=true;

 fCountAllocations:=0;
 fPeakAllocations:=0;
 fCountBlocks:=0;
 fPeakBlocks:=0;

end;

// Release outstanding blocks and memory chunks before destroying the manager lock.
destructor TPasLLMVulkanDeviceMemoryManager.Destroy;
begin

 // Every block and every chunk freed
 while assigned(fFirstMemoryBlock) do begin
  try
   fFirstMemoryBlock.fInUse:=false;
  finally
   fFirstMemoryBlock.Free;
  end;
 end;

 // Release the remaining memory chunks.
 while assigned(fMemoryChunkList.First) do begin
  fMemoryChunkList.First.Free;
 end;

 fLock.Free;
 inherited Destroy;

end;

function TPasLLMVulkanDeviceMemoryManager.GetBufferMemoryRequirements(const aBufferHandle:TVkBuffer;
                                                                      out aRequiresDedicatedAllocation:boolean;
                                                                      out aPrefersDedicatedAllocation:boolean):TVkMemoryRequirements;
var BufferMemoryRequirementsInfo2KHR:TVkBufferMemoryRequirementsInfo2KHR;
    MemoryRequirements2KHR:TVkMemoryRequirements2KHR;
    MemoryDedicatedRequirementsKHR:TVkMemoryDedicatedRequirementsKHR;
begin

 case fDedicatedAllocationSupport of

  TDedicatedAllocationSupport.KHR,
  TDedicatedAllocationSupport.Core:begin

   // The query, the driver's dedicated-allocation answer chained to its result
   FillChar(BufferMemoryRequirementsInfo2KHR,SizeOf(TVkBufferMemoryRequirementsInfo2KHR),#0);
   BufferMemoryRequirementsInfo2KHR.sType:=VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2_KHR;
   BufferMemoryRequirementsInfo2KHR.Buffer:=aBufferHandle;

   FillChar(MemoryDedicatedRequirementsKHR,SizeOf(TVkMemoryDedicatedRequirementsKHR),#0);
   MemoryDedicatedRequirementsKHR.sType:=VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS_KHR;

   FillChar(MemoryRequirements2KHR,SizeOf(TVkMemoryRequirements2KHR),#0);
   MemoryRequirements2KHR.sType:=VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2_KHR;
   MemoryRequirements2KHR.pNext:=@MemoryDedicatedRequirementsKHR;

   if fDedicatedAllocationSupport=TDedicatedAllocationSupport.KHR then begin
    fVulkan.GetBufferMemoryRequirements2KHR(fDeviceHandle,
                                            pointer(@BufferMemoryRequirementsInfo2KHR),
                                            pointer(@MemoryRequirements2KHR));
   end else begin
    fVulkan.GetBufferMemoryRequirements2(fDeviceHandle,
                                         pointer(@BufferMemoryRequirementsInfo2KHR),
                                         pointer(@MemoryRequirements2KHR));
   end;

   // The requirements and the driver's wish
   result:=MemoryRequirements2KHR.memoryRequirements;

   aRequiresDedicatedAllocation:=MemoryDedicatedRequirementsKHR.requiresDedicatedAllocation<>VK_FALSE;

   aPrefersDedicatedAllocation:=MemoryDedicatedRequirementsKHR.prefersDedicatedAllocation<>VK_FALSE;

  end;
  else {TDedicatedAllocationSupport.None:}begin

   fVulkan.GetBufferMemoryRequirements(fDeviceHandle,aBufferHandle,@result);

   aRequiresDedicatedAllocation:=false;

   aPrefersDedicatedAllocation:=false;

  end;

 end;

end;

// Determine whether the resource calls for a dedicated allocation.
function TPasLLMVulkanDeviceMemoryManager.WouldUseDedicatedAllocation(const aMemoryBlockFlags:TPasLLMVulkanDeviceMemoryBlockFlags;
                                                                      const aMemoryBlockSize:TVkDeviceSize;
                                                                      const aMemoryAllocationType:TPasLLMVulkanDeviceMemoryAllocationType;
                                                                      const aHasDedicatedAllocationData:boolean):boolean;
begin

 result:=((aHasDedicatedAllocationData and
         ((TPasLLMVulkanDeviceMemoryBlockFlag.DedicatedAllocation in aMemoryBlockFlags) or
          (
           (

            // A preference - the driver's hint, or the caller's - counts only from a size on where a device
            // memory object of its own is worth having. Followed unconditionally, a two hundred byte scratch
            // buffer gets one, and the allocation count runs dry (see the constant).
            ((TPasLLMVulkanDeviceMemoryBlockFlag.PreferDedicatedAllocation in aMemoryBlockFlags) and
             (aMemoryBlockSize>=PasLLMVulkanDeviceMemoryMinimumPreferredDedicatedAllocationSize)) or

            // Heuristics: Allocate dedicated memory if requested size if greater than half of preferred block size.
            (aMemoryBlockSize>=(PasLLMVulkanDeviceMemoryDefaultLargeHeapChunkSize shr 1))
           ) and

           // Protection against creating each allocation as dedicated when we reach or exceed heap size/budget,
           // which can quickly deplete maxMemoryAllocationCount: Don't prefer dedicated allocations when above
           // 3/4 of the maximum allocation count.
           (TPasLLMUInt64(fCountAllocations)<=((TPasLLMUInt64(fLimits.maxMemoryAllocationCount)*3) shr 2))
          )
         )) and
         (fDedicatedAllocationSupport<>TDedicatedAllocationSupport.None)) and
         (aMemoryAllocationType=TPasLLMVulkanDeviceMemoryAllocationType.Buffer);

end;

// Select a memory type and reserve a block for the resource.
function TPasLLMVulkanDeviceMemoryManager.AllocateMemoryBlock(const aMemoryBlockFlags:TPasLLMVulkanDeviceMemoryBlockFlags;
                                                              const aMemoryBlockSize:TVkDeviceSize;
                                                              const aMemoryBlockAlignment:TVkDeviceSize;
                                                              const aMemoryTypeBits:TPasLLMUInt32;
                                                              const aMemoryRequiredPropertyFlags:TVkMemoryPropertyFlags;
                                                              const aMemoryPreferredPropertyFlags:TVkMemoryPropertyFlags;
                                                              const aMemoryAvoidPropertyFlags:TVkMemoryPropertyFlags;
                                                              const aMemoryPreferredNotPropertyFlags:TVkMemoryPropertyFlags;
                                                              const aMemoryRequiredHeapFlags:TVkMemoryHeapFlags;
                                                              const aMemoryPreferredHeapFlags:TVkMemoryHeapFlags;
                                                              const aMemoryAvoidHeapFlags:TVkMemoryHeapFlags;
                                                              const aMemoryPreferredNotHeapFlags:TVkMemoryHeapFlags;
                                                              const aMemoryAllocationType:TPasLLMVulkanDeviceMemoryAllocationType;
                                                              const aMemoryDedicatedAllocationDataHandle:pointer;
                                                              const aName:TPasLLMRawByteString):TPasLLMVulkanDeviceMemoryBlock;
var CurrentCost,BestCost:TPasLLMUInt32;
    MemoryChunk,BestMemoryChunk:TPasLLMVulkanDeviceMemoryChunk;
    MemoryChunkBlock:TPasLLMVulkanDeviceMemoryChunkBlock;
    Offset,Alignment:TVkDeviceSize;
    MemoryChunkFlags:TPasLLMVulkanDeviceMemoryChunkFlags;
    MemoryDedicatedAllocateInfoKHR:TVkMemoryDedicatedAllocateInfoKHR;
    MemoryDedicatedAllocateInfoKHRPointer:pointer;
begin

 result:=nil;

 if aMemoryBlockSize=0 then begin
  raise EPasLLMVulkanMemoryAllocation.Create('Can''t allocate zero-sized memory block');
 end;

 // The chunk flags from the block flags, a dedicated allocation where it pays
 MemoryChunkFlags:=[];

 if TPasLLMVulkanDeviceMemoryBlockFlag.PersistentMapped in aMemoryBlockFlags then begin
  Include(MemoryChunkFlags,TPasLLMVulkanDeviceMemoryChunkFlag.PersistentMapped);
 end;

 if TPasLLMVulkanDeviceMemoryBlockFlag.PersistentMappedIfPossibe in aMemoryBlockFlags then begin
  Include(MemoryChunkFlags,TPasLLMVulkanDeviceMemoryChunkFlag.PersistentMappedIfPossibe);
 end;

 if TPasLLMVulkanDeviceMemoryBlockFlag.OwnSingleMemoryChunk in aMemoryBlockFlags then begin
  Include(MemoryChunkFlags,TPasLLMVulkanDeviceMemoryChunkFlag.OwnSingleMemoryChunk);
 end;

 if WouldUseDedicatedAllocation(aMemoryBlockFlags,
                                aMemoryBlockSize,
                                aMemoryAllocationType,
                                assigned(aMemoryDedicatedAllocationDataHandle)) then begin
  MemoryChunkFlags:=MemoryChunkFlags+[TPasLLMVulkanDeviceMemoryChunkFlag.OwnSingleMemoryChunk,
                                      TPasLLMVulkanDeviceMemoryChunkFlag.DedicatedAllocation];
 end else begin
  Exclude(MemoryChunkFlags,TPasLLMVulkanDeviceMemoryChunkFlag.DedicatedAllocation);
 end;

 // A chunk of its own, or a piece of a shared one
 if TPasLLMVulkanDeviceMemoryChunkFlag.OwnSingleMemoryChunk in MemoryChunkFlags then begin

  // New allocated device memory blocks are always perfectly aligned already, so set Alignment here to 1
  Alignment:=1;

  // What the memory object is dedicated to, if it is: always a buffer, see WouldUseDedicatedAllocation
  if TPasLLMVulkanDeviceMemoryChunkFlag.DedicatedAllocation in MemoryChunkFlags then begin
   MemoryDedicatedAllocateInfoKHR.sType:=VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO_KHR;
   MemoryDedicatedAllocateInfoKHR.pNext:=nil;
   MemoryDedicatedAllocateInfoKHR.image:=VK_NULL_HANDLE;
   MemoryDedicatedAllocateInfoKHR.buffer:=PVkBuffer(aMemoryDedicatedAllocationDataHandle)^;
   MemoryDedicatedAllocateInfoKHRPointer:=@MemoryDedicatedAllocateInfoKHR;
  end else begin
   MemoryDedicatedAllocateInfoKHRPointer:=nil;
  end;

  fLock.Acquire;

  try

   // Allocate a block inside a new chunk
   MemoryChunk:=TPasLLMVulkanDeviceMemoryChunk.Create(self,
                                                      MemoryChunkFlags,
                                                      aMemoryBlockSize,
                                                      false,
                                                      aMemoryTypeBits,
                                                      aMemoryRequiredPropertyFlags,
                                                      aMemoryPreferredPropertyFlags,
                                                      aMemoryAvoidPropertyFlags,
                                                      aMemoryPreferredNotPropertyFlags,
                                                      aMemoryRequiredHeapFlags,
                                                      aMemoryPreferredHeapFlags,
                                                      aMemoryAvoidHeapFlags,
                                                      aMemoryPreferredNotHeapFlags,
                                                      @fMemoryChunkList,
                                                      MemoryDedicatedAllocateInfoKHRPointer);

   if MemoryChunk.AllocateMemory(MemoryChunkBlock,Offset,aMemoryBlockSize,Alignment,aMemoryAllocationType) then begin
    result:=TPasLLMVulkanDeviceMemoryBlock.Create(self,MemoryChunk,MemoryChunkBlock,Offset,aMemoryBlockSize,aName);
   end;

  finally
   fLock.Release;
  end;

 end else begin

  // The alignment rounded up to a power of two
  Alignment:=aMemoryBlockAlignment-1;
  Alignment:=Alignment or (Alignment shr 1);
  Alignment:=Alignment or (Alignment shr 2);
  Alignment:=Alignment or (Alignment shr 4);
  Alignment:=Alignment or (Alignment shr 8);
  Alignment:=Alignment or (Alignment shr 16);
  Alignment:=(Alignment or (Alignment shr 32))+1;

  fLock.Acquire;

  try

   // Try first to find the best already existent overall suitable memory chunk
   if assigned(fMemoryChunkList.First) then begin

    BestCost:=High(TPasLLMUInt32);

    BestMemoryChunk:=nil;

    MemoryChunk:=fMemoryChunkList.First;

    while assigned(MemoryChunk) do begin

     // A shared chunk of a fitting type with enough room left
     if ((((((((aMemoryTypeBits and MemoryChunk.fMemoryTypeBits)<>0) and
        ((aMemoryRequiredPropertyFlags=0) or ((MemoryChunk.fMemoryPropertyFlags and aMemoryRequiredPropertyFlags)=aMemoryRequiredPropertyFlags))) and
        ((aMemoryAvoidPropertyFlags=0) or ((MemoryChunk.fMemoryPropertyFlags and aMemoryAvoidPropertyFlags)=0))) and
        ((aMemoryRequiredHeapFlags=0) or ((MemoryChunk.fMemoryHeapFlags and aMemoryRequiredHeapFlags)=aMemoryRequiredHeapFlags))) and
        ((aMemoryAvoidHeapFlags=0) or ((MemoryChunk.fMemoryHeapFlags and aMemoryAvoidHeapFlags)=0))) and
        ((MemoryChunk.fSize-MemoryChunk.fUsed)>=aMemoryBlockSize)) and

        ((not (TPasLLMVulkanDeviceMemoryChunkFlag.PersistentMapped in MemoryChunkFlags)) or
         (TPasLLMVulkanDeviceMemoryChunkFlag.PersistentMapped in MemoryChunk.fMemoryChunkFlags))) and

//      ((MemoryChunk.fMemoryChunkFlags*[TPasLLMVulkanDeviceMemoryChunkFlag.PersistentMapped,TPasLLMVulkanDeviceMemoryChunkFlag.BufferDeviceAddress])=(MemoryChunkFlags*[TPasLLMVulkanDeviceMemoryChunkFlag.PersistentMapped,TPasLLMVulkanDeviceMemoryChunkFlag.BufferDeviceAddress])) and
        (not (TPasLLMVulkanDeviceMemoryChunkFlag.OwnSingleMemoryChunk in MemoryChunk.fMemoryChunkFlags)) then begin

      // Its cost, the wishes it misses
      CurrentCost:=(((TPasMPMath.PopulationCount(aMemoryPreferredPropertyFlags and (not MemoryChunk.fMemoryPropertyFlags))+
                   TPasMPMath.PopulationCount(MemoryChunk.fMemoryPropertyFlags and aMemoryPreferredNotPropertyFlags))+
                   TPasMPMath.PopulationCount(aMemoryPreferredHeapFlags and (not MemoryChunk.fMemoryHeapFlags)))+
                   TPasMPMath.PopulationCount(MemoryChunk.fMemoryHeapFlags and aMemoryPreferredNotHeapFlags))+
                   TPasMPMath.PopulationCount((ord((TPasLLMVulkanDeviceMemoryChunkFlag.PersistentMappedIfPossibe in MemoryChunkFlags) or (TPasLLMVulkanDeviceMemoryChunkFlag.PersistentMapped in MemoryChunkFlags)) and 1) and (not (ord(TPasLLMVulkanDeviceMemoryChunkFlag.PersistentMapped in MemoryChunk.fMemoryChunkFlags) and 1)));

      if CurrentCost<BestCost then begin

       // Perform a test dry-run memory allocation without any real memory bucket node creation
       if MemoryChunk.AllocateMemory(nil,nil,aMemoryBlockSize,Alignment,aMemoryAllocationType) then begin

        // At success, remember the result for later

        BestCost:=CurrentCost;
        BestMemoryChunk:=MemoryChunk;

        // If it had already the best cost, then we can stop already here
        if BestCost=0 then begin
         break;
        end;

       end;

      end;

     end;

     MemoryChunk:=MemoryChunk.fNextMemoryChunk;

    end;

    if (BestCost<High(TPasLLMUInt32)) and assigned(BestMemoryChunk) then begin

     if fTryToUseNewChunksWithLessCosts and (BestCost>0) then begin

      // Then in a case of a positive best-found, compare it to a fresh new allocation
      MemoryChunk:=TPasLLMVulkanDeviceMemoryChunk.Create(self,@fMemoryChunkList);

      try
       try
        if MemoryChunk.TryCreate(MemoryChunkFlags,
                                 VulkanDeviceSizeRoundUpToPowerOfTwo(MaxUInt64(PasLLMVulkanDeviceMemoryMinimumChunkSize,aMemoryBlockSize)),
                                 true,
                                 aMemoryTypeBits,
                                 aMemoryRequiredPropertyFlags,
                                 aMemoryPreferredPropertyFlags,
                                 aMemoryAvoidPropertyFlags,
                                 aMemoryPreferredNotPropertyFlags,
                                 aMemoryRequiredHeapFlags,
                                 aMemoryPreferredHeapFlags,
                                 aMemoryAvoidHeapFlags,
                                 aMemoryPreferredNotHeapFlags,
                                 nil,
                                 false,
                                 @BestCost) then begin
         if MemoryChunk.AllocateMemory(MemoryChunkBlock,Offset,aMemoryBlockSize,Alignment,aMemoryAllocationType) then begin
          result:=TPasLLMVulkanDeviceMemoryBlock.Create(self,MemoryChunk,MemoryChunkBlock,Offset,aMemoryBlockSize,aName);
         end;
        end;
       except
        on E:EPasLLMVulkanMemoryAllocation do begin
         result:=nil;
        end;
       end;
      finally
       if not assigned(result) then begin
        FreeAndNil(MemoryChunk);
       end;
      end;

     end else begin
      result:=nil;
     end; //}

     // When a new fresh allocation would have higher costs or it even did failed, then try to
     // allocate a block in the best found memory chunk with the lowest overall cost.
     if assigned(BestMemoryChunk) and (not assigned(result)) then begin
      MemoryChunk:=BestMemoryChunk;

      if MemoryChunk.AllocateMemory(MemoryChunkBlock,Offset,aMemoryBlockSize,Alignment,aMemoryAllocationType) then begin
       result:=TPasLLMVulkanDeviceMemoryBlock.Create(self,MemoryChunk,MemoryChunkBlock,Offset,aMemoryBlockSize,aName);
      end;
     end;

    end;

   end;

   // Otherwise when everything else fails, then allocate a block inside a new chunk in any case
   if not assigned(result) then begin

    // Try to allocate a new chunk when the existing chunks are not suitable
    if aMemoryBlockSize<PasLLMVulkanDeviceMemoryMinimumChunkSize then begin

     MemoryChunk:=TPasLLMVulkanDeviceMemoryChunk.Create(self,@fMemoryChunkList);

     try
      try
       if MemoryChunk.TryCreate(MemoryChunkFlags,
                                VulkanDeviceSizeRoundUpToPowerOfTwo(MaxUInt64(PasLLMVulkanDeviceMemoryMinimumChunkSize,aMemoryBlockSize)),
                                true,
                                aMemoryTypeBits,
                                aMemoryRequiredPropertyFlags,
                                aMemoryPreferredPropertyFlags,
                                aMemoryAvoidPropertyFlags,
                                aMemoryPreferredNotPropertyFlags,
                                aMemoryRequiredHeapFlags,
                                aMemoryPreferredHeapFlags,
                                aMemoryAvoidHeapFlags,
                                aMemoryPreferredNotHeapFlags,
                                nil,
                                false,
                                nil) then begin
        if MemoryChunk.AllocateMemory(MemoryChunkBlock,Offset,aMemoryBlockSize,Alignment,aMemoryAllocationType) then begin
         result:=TPasLLMVulkanDeviceMemoryBlock.Create(self,MemoryChunk,MemoryChunkBlock,Offset,aMemoryBlockSize,aName);
        end;
       end;
      except
       on E:EPasLLMVulkanMemoryAllocation do begin
        result:=nil;
       end;
      end;
     finally
      if not assigned(result) then begin
       FreeAndNil(MemoryChunk);
      end;
     end;

    end;

    // If also failed, try to allocate separate single chunk allocation, as a last resort before giving up
    if not assigned(result) then begin

     Alignment:=1; // New allocated device memory blocks are always perfectly aligned already, so set Alignment here to 1
     MemoryChunk:=TPasLLMVulkanDeviceMemoryChunk.Create(self,
                                                        MemoryChunkFlags+[TPasLLMVulkanDeviceMemoryChunkFlag.OwnSingleMemoryChunk],
                                                        aMemoryBlockSize,
                                                        false,
                                                        aMemoryTypeBits,
                                                        aMemoryRequiredPropertyFlags,
                                                        aMemoryPreferredPropertyFlags,
                                                        aMemoryAvoidPropertyFlags,
                                                        aMemoryPreferredNotPropertyFlags,
                                                        aMemoryRequiredHeapFlags,
                                                        aMemoryPreferredHeapFlags,
                                                        aMemoryAvoidHeapFlags,
                                                        aMemoryPreferredNotHeapFlags,
                                                        @fMemoryChunkList,
                                                        nil);

     if MemoryChunk.AllocateMemory(MemoryChunkBlock,Offset,aMemoryBlockSize,Alignment,aMemoryAllocationType) then begin
      result:=TPasLLMVulkanDeviceMemoryBlock.Create(self,MemoryChunk,MemoryChunkBlock,Offset,aMemoryBlockSize,aName);
     end;

    end;

{   MemoryChunk:=TPasLLMVulkanDeviceMemoryChunk.Create(self,
                                                       MemoryChunkFlags,
                                                       VulkanDeviceSizeRoundUpToPowerOfTwo(MaxUInt64(PasLLMVulkanDeviceMemoryMinimumChunkSize,aMemoryBlockSize)),
                                                       true,
                                                       aMemoryTypeBits,
                                                       aMemoryRequiredPropertyFlags,
                                                       aMemoryPreferredPropertyFlags,
                                                       aMemoryAvoidPropertyFlags,
                                                       aMemoryPreferredNotPropertyFlags,
                                                       aMemoryRequiredHeapFlags,
                                                       aMemoryPreferredHeapFlags,
                                                       aMemoryAvoidHeapFlags,
                                                       aMemoryPreferredNotHeapFlags,
                                                       @fMemoryChunkList,
                                                       nil);
    if MemoryChunk.AllocateMemory(MemoryChunkBlock,Offset,aMemoryBlockSize,Alignment,aMemoryAllocationType) then begin
     result:=TPasLLMVulkanDeviceMemoryBlock.Create(self,MemoryChunk,MemoryChunkBlock,Offset,aMemoryBlockSize,aName);
    end;//}

   end;

  finally
   fLock.Release;
  end;

 end;

 // Give up, when everything else failed
 if not assigned(result) then begin
  raise EPasLLMVulkanMemoryAllocation.Create('Couldn''t allocate memory block');
 end;

end;

// Return the block to the memory manager.
function TPasLLMVulkanDeviceMemoryManager.FreeMemoryBlock(const aMemoryBlock:TPasLLMVulkanDeviceMemoryBlock;const aDoFree:Boolean=true):boolean;
var MemoryChunk:TPasLLMVulkanDeviceMemoryChunk;
begin

 result:=assigned(aMemoryBlock);

 if result then begin
  fLock.Acquire;

  try
   MemoryChunk:=aMemoryBlock.fMemoryChunk;
   result:=MemoryChunk.FreeMemory(aMemoryBlock.fOffset);

   if result then begin
    if aDoFree then begin
     try
      aMemoryBlock.fInUse:=false;
     finally
      aMemoryBlock.Free;
     end;
    end;

    // A chunk of its own, or one left wholly free, goes back to the driver
    if (TPasLLMVulkanDeviceMemoryChunkFlag.OwnSingleMemoryChunk in MemoryChunk.fMemoryChunkFlags) or
       (((assigned(MemoryChunk.fOffsetRedBlackTree.fRoot) and
        (MemoryChunk.fOffsetRedBlackTree.fRoot.fValue.fOffset=0)) and
        (MemoryChunk.fOffsetRedBlackTree.fRoot.fValue.fSize=MemoryChunk.fSize)) and
        (not (assigned(MemoryChunk.fOffsetRedBlackTree.fRoot.fLeft) or assigned(MemoryChunk.fOffsetRedBlackTree.fRoot.fRight)))) then begin
{    if not (TPasLLMVulkanDeviceMemoryChunkFlag.OwnSingleMemoryChunk in MemoryChunk.fMemoryChunkFlags) then begin
      FreeAndNil(MemoryChunk); // As debug breakpoint position
     end;//}
     MemoryChunk.Free;
    end;
   end;
  finally
   fLock.Release;
  end;
 end;

end;

end.
