(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                         Version see PasLLM.Version.inc                     *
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
unit PasLLM.Arch.Language;
{$i PasLLM.inc}

interface

uses Classes,SysUtils,SyncObjs,PasJSON,PasMP,PasLLM.Types,PasLLM.Collections,PasLLM.SafeTensors,PasLLM.Loader.GGUF,
     PasLLM.Backend,PasLLM.Backend.GPU,PasLLM.Arch.ACEStep.Condition.Layers,PasLLM.Loader.LanguageTypes;

const PasLLMVerifyBlockLimit=32;
      PasLLMLanguageScratchCount=18;

type TPasLLMLanguagePosition=array[0..2] of TPasLLMInt32;
     TPasLLMLanguageScratch=array[0..PasLLMLanguageScratchCount-1] of TPasLLMGPUBuffer;

     TPasLLMLanguagePlacement=(Layers,Tiered);
     TPasLLMLanguageTileReader=function(const aName:string;const aFirst,aCount:Int64):TPasLLMFloatDynamicArray of object;
     TPasLLMLanguagePlacementStats=record
      CPUProjections,GPUProjections,ExpertHits,ExpertMisses,ExpertBytes:Int64;
      CPUBatches:TPasLLMInt64;
      DenseHits,DenseBytes:Int64;
      ExpertBankBytes:Int64;
      ExpertBankBatches:Int64;
     end;

     TPasLLMLanguageImage=record
      Width:TPasLLMInt32;
      Height:TPasLLMInt32;
      RGB:TPasLLMUInt8DynamicArray;
     end;

     TPasLLMLanguageImageTokens=record
      Width:TPasLLMInt32;
      Height:TPasLLMInt32;
      Values:TPasLLMFloatDynamicArray;
     end;

     TPasLLMLanguageAudio=record
      Samples:TPasLLMFloatDynamicArray;
      SampleRate:TPasLLMInt32;
     end;

     TPasLLMPackedTiles=array of TPasLLMGPUBuffer;

     { TPasLLMPackedMatrix }
     TPasLLMPackedMatrix=class
      private
       fWidth,fRows,fTileRows,fBlocks,fBlockBytes:TPasLLMInt32;
       fWeightRow:TPasLLMUInt32;
       fPermutedHeads:boolean;
       fProjectionKernel:TPasLLMGPUKernel;
       fPromptKernels:array[0..1] of TPasLLMGPUKernel;
       fShortKernels:array[2..16] of TPasLLMGPUKernel;
       fTiles:TPasLLMPackedTiles;
       function PromptKernel(const aContext:TPasLLMGPUContext;const aTileRows:TPasLLMInt32):TPasLLMGPUKernel;
      public
       constructor Create(const aWidth,aRows,aTileRows,aBlocks,aBlockBytes:TPasLLMInt32;const aPermutedHeads:boolean;const aTiles:TPasLLMPackedTiles);
       destructor Destroy; override;
       function ProjectionKernel(const aContext:TPasLLMGPUContext):TPasLLMGPUKernel;
       procedure RecordRows(const aGPU:TPasLLMBackendGPU;const aInput,aOutput:TPasLLMGPUBuffer;
                            const aPositions,aOffset,aStride:TPasLLMInt32;const aBarrier:boolean=true);
       procedure RecordProjection(const aGPU:TPasLLMBackendGPU;const aKernel:TPasLLMGPUKernel;
                                  const aInput,aOutput:TPasLLMGPUBuffer;const aOffset:TPasLLMUInt32=0;
                                  const aBarrier:boolean=true;const aInputOffset:TPasLLMUInt32=0);
       function TryRecordProjectionPair(const aOther:TPasLLMPackedMatrix;const aGPU:TPasLLMBackendGPU;const aKernel:TPasLLMGPUKernel;
                                        const aInput,aOutput:TPasLLMGPUBuffer;const aOffset,aInputOffset,aInputStride:TPasLLMUInt32;
                                        const aBarrier:boolean):boolean;
       property Width:TPasLLMInt32 read fWidth;
       property Rows:TPasLLMInt32 read fRows;
       property PermutedHeads:boolean read fPermutedHeads;
       property Tiles:TPasLLMPackedTiles read fTiles;
     end;

     TPasLLMPackedMatrixArray=array of TPasLLMPackedMatrix;

     // Individual projections and device-selected ranks share these GGUF bytes.
     TPasLLMPackedExpertBank=record
      Name:string;
      Buffer:TPasLLMGPUBuffer;
      Views:TPasLLMPackedMatrixArray;
      Rows:TPasLLMInt32;
      Blocks:TPasLLMInt32;
      BlockBytes:TPasLLMInt32;
     end;
     PPasLLMPackedExpertBank=^TPasLLMPackedExpertBank;

     { TPasLLMPackedExpertBanks }
     TPasLLMPackedExpertBanks=class
      private
       fMatrices:array[0..2] of TPasLLMPackedExpertBank;
      public
       constructor Create;
       destructor Destroy; override;
       function Matrix(const aIndex:TPasLLMInt32):PPasLLMPackedExpertBank;
     end;

     TPasLLMExpertBankLayer=record
      Checked:boolean;
      Banks:TPasLLMPackedExpertBanks;
     end;
     TPasLLMExpertBankLayers=array of TPasLLMExpertBankLayer;

     // A mutable state of a decoder: the first Count values of an array the decoder owns.
     TPasLLMLanguageState=record
      Values:TPasLLMFloatDynamicArray;
      Count:TPasLLMSizeInt;
     end;
     TPasLLMLanguageStates=array of TPasLLMLanguageState;

     // The copy of one state in a snapshot, on the device when the state lives there.
     TPasLLMLanguageStateCopy=record
      Count:TPasLLMSizeInt;
      Host:TPasLLMFloatDynamicArray;
      Device:TPasLLMGPUBuffer;
     end;
     PPasLLMLanguageStateCopy=^TPasLLMLanguageStateCopy;
     TPasLLMLanguageStateCopies=array of TPasLLMLanguageStateCopy;

     TPasLLMLanguageSnapshot=class;

     TPasLLMActivation=(GEGLU,SwiGLU,Sigmoid,SoftCap,ShiftedExp);

     { TPasLLMLanguageWeights }
     TPasLLMLanguageWeights=class
      private
       fHost:TPasLLMCondLayers;
       fCPUQ8KActivations:boolean;
       fVerifyProjections:TPasLLMInt32;
       fPlacement:TPasLLMLanguagePlacement;
       fDepth,fDeviceLayers:integer;
       fBudget,fClock:Int64;
       fEntries:TList;
       fStates:TList;
       fSnapshots:TList;
       fDense:TPasLLMStringHashMap<TPasLLMGPUBuffer>;
       fMatrices:TPasLLMStringHashMap<TPasLLMPackedMatrix>;
       fPreparedRows:TStringList;
       fBankLayers:TPasLLMExpertBankLayers;
       fVectorInputs:array[0..3] of TPasLLMGPUBuffer;
       fVectorOutput:TPasLLMGPUBuffer;
       fScratch:TPasLLMLanguageScratch;
       fDenseBudget:Int64;
       fAutoDenseCache:boolean;
       fUseMappedBF16:boolean;
       fMappedHostBF16:boolean;
       fSeen:array[0..16383] of string;
       fStats:TPasLLMLanguagePlacementStats;
       procedure Drop(const aIndex:integer);
       procedure ClearCache(const aPreserveState:boolean=true);
       function DeviceState(const aMemory:TPasLLMFloatDynamicArray):TPasLLMGPUBuffer;
       procedure PackedRows(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;
                            const aFromIndex,aToIndex:TPasMPNativeInt);
       function GetVectorInput:TPasLLMGPUBuffer;
       function ProjectTile(const aName:string;const aExpert,aWidth:integer;const aInput:TPasLLMFloatDynamicArray;
                            const aFirst,aCount:Int64;const aRead:TPasLLMLanguageTileReader;const aSoftCap:TPasLLMFloat=0.0):TPasLLMFloatDynamicArray;
       procedure PrepareDeviceRows(const aName:string;const aWidth,aOutputs:TPasLLMInt32);
       function ProjectRows(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aWidth,aExpert:TPasLLMInt32;
                            const aSoftCap:TPasLLMFloat):TPasLLMFloatDynamicArray;
      protected
       fGGUF:boolean;
       fOps:TPasLLMCondLayers;
       function TryDeviceRows(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aWidth,aOutputs:TPasLLMInt32;
                              out aOutput:TPasLLMFloatDynamicArray;const aPermutedHeads:boolean=false):boolean;
       function TryHostRows(const aTensor:TPasLLMGGUFTensor;const aLock:TCriticalSection;const aInput:TPasLLMFloatDynamicArray;
                            const aWidth,aOutputs:TPasLLMInt32;const aBase:TPasLLMInt64;const aSoftCap:TPasLLMFloat;
                            out aOutput:TPasLLMFloatDynamicArray;const aPrepared:pointer=nil;const aShared:pointer=nil):boolean;
       function Layout(const aName:string):TPasLLMGGUFLayout; virtual;
       function PackedSource(const aName:string;out aLock:TCriticalSection):TPasLLMGGUFTensor; virtual;
       function MappedBF16(const aName:string):pointer; virtual;
       function TryPackedVector(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aRows,aExpert:TPasLLMInt32;
                                const aSoftCap:TPasLLMFloat;out aOutput:TPasLLMFloatDynamicArray):boolean; virtual;
       // Project a block in the physical row or column order used by a packed checkpoint.
       function TryPackedRows(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aWidth,aRows:TPasLLMInt32;
                              out aOutput:TPasLLMFloatDynamicArray):boolean; virtual;
       function ProjectPackedGGUF(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aRows:TPasLLMInt32;
                                  const aTensor:TPasLLMGGUFTensor;const aBase:TPasLLMInt64;const aPermutedHeads:boolean;
                                  const aLock:TCriticalSection;const aSoftCap:TPasLLMFloat):TPasLLMFloatDynamicArray;
      public
       constructor Create; virtual;
       destructor Destroy; override;
       procedure SetDevice(const aDevice:TPasLLMBackendGPU;const aPool:TPasMP);
       procedure SetPlacement(const aMode:TPasLLMLanguagePlacement;const aDepth,aDeviceLayers:integer;
                              const aExpertCacheBytes:Int64;const aDenseCacheBytes:Int64=0);
       function DeviceForLayer(const aName:string):TPasLLMBackendGPU;
       procedure EnableMappedBF16; virtual;
       procedure EnableMappedHostBF16;
       // The layer holds the device lock while recording commands with these session-owned buffers.
       function CachedMatrix(const aName:string):TPasLLMPackedMatrix;
       function PrepareExpertBanks(const aContext:TPasLLMGPUContext;const aLayer,aWidth,aExperts:TPasLLMInt32;
                                   const aGate,aDown:string;const aUp:string=''):TPasLLMPackedExpertBanks;
       procedure CountExpertBankBatch;
       function CachedDenseMatrix(const aName:string;const aWidth:TPasLLMInt32;out aRows:TPasLLMInt32):TPasLLMGPUBuffer;
       // Skip the initial upload only when the caller initializes every element on the device under the lock.
       function StateBuffer(const aContext:TPasLLMGPUContext;const aMemory:TPasLLMFloatDynamicArray;
                            const aMutable:boolean=true;const aUpload:boolean=true;const aReserveLimit:TPasLLMUInt64=PasLLMGPUWeightCacheReserve):TPasLLMGPUBuffer;
       function TryGrowKV(const aGPU:TPasLLMBackendGPU;var aKeys,aValues:TPasLLMFloatDynamicArray;
                          const aCount,aUsed:TPasLLMSizeInt):boolean;
       function AttentionTiles(const aContext:TPasLLMGPUContext;const aRows,aWidth,aHeads:TPasLLMInt32):TPasLLMGPUBuffer;
       function Scratch(const aContext:TPasLLMGPUContext;const aSlot,aFloats:TPasLLMInt32;
                        const aOptional:boolean=false):TPasLLMGPUBuffer;
       function PrepareUpload(const aContext:TPasLLMGPUContext;const aSlot:TPasLLMInt32;const aBytes:TPasLLMSizeInt;const aOptional:boolean):TPasLLMGPUBuffer;
       function UploadVector(const aContext:TPasLLMGPUContext;const aSlot:TPasLLMInt32;const aInput:TPasLLMFloatDynamicArray;
                             const aOptional:boolean=false):TPasLLMGPUBuffer;
       function TryPrepareReadback(const aContext:TPasLLMGPUContext;const aFloats:TPasLLMInt32):boolean;
       procedure PrepareVectors(const aContext:TPasLLMGPUContext;const aInput,aOutput:TPasLLMFloatDynamicArray);
       procedure CountResident(const aTiles:TPasLLMInt32);
       property VectorInput:TPasLLMGPUBuffer read GetVectorInput;
       property VectorOutput:TPasLLMGPUBuffer read fVectorOutput;
       function TryGatedMLP(const aPrefix:string;const aInput:TPasLLMFloatDynamicArray;
                            out aOutput:TPasLLMFloatDynamicArray;const aPositions:TPasLLMInt32=1):boolean; overload;
       function TryGatedMLP(const aGateName,aUpName,aDownName:string;const aInput:TPasLLMFloatDynamicArray;
                            out aOutput:TPasLLMFloatDynamicArray;const aPositions:TPasLLMInt32=1):boolean; overload;
       procedure ReleaseState(const aMemory:TPasLLMFloatDynamicArray;const aReadBack:boolean=false);
       // Copy the states of a position into a new snapshot, device states on the device. Nil when device memory is
       // short.
       // During recording the caller holds the device lock and has ordered earlier writes to the live states.
       function SaveStates(const aPosition:TPasLLMInt32;const aStates:TPasLLMLanguageStates;
                           const aRecording:boolean=false):TPasLLMLanguageSnapshot;
       // Write the copies back into the same states, in the order they were saved.
       procedure RestoreStates(const aSnapshot:TPasLLMLanguageSnapshot;const aStates:TPasLLMLanguageStates);
       function RunRecurrent(const aDevice:TPasLLMBackendGPU;const aKernel:TPasLLMUTF8String;
                             const aInput,aMemory,aOutput:TPasLLMFloatDynamicArray;const aNames:array of TPasLLMUTF8String;
                             const aValues:array of TPasLLMUInt32;const aGroupsX,aGroupsY:TPasLLMUInt32):boolean;
       // The worker pool of the host projections, nil without one.
       function HostPool:TPasMP;
       procedure Activate(const aOutput:PPasLLMFloatArray;const aCount:TPasLLMSizeInt;
                          const aMode:TPasLLMActivation;const aParameter:TPasLLMFloat=0.0;
                          const aInput:PPasLLMFloatArray=nil;const aMultiplier:PPasLLMFloatArray=nil);
       function HostAttention(const aQuery,aKeys,aValues:TPasLLMFloatDynamicArray;
                              const aWidth,aKVWidth,aHeadWidth,aStart:TPasLLMInt32;const aWindow:TPasLLMInt32=-1;
                              const aPendingKeys:TPasLLMFloatDynamicArray=nil;
                              const aPendingValues:TPasLLMFloatDynamicArray=nil;
                              const aIndices:TPasLLMInt32DynamicArray=nil;
                              const aFixedContext:TPasLLMInt32=0):TPasLLMFloatDynamicArray;
       property Stats:TPasLLMLanguagePlacementStats read fStats;
       property CPUQ8KActivations:boolean read fCPUQ8KActivations write fCPUQ8KActivations;
       function Has(const aName:string):boolean; virtual; abstract;
       function DataType(const aName:string):string; virtual; abstract;
       function Shape(const aName:string):TPasLLMSafeTensorsShape; virtual; abstract;
       function ReadInt64(const aName:string):TPasLLMSafeTensorsShape; virtual; abstract;
       function Slice(const aName:string;const aFirst,aCount:TPasLLMInt64):TPasLLMFloatDynamicArray; virtual; abstract;
       function Read(const aName:string):TPasLLMFloatDynamicArray;
       function TryHostBatch(const aNames:array of string;const aInputs:array of TPasLLMFloatDynamicArray;
                             const aWidth:TPasLLMInt32;const aExperts:TPasLLMInt32DynamicArray;
                             out aOutputs:TPasLLMFloatDynamicArrayDynamicArray):boolean;
       procedure LinearPair(const aFirst,aSecond:string;const aInput:TPasLLMFloatDynamicArray;
                            const aWidth:TPasLLMInt32;out aLeft,aRight:TPasLLMFloatDynamicArray);
       procedure LinearQKV(const aQueryName,aKeyName,aValueName:string;const aInput:TPasLLMFloatDynamicArray;
                           const aWidth:TPasLLMInt32;out aQuery,aKey,aValue:TPasLLMFloatDynamicArray);
       function Linear(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aExpert:TPasLLMInt32=-1;
                       const aSoftCap:TPasLLMFloat=0.0):TPasLLMFloatDynamicArray;
       function LinearDecodedExpert(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aExpert,aRows:integer;
                                    const aRead:TPasLLMLanguageTileReader):TPasLLMFloatDynamicArray;
       function LinearRows(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32;
                           const aExpert:TPasLLMInt32=-1):TPasLLMFloatDynamicArray;
       function VerifyLinearRows(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
       property GGUF:boolean read fGGUF;
     end;

     { TPasLLMLanguageSnapshot }
     // The mutable states of a decoder at one position, copied on the device where a state lives there. The key/value
     // rows before the position are not copied, the decoder keeps them as long as its prefix stays the same. A
     // placement change of the weights invalidates the snapshot.
     TPasLLMLanguageSnapshot=class
      private
       fWeights:TPasLLMLanguageWeights;
       fPosition:TPasLLMInt32;
       fPinned:boolean;
       fValid:boolean;
       fCopies:TPasLLMLanguageStateCopies;
       fHostBytes:TPasLLMInt64;
       fDeviceBytes:TPasLLMInt64;
       procedure ReleaseDevice;
      public
       constructor Create(const aWeights:TPasLLMLanguageWeights;const aPosition:TPasLLMInt32); reintroduce;
       destructor Destroy; override;
       property Position:TPasLLMInt32 read fPosition;
       property Pinned:boolean read fPinned write fPinned;
       property Valid:boolean read fValid;
       property HostBytes:TPasLLMInt64 read fHostBytes;
       property DeviceBytes:TPasLLMInt64 read fDeviceBytes;
     end;

     TPasLLMLanguageVerifyRow=record
      Hidden:TPasLLMFloatDynamicArray;
      Layers:array of TPasLLMLanguageSnapshot;
     end;
     PPasLLMLanguageVerifyRow=^TPasLLMLanguageVerifyRow;

     { TPasLLMLanguageDecoder }
     TPasLLMLanguageDecoder=class
      private
       fNorms:TPasLLMStringHashMap<TPasLLMFloatDynamicArray>;
       fVerifyPosition:TPasLLMInt32;
       fVerifyBase:TPasLLMLanguageSnapshot;
       fVerifyRows:array of TPasLLMLanguageVerifyRow;
      protected
       fWeights:TPasLLMLanguageWeights;
       fConfig:TPasJSONItemObject;
       fRootConfig:TPasJSONItemObject;
       function ReadNorm(const aName:string):TPasLLMFloatDynamicArray;
       procedure CacheNorm(const aName:string);
       function OutputWeight:string; virtual;
       function OutputSoftCap:TPasLLMFloat; virtual;
       function OutputVocabulary(const aProjected:TPasLLMInt32):TPasLLMInt32; virtual;
       function Verifying:boolean;
       function NeedsVerifyBase:boolean; virtual;
       function LayerStates(const aLayer:TPasLLMInt32):TPasLLMLanguageStates; virtual;
       function CollectLayerStates(const aSlots:TPasLLMInt32):TPasLLMLanguageStates;
       procedure CaptureVerifyStates(const aRow,aSlot:TPasLLMInt32;const aStates:TPasLLMLanguageStates;
                                     const aRecording:boolean=false);
       procedure CaptureVerifyHidden(const aRow:TPasLLMInt32;const aHidden:TPasLLMFloatDynamicArray);
       procedure VerifyRows(const aTokens:array of TPasLLMInt32;const aPosition,aRoPE:TPasLLMInt32;
                            out aRows:TPasLLMFloatDynamicArrayDynamicArray); virtual;
       procedure CommitVerifyRows(const aCount:TPasLLMInt32); virtual;
      public
       constructor Create(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject); virtual;
       destructor Destroy; override;
       procedure Reset; virtual; abstract;
       // Positions of the prefix the decoder holds, -1 when it cannot shorten it or keep snapshots of it.
       function CachedPositions:TPasLLMInt32; virtual;
       // The states a later position depends on besides the key/value rows before it, always in the same order:
       // recurrent memories, convolution histories and the rings of sliding attention. Empty for plain attention.
       function MutableStates:TPasLLMLanguageStates; virtual;
       // Shorten the prefix to aPosition. Without mutable states on its own, else after restoring the states of
       // aPosition.
       procedure Truncate(const aPosition:TPasLLMInt32); virtual;
       function SaveSnapshot:TPasLLMLanguageSnapshot;
       procedure RestoreSnapshot(const aSnapshot:TPasLLMLanguageSnapshot);
       procedure BeginVerification(const aTokens:array of TPasLLMInt32;const aPosition,aRoPE:TPasLLMInt32;
                                   out aRows:TPasLLMFloatDynamicArrayDynamicArray);
       procedure FinishVerification(const aCount:TPasLLMInt32);
       procedure ClearVerification;
       function VerifiedHidden(const aRow:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function LogitsRows(const aRows:TPasLLMFloatDynamicArrayDynamicArray):TPasLLMFloatDynamicArrayDynamicArray;
       procedure Step(const aToken,aPosition:TPasLLMInt32;const aRoPE:TPasLLMLanguagePosition;
                      const aEmbedding:TPasLLMFloatDynamicArray;out aHidden:TPasLLMFloatDynamicArray); virtual; abstract;
       function EncodeImage(const aImage:TPasLLMLanguageImage):TPasLLMLanguageImageTokens; virtual; abstract;
       function EncodeAudio(const aAudio:TPasLLMLanguageAudio):TPasLLMFloatDynamicArray; virtual;
       function Logits(const aHidden:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray; virtual;
     end;

     TPasLLMLanguageDecoderClass=class of TPasLLMLanguageDecoder;

procedure PasLLMRecordAttentionTiles(const aGPU:TPasLLMBackendGPU;const aQuery,aKeys,aValues,aOutput,aTiles:TPasLLMGPUBuffer;
                                    const aRows,aWidth,aHeads,aKVHeads,aIndicesOffset:TPasLLMInt32);

implementation

uses Math,GUSL.ShaderLanguage.Types,PasLLM.Arch.ACEStep.Condition.GPU,PasLLM.Tensor,PasLLM.Backend.CPU,PasLLM.Backend.CPU.GGUF,
     PasLLM.Loader.GGUF.IQ;

type TPasLLMQ8KRowDot=function(const aWeights:pointer;const aBlocks:TPasLLMQ8KBlocks):TPasLLMFloat;
     TPasLLMHostRows=record
      Encoding:TPasLLMGGMLType;
      PackedData:PPasLLMUInt8Array;
      Input:PPasLLMFloatArray;
      Q8K:TPasLLMQ8KBlocks;
      Q8KRows:TPasLLMQ8KRows;
      Q8KGrouped:boolean;
      Q8KMixed:boolean;
      Q8KInterleaved:TPasLLMQ8KBlocks;
      Q8KDot:TPasLLMQ8KRowDot;
      Output:PPasLLMFloatArray;
      Stride:TPasLLMSizeInt;
      Width:TPasLLMInt32;
      Outputs:TPasLLMInt32;
      Positions:TPasLLMInt32;
      SoftCap:TPasLLMFloat;
     end;
     PPasLLMHostRows=^TPasLLMHostRows;

type TExpertTile=class
     public
      Key:string;
      Values:TPasLLMFloatDynamicArray;
      LastUse:Int64;
     end;

     { TPasLLMRecurrentState }
     TPasLLMRecurrentState=class
     private
      fHost:TPasLLMFloatDynamicArray;
      fBuffer:TPasLLMGPUBuffer;
      fMutable:boolean;
     public
      constructor Create(const aHost:TPasLLMFloatDynamicArray;const aMutable:boolean);
      destructor Destroy; override;
     end;

{ TPasLLMRecurrentState }

constructor TPasLLMRecurrentState.Create(const aHost:TPasLLMFloatDynamicArray;const aMutable:boolean);
begin
 inherited Create;

 fHost:=aHost;
 fMutable:=aMutable;
end;

destructor TPasLLMRecurrentState.Destroy;
begin
 FreeAndNil(fBuffer);

 inherited Destroy;
end;

{ TPasLLMPackedMatrix }

constructor TPasLLMPackedMatrix.Create(const aWidth,aRows,aTileRows,aBlocks,aBlockBytes:TPasLLMInt32;const aPermutedHeads:boolean;
                                       const aTiles:TPasLLMPackedTiles);
begin
 inherited Create;

 fWidth:=aWidth;
 fRows:=aRows;
 fTileRows:=aTileRows;
 fBlocks:=aBlocks;
 fBlockBytes:=aBlockBytes;
 fPermutedHeads:=aPermutedHeads;
 fTiles:=aTiles;
end;

destructor TPasLLMPackedMatrix.Destroy;
begin
 inherited Destroy;
end;

// Select the K-quant unpacking used by both uploaded and resident tiles.
function PackedProjectionKernel(const aContext:TPasLLMGPUContext;const aBlockBytes:TPasLLMInt32):TPasLLMGPUKernel;
begin
 if aBlockBytes in [136,144,176,210] then begin
  result:=aContext.GetKernel('ggufvector',['fixedBlockBytes'],[aBlockBytes]);
 end else begin
  result:=aContext.GetKernel('ggufvector',[],[]);
 end;
end;

// Specialize the K-quant unpacking for a matrix that stays resident for the session.
function TPasLLMPackedMatrix.ProjectionKernel(const aContext:TPasLLMGPUContext):TPasLLMGPUKernel;
begin

 if not assigned(fProjectionKernel) then begin
  fProjectionKernel:=PackedProjectionKernel(aContext,fBlockBytes);
 end;
 result:=fProjectionKernel;

end;

// Specialize the prompt kernel for 8 or 16 rows per workgroup. Eight slices of 2 * aTileRows invocations each share
// the 32 positions of a step.
function TPasLLMPackedMatrix.PromptKernel(const aContext:TPasLLMGPUContext;const aTileRows:TPasLLMInt32):TPasLLMGPUKernel;
var Index:TPasLLMInt32;
begin

 Index:=ord(aTileRows=16);
 if not assigned(fPromptKernels[Index]) then begin
  fPromptKernels[Index]:=aContext.GetKernel('ggufmatrix',['blockBytes','tileRows','groupSize','weightVectors'],
                                            [fBlockBytes,aTileRows,aTileRows*16,aTileRows*33]);
 end;
 result:=fPromptKernels[Index];

end;

procedure TPasLLMPackedMatrix.RecordProjection(const aGPU:TPasLLMBackendGPU;const aKernel:TPasLLMGPUKernel;
                                              const aInput,aOutput:TPasLLMGPUBuffer;const aOffset:TPasLLMUInt32;
                                              const aBarrier:boolean;const aInputOffset:TPasLLMUInt32);
var Index,First,Count:TPasLLMInt32;
begin

 First:=0;
 for Index:=0 to length(fTiles)-1 do begin
  Count:=min(fTileRows,fRows-First);
  aGPU.RecordKernel(aKernel,[aInput,fTiles[Index],aOutput],['blocks','blockBytes','firstRow','inputOffset','weightRow'],
                    [fBlocks,fBlockBytes,aOffset+First,aInputOffset,fWeightRow],Count,1,1,aBarrier and (Index=(length(fTiles)-1)));
  inc(First,Count);
 end;

end;

// Choose how a device tile reuses its packed weights across the prompt positions.
procedure TPasLLMPackedMatrix.RecordRows(const aGPU:TPasLLMBackendGPU;const aInput,aOutput:TPasLLMGPUBuffer;
                                        const aPositions,aOffset,aStride:TPasLLMInt32;const aBarrier:boolean);
var Index,First,Count,TileRows,MinimumPositions:TPasLLMInt32;
    Kernel:TPasLLMGPUKernel;
    Tiled:boolean;
begin

 // Single tokens and long prompts outside the tiled kernel use the standard vector projection.
 Kernel:=ProjectionKernel(aGPU.GPUContext);

 // The prompt kernel covers F32, BF16, Q8_0, Q4_K, Q5_K and Q6_K rows of whole steps of 128 weights. It decodes each row
 // once for up to 32 positions, from the number of positions the device sets, for BF16 rows separately. Small matrices
 // and fewer positions use the short-block kernel below for two to sixteen positions.
 if fBlockBytes=2 then begin
  MinimumPositions:=aGPU.GPUContext.PromptMatrixBF16Positions;
 end else begin
  MinimumPositions:=aGPU.GPUContext.PromptMatrixPositions;
 end;
 Tiled:=(((aPositions>=MinimumPositions) and (fBlockBytes in [2,4,34,144,176,210])) and ((fWidth and 127)=0)) and
        ((TPasLLMInt64(fRows)*aPositions)>=16384);

 First:=0;
 for Index:=0 to length(fTiles)-1 do begin
  Count:=min(fTileRows,fRows-First);

  // Wide tiles take 16 rows per workgroup, narrower ones 8, so that enough workgroups share the device.
  if Tiled then begin
   if Count>=4096 then begin
    TileRows:=16;
   end else begin
    TileRows:=8;
   end;
   aGPU.RecordKernel(PromptKernel(aGPU.GPUContext,TileRows),[aInput,fTiles[Index],aOutput],
                     ['blocks','firstRow','weightRow','rows','positions','inputStride','outputStride'],
                     [fBlocks,aOffset+First,fWeightRow,Count,aPositions,fWidth,aStride],
                     (Count+(TileRows-1)) div TileRows,(aPositions+31) div 32,1,aBarrier and (Index=(length(fTiles)-1)));
  end else if (aPositions>=2) and (aPositions<=16) then begin
   if not assigned(fShortKernels[aPositions]) then begin
    fShortKernels[aPositions]:=aGPU.GPUContext.ShortKernel(aPositions,fBlockBytes);
   end;
   aGPU.RecordKernel(fShortKernels[aPositions],[aInput,fTiles[Index],aOutput],
                     ['blocks','blockBytes','firstRow','inputStride','outputStride','weightRow','shortRows'],
                     [fBlocks,fBlockBytes,aOffset+First,fWidth,aStride,fWeightRow,Count],
                     (Count+3) div 4,1,1,aBarrier and (Index=(length(fTiles)-1)));
  end else begin
   aGPU.RecordKernel(Kernel,[aInput,fTiles[Index],aOutput],
                     ['blocks','blockBytes','firstRow','inputStride','outputStride','weightRow'],
                     [fBlocks,fBlockBytes,aOffset+First,fWidth,aStride,fWeightRow],
                     aPositions,Count,1,aBarrier and (Index=(length(fTiles)-1)));
  end;

  inc(First,Count);
 end;

end;

// Two workgroup rows select independent weight buffers and write consecutive expert vectors.
function TPasLLMPackedMatrix.TryRecordProjectionPair(const aOther:TPasLLMPackedMatrix;const aGPU:TPasLLMBackendGPU;const aKernel:TPasLLMGPUKernel;
                                                     const aInput,aOutput:TPasLLMGPUBuffer;const aOffset,aInputOffset,aInputStride:TPasLLMUInt32;
                                                     const aBarrier:boolean):boolean;
var Index,First,Count:TPasLLMInt32;
begin

 // Pair only slices with the same GGUF encoding and matching tile boundaries.
 if (fRows<>aOther.fRows) or (fBlocks<>aOther.fBlocks) or (fBlockBytes<>aOther.fBlockBytes) or
    (length(fTiles)<>length(aOther.fTiles)) or ((length(fTiles)>1) and (fTileRows<>aOther.fTileRows)) then begin
  result:=false;
  exit;
 end;

 First:=0;
 for Index:=0 to length(fTiles)-1 do begin
  Count:=min(fTileRows,fRows-First);
  aGPU.RecordKernel(aKernel,[aInput,fTiles[Index],aOther.fTiles[Index],aOutput],
                    ['blocks','blockBytes','firstRow','rows','inputOffset','inputStride','weightRow','secondWeightRow'],
                    [fBlocks,fBlockBytes,aOffset+First,fRows,aInputOffset,aInputStride,fWeightRow,aOther.fWeightRow],
                    Count,2,1,aBarrier and (Index=(length(fTiles)-1)));
  inc(First,Count);
 end;
 result:=true;

end;

{ TPasLLMPackedExpertBanks }

constructor TPasLLMPackedExpertBanks.Create;
begin
 inherited Create;
end;

destructor TPasLLMPackedExpertBanks.Destroy;
var Index,Expert:TPasLLMInt32;
begin

 for Index:=0 to length(fMatrices)-1 do begin
  for Expert:=0 to length(fMatrices[Index].Views)-1 do begin
   FreeAndNil(fMatrices[Index].Views[Expert]);
  end;
  FreeAndNil(fMatrices[Index].Buffer);
 end;

 inherited Destroy;

end;

function TPasLLMPackedExpertBanks.Matrix(const aIndex:TPasLLMInt32):PPasLLMPackedExpertBank;
begin
 result:=@fMatrices[aIndex];
end;

{ TPasLLMLanguageWeights }

constructor TPasLLMLanguageWeights.Create;
begin

 inherited Create;

 fOps:=TPasLLMCondLayers.Create;
 fHost:=TPasLLMCondLayers.Create;
 fEntries:=TList.Create;
 fStates:=TList.Create;
 fSnapshots:=TList.Create;
 fDense:=TPasLLMStringHashMap<TPasLLMGPUBuffer>.Create(nil);
 fMatrices:=TPasLLMStringHashMap<TPasLLMPackedMatrix>.Create(nil);
 fPreparedRows:=TStringList.Create;
 fPreparedRows.CaseSensitive:=true;
 fPreparedRows.Sorted:=true;
 fDeviceLayers:=TPasLLMOffload.AllLayers;

end;

destructor TPasLLMLanguageWeights.Destroy;
var Index:TPasLLMInt32;
begin

 ClearCache(false);

 // Snapshots that outlive the weights no longer refer to them.
 for Index:=0 to fSnapshots.Count-1 do begin
  TPasLLMLanguageSnapshot(fSnapshots[Index]).fWeights:=nil;
 end;
 FreeAndNil(fSnapshots);

 FreeAndNil(fPreparedRows);
 FreeAndNil(fMatrices);
 FreeAndNil(fStates);
 FreeAndNil(fDense);
 FreeAndNil(fEntries);
 FreeAndNil(fHost);
 FreeAndNil(fOps);

 inherited Destroy;

end;

// A source without a GGUF mapping has no packed tensor or permutation.
function TPasLLMLanguageWeights.Layout(const aName:string):TPasLLMGGUFLayout;
begin
 result.Tensor:=nil;
 result.Second:=nil;
 result.Dims:=nil;
 result.Base:=0;
 result.Transform:=TPasLLMGGUFTransform.Identity;
 result.Order:=TPasLLMGGUFOrder.Plain;
 result.KeyHeads:=0;
 result.ValueHeads:=0;
 result.HeadSpan:=0;
 result.PrefixSpan:=0;
 result.Period:=0;
end;

function TPasLLMLanguageWeights.PackedSource(const aName:string;out aLock:TCriticalSection):TPasLLMGGUFTensor;
begin
 aLock:=nil;
 result:=nil;
end;

function TPasLLMLanguageWeights.MappedBF16(const aName:string):pointer;
begin
 result:=nil;
end;

procedure TPasLLMLanguageWeights.EnableMappedBF16;
begin
 fUseMappedBF16:=true;
end;

// Mapped host projections can use the checkpoint directly without expanding it to single precision.
procedure TPasLLMLanguageWeights.EnableMappedHostBF16;
begin
 fMappedHostBF16:=true;
end;

procedure TPasLLMLanguageWeights.SetDevice(const aDevice:TPasLLMBackendGPU;const aPool:TPasMP);
var Ops:TPasLLMCondLayers;
begin

 ClearCache;
 FreeAndNil(fHost);
 fHost:=TPasLLMCondLayers.Create(aPool);
 if assigned(aDevice) then begin
  Ops:=TPasLLMCondLayersGPU.Create(aDevice,aPool);
 end else begin
  Ops:=TPasLLMCondLayers.Create(aPool);
 end;

 FreeAndNil(fOps);
 fOps:=Ops;

end;

procedure TPasLLMLanguageWeights.Drop(const aIndex:integer);
var Entry:TExpertTile;
begin

 Entry:=TExpertTile(fEntries[aIndex]);
 fOps.ReleasePacked(Entry);
 dec(fStats.ExpertBytes,Int64(length(Entry.Values))*SizeOf(TPasLLMFloat));
 fEntries.Delete(aIndex);
 Entry.Free;

end;

procedure TPasLLMLanguageWeights.SetPlacement(const aMode:TPasLLMLanguagePlacement;const aDepth,aDeviceLayers:integer;
                                             const aExpertCacheBytes:Int64;const aDenseCacheBytes:Int64);
begin

 if (aDepth<1) or (aExpertCacheBytes<0) or (aDenseCacheBytes<(-1)) then begin
  raise EArgumentException.Create('Invalid language model placement or cache size');
 end;
 ClearCache;
 fPlacement:=aMode;
 fDepth:=aDepth;
 fDeviceLayers:=aDeviceLayers;
 fBudget:=aExpertCacheBytes;
 fAutoDenseCache:=aDenseCacheBytes=-1;
 if fAutoDenseCache then begin
  fDenseBudget:=Int64(128) shl 20;
 end else begin
  fDenseBudget:=aDenseCacheBytes;
 end;

end;

procedure TPasLLMLanguageWeights.ClearCache(const aPreserveState:boolean);
var Buffer:TPasLLMGPUBuffer;
    GPU:TPasLLMCondLayersGPU;
    State:TPasLLMRecurrentState;
    Matrix:TPasLLMPackedMatrix;
    Index:TPasLLMInt32;
begin

 if assigned(fEntries) then begin
  while fEntries.Count>0 do begin
   Drop(fEntries.Count-1);
  end;
 end;

 // Snapshots hold the states of the old placement.
 for Index:=0 to fSnapshots.Count-1 do begin
  TPasLLMLanguageSnapshot(fSnapshots[Index]).fValid:=false;
 end;

 if (fOps is TPasLLMCondLayersGPU) then begin
  if fUseMappedBF16 then begin
   fOps.ReleasePacked(self);
  end;
  GPU:=TPasLLMCondLayersGPU(fOps);
  GPU.Backend.GPUContext.Lock.Acquire;
  try
   GPU.Backend.GPUContext.WaitIdle;
   for Index:=0 to fSnapshots.Count-1 do begin
    TPasLLMLanguageSnapshot(fSnapshots[Index]).ReleaseDevice;
   end;
   // A device or placement change can continue an existing sequence on the host.
   while fStates.Count>0 do begin
    State:=TPasLLMRecurrentState(fStates[fStates.Count-1]);
    if aPreserveState and State.fMutable then begin
     GPU.Backend.GPUContext.ReadBuffer(State.fBuffer,0,pointer(State.fHost),length(State.fHost)*SizeOf(TPasLLMFloat));
    end;
    fStates.Delete(fStates.Count-1);
    FreeAndNil(State);
   end;

   FreeAndNil(fVectorOutput);
   for Index:=0 to length(fVectorInputs)-1 do begin
    FreeAndNil(fVectorInputs[Index]);
   end;
   for Index:=0 to high(fScratch) do begin
    FreeAndNil(fScratch[Index]);
   end;
   for Matrix in fMatrices.Values do begin
    Matrix.Free;
   end;
   fMatrices.Clear;
   fPreparedRows.Clear;
   for Index:=0 to length(fBankLayers)-1 do begin
    FreeAndNil(fBankLayers[Index].Banks);
   end;
   fBankLayers:=nil;
   fStats.ExpertBankBytes:=0;
   for Buffer in fDense.Values do begin
    Buffer.Free;
   end;
   fDense.Clear;
   fStats.DenseBytes:=0;
  finally
   GPU.Backend.GPUContext.Lock.Release;
  end;
 end;

end;

// Both storage formats put the physical decoder layer number immediately after layers. or blk.
function LayerNumber(const aName:string):integer;
var Start,Stop:integer;
begin

 Start:=pos('.layers.',aName);
 if Start>0 then begin
  inc(Start,8);
 end else if copy(aName,1,4)='blk.' then begin
  Start:=5;
 end else begin
  result:=-1;
  exit;
 end;
 Stop:=Start;
 while (Stop<=length(aName)) and (aName[Stop] in ['0'..'9']) do begin
  inc(Stop);
 end;
 result:=StrToIntDef(copy(aName,Start,Stop-Start),-1);

end;

function TPasLLMLanguageWeights.HostPool:TPasMP;
begin
 result:=fHost.Pool;
end;

type TPasLLMActivationJob=record
      Output:PPasLLMFloatArray;
      Input:PPasLLMFloatArray;
      Multiplier:PPasLLMFloatArray;
      Mode:TPasLLMActivation;
      Parameter:TPasLLMFloat;
     end;
     PPasLLMActivationJob=^TPasLLMActivationJob;

// Each worker consumes a contiguous slice. The two gate kernels can replace either of their inputs.
procedure ActivationRange(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;
                          const aFromIndex,aToIndex:TPasMPNativeInt);
var Job:PPasLLMActivationJob;
    Output,Input:PPasLLMFloatArray;
    Count:TPasLLMSizeInt;
begin

 Job:=aData;
 Output:=@Job^.Output^[aFromIndex];
 Input:=@Job^.Input^[aFromIndex];
 Count:=aToIndex-aFromIndex+1;
 case Job^.Mode of
  TPasLLMActivation.GEGLU:begin
   DoaGEGLU(Output,Input,@Job^.Multiplier^[aFromIndex],Count);
  end;
  TPasLLMActivation.SwiGLU:begin
   DoSwiGLU(Output,Input,@Job^.Multiplier^[aFromIndex],Count);
  end;
  TPasLLMActivation.Sigmoid:begin
   PasLLMTransform(Output,Count,TPasLLMTransform.Sigmoid,0.0);
  end;
  TPasLLMActivation.SoftCap:begin
   PasLLMTransform(Output,Count,TPasLLMTransform.SoftCap,Job^.Parameter);
  end;
  TPasLLMActivation.ShiftedExp:begin
   PasLLMTransform(Output,Count,TPasLLMTransform.ShiftedExp,Job^.Parameter);
  end;
  else begin
  end;
 end;

end;

procedure TPasLLMLanguageWeights.Activate(const aOutput:PPasLLMFloatArray;const aCount:TPasLLMSizeInt;
                                          const aMode:TPasLLMActivation;const aParameter:TPasLLMFloat;
                                          const aInput,aMultiplier:PPasLLMFloatArray);
var Job:TPasLLMActivationJob;
    Pool:TPasMP;
begin

 Job.Output:=aOutput;
 Job.Input:=aInput;
 if not assigned(Job.Input) then begin
  Job.Input:=aOutput;
 end;
 Job.Multiplier:=aMultiplier;
 Job.Mode:=aMode;
 Job.Parameter:=aParameter;
 Pool:=fHost.Pool;
 if assigned(Pool) and (aCount>=32768) then begin
  {$if declared(PasMPStaticRanges)}
  Pool.ParallelForStatic(@Job,0,aCount-1,ActivationRange,4096);
  {$else}
  Pool.Invoke(Pool.ParallelFor(@Job,0,aCount-1,ActivationRange,4096,PasMPDefaultDepth,nil,0,0,0,false));
  {$ifend}
 end else if aCount>0 then begin
  ActivationRange(nil,0,@Job,0,aCount-1);
 end;

end;

// An appended prediction layer follows the last trunk layer in both HF and GGUF placement.
function PlacementLayer(const aName:string;const aDepth:TPasLLMInt32):TPasLLMInt32;
begin

 result:=LayerNumber(aName);
 if (aDepth>0) and ((copy(aName,1,4)='mtp.') or (result=aDepth)) then begin
  result:=aDepth-1;
 end;

end;

function TPasLLMLanguageWeights.DeviceForLayer(const aName:string):TPasLLMBackendGPU;
begin
 result:=nil;
 if (fOps is TPasLLMCondLayersGPU) and TPasLLMOffload.UsesDevice(PlacementLayer(aName,fDepth),fDepth,fDeviceLayers) then begin
  result:=TPasLLMCondLayersGPU(fOps).Backend;
 end;
end;

procedure TPasLLMLanguageWeights.ReleaseState(const aMemory:TPasLLMFloatDynamicArray;const aReadBack:boolean);
var Index:TPasLLMInt32;
    State:TPasLLMRecurrentState;
    Context:TPasLLMGPUContext;
begin

 for Index:=0 to fStates.Count-1 do begin
  State:=TPasLLMRecurrentState(fStates[Index]);
  if pointer(State.fHost)=pointer(aMemory) then begin
   Context:=TPasLLMCondLayersGPU(fOps).Backend.GPUContext;
   Context.Lock.Acquire;
   try
    if aReadBack and State.fMutable then begin
     Context.ReadBuffer(State.fBuffer,0,pointer(aMemory),length(aMemory)*SizeOf(TPasLLMFloat));
    end;
    fStates.Delete(Index);
    FreeAndNil(State);
   finally
    Context.Lock.Release;
   end;
   break;
  end;
 end;

end;

// The device buffer that holds a mutable state instead of its host array, nil while the host array is current.
function TPasLLMLanguageWeights.DeviceState(const aMemory:TPasLLMFloatDynamicArray):TPasLLMGPUBuffer;
var Index:TPasLLMInt32;
    State:TPasLLMRecurrentState;
begin
 result:=nil;
 if assigned(aMemory) then begin
  for Index:=0 to fStates.Count-1 do begin
   State:=TPasLLMRecurrentState(fStates[Index]);
   if (pointer(State.fHost)=pointer(aMemory)) and State.fMutable then begin
    result:=State.fBuffer;
    break;
   end;
  end;
 end;
end;

function TPasLLMLanguageWeights.SaveStates(const aPosition:TPasLLMInt32;const aStates:TPasLLMLanguageStates;
                                          const aRecording:boolean):TPasLLMLanguageSnapshot;
var Index:TPasLLMInt32;
    Item:PPasLLMLanguageStateCopy;
    Bytes:TPasLLMSizeInt;
    GPU:TPasLLMBackendGPU;
    Context:TPasLLMGPUContext;
    Failed:boolean;
begin

 for Index:=0 to length(aStates)-1 do begin
  if (aStates[Index].Count<0) or (aStates[Index].Count>length(aStates[Index].Values)) then begin
   raise ERangeError.Create('Invalid language decoder state');
  end;
 end;

 result:=TPasLLMLanguageSnapshot.Create(self,aPosition);
 try
  SetLength(result.fCopies,length(aStates));

  // Host states are copied on the host.
  for Index:=0 to length(aStates)-1 do begin
   Item:=@result.fCopies[Index];
   Item^.Count:=aStates[Index].Count;
   if not assigned(DeviceState(aStates[Index].Values)) then begin
    Item^.Host:=copy(aStates[Index].Values,0,Item^.Count);
    inc(result.fHostBytes,TPasLLMInt64(Item^.Count)*SizeOf(TPasLLMFloat));
   end;
  end;

  if fOps is TPasLLMCondLayersGPU then begin
   GPU:=TPasLLMCondLayersGPU(fOps).Backend;
   Context:=GPU.GPUContext;
   Failed:=false;
   if not aRecording then begin
    Context.Lock.Acquire;
   end;
   try

    // Allocate all device copies before recording, a device short of memory gets no snapshot.
    for Index:=0 to length(aStates)-1 do begin
     Item:=@result.fCopies[Index];
     Bytes:=Item^.Count*SizeOf(TPasLLMFloat);
     if (Bytes>0) and assigned(DeviceState(aStates[Index].Values)) then begin
      if Context.CanCacheDeviceBuffer(Bytes) then begin
       Item^.Device:=Context.TryAllocateDeviceBuffer(Bytes);
      end;
      if not assigned(Item^.Device) then begin
       Failed:=true;
       break;
      end;
      inc(result.fDeviceBytes,Bytes);
     end;
    end;

    // Within a block the subsequent row may overwrite the live state in the same submission.
    if (not Failed) and (result.fDeviceBytes>0) then begin
     if not aRecording then begin
      GPU.BeginKernelBatch;
     end;
     try
      for Index:=0 to length(aStates)-1 do begin
       Item:=@result.fCopies[Index];
       if assigned(Item^.Device) then begin
        GPU.RecordCopy(DeviceState(aStates[Index].Values),Item^.Device,0,0,Item^.Count*SizeOf(TPasLLMFloat),aRecording);
       end;
      end;
     except
      if not aRecording then begin
       GPU.EndKernelBatch(false);
      end;
      raise;
     end;
     if not aRecording then begin
      GPU.EndKernelBatch(true);
     end;
    end;

   finally
    if not aRecording then begin
     Context.Lock.Release;
    end;
   end;
   if Failed then begin
    FreeAndNil(result);
    exit;
   end;
  end;

  fSnapshots.Add(result);
 except
  FreeAndNil(result);
  raise;
 end;

end;

procedure TPasLLMLanguageWeights.RestoreStates(const aSnapshot:TPasLLMLanguageSnapshot;const aStates:TPasLLMLanguageStates);
var Index:TPasLLMInt32;
    Item:PPasLLMLanguageStateCopy;
    Target:TPasLLMGPUBuffer;
    Bytes:TPasLLMSizeInt;
    GPU:TPasLLMBackendGPU;
    Context:TPasLLMGPUContext;
    Copies:boolean;
begin

 if (not aSnapshot.fValid) or (aSnapshot.fWeights<>self) or (length(aStates)<>length(aSnapshot.fCopies)) then begin
  raise EInvalidOperation.Create('Language snapshot of another decoder state');
 end;
 for Index:=0 to length(aStates)-1 do begin
  if length(aStates[Index].Values)<aSnapshot.fCopies[Index].Count then begin
   raise ERangeError.Create('Language snapshot exceeds a decoder state');
  end;
 end;

 // Without a device every copy is on the host.
 if not (fOps is TPasLLMCondLayersGPU) then begin
  for Index:=0 to length(aStates)-1 do begin
   Item:=@aSnapshot.fCopies[Index];
   if Item^.Count>0 then begin
    Move(Item^.Host[0],pointer(aStates[Index].Values)^,Item^.Count*SizeOf(TPasLLMFloat));
   end;
  end;
  exit;
 end;

 GPU:=TPasLLMCondLayersGPU(fOps).Backend;
 Context:=GPU.GPUContext;
 Context.Lock.Acquire;
 try

  // Each copy goes to where the state lives now, transfers between host and device first.
  Copies:=false;
  for Index:=0 to length(aStates)-1 do begin
   Item:=@aSnapshot.fCopies[Index];
   Bytes:=Item^.Count*SizeOf(TPasLLMFloat);
   if Bytes>0 then begin
    Target:=DeviceState(aStates[Index].Values);
    if assigned(Target) then begin
     if assigned(Item^.Device) then begin
      Copies:=true;
     end else begin
      Context.WriteBuffer(Target,0,pointer(Item^.Host),Bytes);
     end;
    end else if assigned(Item^.Device) then begin
     Context.ReadBuffer(Item^.Device,0,pointer(aStates[Index].Values),Bytes);
    end else begin
     Move(Item^.Host[0],pointer(aStates[Index].Values)^,Bytes);
    end;
   end;
  end;

  // One submission for the copies from device to device.
  if Copies then begin
   GPU.BeginKernelBatch;
   try
    for Index:=0 to length(aStates)-1 do begin
     Item:=@aSnapshot.fCopies[Index];
     Target:=DeviceState(aStates[Index].Values);
     if assigned(Target) and assigned(Item^.Device) and (Item^.Count>0) then begin
      GPU.RecordCopy(Item^.Device,Target,0,0,Item^.Count*SizeOf(TPasLLMFloat),false);
     end;
    end;
   except
    GPU.EndKernelBatch(false);
    raise;
   end;
   GPU.EndKernelBatch(true);
  end;

 finally
  Context.Lock.Release;
 end;

end;

procedure EnsureBuffer(const aContext:TPasLLMGPUContext;var aBuffer:TPasLLMGPUBuffer;
                       const aSize:TPasLLMSizeInt;const aUsage:TPasLLMGPUBufferUsage);
begin
 if (not assigned(aBuffer)) or (aBuffer.Size<TPasLLMSizeUInt(aSize)) then begin
  FreeAndNil(aBuffer);
  aBuffer:=aContext.AllocateBuffer(aSize,aUsage);
 end;
end;

function TPasLLMLanguageWeights.GetVectorInput:TPasLLMGPUBuffer;
begin
 result:=fVectorInputs[0];
end;

// Preserve the smaller buffer for the ordinary path if the larger fused batch cannot fit.
function TryEnsureBuffer(const aContext:TPasLLMGPUContext;var aBuffer:TPasLLMGPUBuffer;
                         const aSize:TPasLLMSizeInt;const aUsage:TPasLLMGPUBufferUsage):boolean;
var Replacement:TPasLLMGPUBuffer;
begin

 if (not assigned(aBuffer)) or (aBuffer.Size<TPasLLMSizeUInt(aSize)) then begin
  Replacement:=aContext.TryAllocateBuffer(aSize,aUsage);
  if not assigned(Replacement) then begin
   result:=false;
   exit;
  end;
  FreeAndNil(aBuffer);
  aBuffer:=Replacement;
 end;
 result:=true;

end;

function TPasLLMLanguageWeights.TryPrepareReadback(const aContext:TPasLLMGPUContext;const aFloats:TPasLLMInt32):boolean;
begin
 result:=TryEnsureBuffer(aContext,fVectorOutput,TPasLLMSizeInt(aFloats)*SizeOf(TPasLLMFloat),TPasLLMGPUBufferUsage.ReadBack);
end;

// Keep distinct upload buffers available throughout a batch of projections.
function TPasLLMLanguageWeights.PrepareUpload(const aContext:TPasLLMGPUContext;const aSlot:TPasLLMInt32;
                                             const aBytes:TPasLLMSizeInt;const aOptional:boolean):TPasLLMGPUBuffer;
begin

 if (aSlot<0) or (aSlot>=length(fVectorInputs)) then begin
  raise ERangeError.Create('Invalid language input vector slot');
 end;

 if aOptional then begin
  if not TryEnsureBuffer(aContext,fVectorInputs[aSlot],aBytes,TPasLLMGPUBufferUsage.Upload) then begin
   result:=nil;
   exit;
  end;
 end else begin
  EnsureBuffer(aContext,fVectorInputs[aSlot],aBytes,TPasLLMGPUBufferUsage.Upload);
 end;
 result:=fVectorInputs[aSlot];

end;

function TPasLLMLanguageWeights.UploadVector(const aContext:TPasLLMGPUContext;const aSlot:TPasLLMInt32;
                                            const aInput:TPasLLMFloatDynamicArray;const aOptional:boolean):TPasLLMGPUBuffer;
var Bytes:TPasLLMSizeInt;
begin

 Bytes:=length(aInput)*SizeOf(TPasLLMFloat);
 result:=PrepareUpload(aContext,aSlot,Bytes,aOptional);
 if assigned(result) then begin
  aContext.WriteBuffer(result,0,pointer(aInput),Bytes);
 end;

end;

procedure TPasLLMLanguageWeights.PrepareVectors(const aContext:TPasLLMGPUContext;const aInput,aOutput:TPasLLMFloatDynamicArray);
begin
 EnsureBuffer(aContext,fVectorOutput,length(aOutput)*SizeOf(TPasLLMFloat),TPasLLMGPUBufferUsage.ReadBack);
 UploadVector(aContext,0,aInput);
end;

// Each group reads at most 32 keys. Reserve the largest row count of a batch before recording it.
function TPasLLMLanguageWeights.AttentionTiles(const aContext:TPasLLMGPUContext;const aRows,aWidth,aHeads:TPasLLMInt32):TPasLLMGPUBuffer;
var Count:TPasLLMInt32;
    Floats:TPasLLMInt64;
begin

 result:=nil;
 if (aRows>=128) and (aWidth>0) and (aWidth<=512) and (aHeads>0) and (aHeads<=65535) and
    (TGUSLCapability.SubgroupShuffle in aContext.Capabilities) and
    (TGUSLCapability.SubgroupArithmetic in aContext.Capabilities) then begin
  Count:=1+((aRows-1) div 32);
  Floats:=(TPasLLMInt64(Count)*aHeads)*(aWidth+2);
  if (Count<=65535) and (Floats<=(8 shl 20)) and
     (TPasLLMUInt64(Floats)*SizeOf(TPasLLMFloat)<=aContext.MaximumStorageBufferRange) then begin
   result:=Scratch(aContext,17,Floats,true);
  end;
 end;

end;

// Each tile carries its own maximum and unnormalized total. The merge rescales both before division.
procedure PasLLMRecordAttentionTiles(const aGPU:TPasLLMBackendGPU;const aQuery,aKeys,aValues,aOutput,aTiles:TPasLLMGPUBuffer;
                                    const aRows,aWidth,aHeads,aKVHeads,aIndicesOffset:TPasLLMInt32);
var Context:TPasLLMGPUContext;
    Count,Stride:TPasLLMInt32;
    Attend:TPasLLMGPUKernel;
begin

 Context:=aGPU.GPUContext;
 Count:=1+((aRows-1) div 32);
 Stride:=aWidth*aKVHeads;
 Attend:=Context.GetKernel('attention',['groupSize','tiled','indexedKeys'],[128,1,ord(aIndicesOffset>0)]);
 aGPU.RecordKernel(Attend,[aQuery,aKeys,aValues,aTiles],
                   ['headDim','queryHeads','keyValueHeads','position','maximumSequenceLength','causal','columns','kStride','vStride','indicesOffset'],
                   [aWidth,aHeads,aKVHeads,aRows-1,aRows,1,1,Stride,Stride,aIndicesOffset],aHeads,1,Count);
 aGPU.RecordKernel(Context.GetKernel('attentionmerge',[],[]),[aTiles,aOutput],
                   ['headDim','heads','count'],[aWidth,aHeads,Count],aHeads);

end;

function TPasLLMLanguageWeights.Scratch(const aContext:TPasLLMGPUContext;const aSlot,aFloats:TPasLLMInt32;
                                        const aOptional:boolean):TPasLLMGPUBuffer;
var Bytes:TPasLLMSizeInt;
    Replacement:TPasLLMGPUBuffer;
begin

 if (aSlot<0) or (aSlot>high(fScratch)) then begin
  raise ERangeError.Create('Invalid language device workspace slot');
 end;
 Bytes:=TPasLLMSizeInt(aFloats)*SizeOf(TPasLLMFloat);

 // A growing attention workspace can fall back to the host when device memory is exhausted.
 if aOptional then begin
  if (not assigned(fScratch[aSlot])) or (fScratch[aSlot].Size<TPasLLMSizeUInt(Bytes)) then begin

   // Keep the smaller workspace available for subsequent single-token projections.
   if not aContext.CanCacheDeviceBuffer(Bytes) then begin
    result:=nil;
    exit;
   end;
   Replacement:=aContext.TryAllocateDeviceBuffer(Bytes);
   if not assigned(Replacement) then begin
    result:=nil;
    exit;
   end;

   FreeAndNil(fScratch[aSlot]);
   fScratch[aSlot]:=Replacement;

  end;
 end else begin
  EnsureBuffer(aContext,fScratch[aSlot],Bytes,TPasLLMGPUBufferUsage.DeviceLocal);
 end;
 result:=fScratch[aSlot];

end;

function TPasLLMLanguageWeights.CachedMatrix(const aName:string):TPasLLMPackedMatrix;
var Layer,Separator,Index,Expert:TPasLLMInt32;
    Banks:TPasLLMPackedExpertBanks;
    Name:string;
begin

 if fMatrices.TryGet(aName,result) then begin
  exit;
 end;

 result:=nil;
 Separator:=pos('#',aName);
 if Separator=0 then begin
  exit;
 end;
 Layer:=LayerNumber(aName);
 if (Layer<0) or (Layer>=length(fBankLayers)) then begin
  exit;
 end;
 Banks:=fBankLayers[Layer].Banks;
 if not assigned(Banks) then begin
  exit;
 end;

 Name:=copy(aName,1,Separator-1);
 Expert:=StrToIntDef(copy(aName,Separator+1,length(aName)),-1);
 for Index:=0 to length(Banks.fMatrices)-1 do begin
  if (Name=Banks.fMatrices[Index].Name) and (Expert>=0) and (Expert<length(Banks.fMatrices[Index].Views)) then begin
   result:=Banks.fMatrices[Index].Views[Expert];
   exit;
  end;
 end;

end;

function DenseTileKey(const aName:string;const aFirst,aCount:TPasLLMInt64):string;
begin
 result:=((aName+'/'+IntToStr(aFirst))+'/')+IntToStr(aCount);
end;

// Only a complete FP32 tile can be bound directly as a dense matrix.
function TPasLLMLanguageWeights.CachedDenseMatrix(const aName:string;const aWidth:TPasLLMInt32;out aRows:TPasLLMInt32):TPasLLMGPUBuffer;
var Dims:TPasLLMSafeTensorsShape;
    Matrix:TPasLLMPackedMatrix;
begin

 result:=nil;
 aRows:=0;
 if fStats.DenseBytes=0 then begin
  exit;
 end;

 Dims:=Shape(aName);
 if (length(Dims)<>2) or (Dims[1]<>aWidth) or (Dims[0]<1) or (Dims[0]>high(TPasLLMInt32)) then begin
  exit;
 end;

 // A single unpermuted GGUF F32 tile already has the layout of a dense projection.
 if fMatrices.TryGet(aName,Matrix) and (Matrix.fBlockBytes=SizeOf(TPasLLMFloat)) and (Matrix.fBlocks=aWidth) and
    (Matrix.Width=aWidth) and (Matrix.Rows=Dims[0]) and (Matrix.fWeightRow=0) and (not Matrix.PermutedHeads) and
    (length(Matrix.Tiles)=1) then begin
  aRows:=Matrix.Rows;
  result:=Matrix.Tiles[0];
  exit;
 end;

 if fDense.TryGet(DenseTileKey(aName,0,Dims[0]*aWidth),result) then begin
  aRows:=Dims[0];
 end else begin
  result:=nil;
 end;

end;

procedure TPasLLMLanguageWeights.CountResident(const aTiles:TPasLLMInt32);
begin
 inc(fStats.GPUProjections,aTiles);
 inc(fStats.DenseHits,aTiles);
end;

procedure TPasLLMLanguageWeights.CountExpertBankBatch;
begin
 inc(fStats.ExpertBankBatches);
end;

function TPasLLMLanguageWeights.TryGatedMLP(const aPrefix:string;const aInput:TPasLLMFloatDynamicArray;
                                          out aOutput:TPasLLMFloatDynamicArray;const aPositions:TPasLLMInt32):boolean;
begin
 result:=TryGatedMLP(aPrefix+'gate_proj.weight',aPrefix+'up_proj.weight',aPrefix+'down_proj.weight',aInput,aOutput,aPositions);
end;

function TPasLLMLanguageWeights.TryGatedMLP(const aGateName,aUpName,aDownName:string;const aInput:TPasLLMFloatDynamicArray;
                                           out aOutput:TPasLLMFloatDynamicArray;const aPositions:TPasLLMInt32):boolean;
var Gate,Up,Down:TPasLLMPackedMatrix;
    GPU:TPasLLMBackendGPU;
    Context:TPasLLMGPUContext;
    Activate:TPasLLMGPUKernel;
    GateBuffer,UpBuffer:TPasLLMGPUBuffer;
    Count:TPasLLMInt32;
begin

 result:=false;
 GPU:=DeviceForLayer(aGateName);
 if (not assigned(GPU)) or (not fMatrices.TryGet(aGateName,Gate)) or
    (not fMatrices.TryGet(aUpName,Up)) or (not fMatrices.TryGet(aDownName,Down)) then begin
  exit;
 end;
 if (aPositions<1) or (aPositions>65535) or ((TPasLLMInt64(Gate.Width)*aPositions)<>length(aInput)) or
    (Up.Width<>Gate.Width) or (Up.Rows<>Gate.Rows) or (Down.Width<>Gate.Rows) then begin
  exit;
 end;

 // The two projections, SwiGLU and the output projection share device-local intermediate vectors.
 Context:=GPU.GPUContext;
 if (TPasLLMUInt64(max(Gate.Width,max(Gate.Rows,Down.Rows)))*TPasLLMUInt32(aPositions))>
    min(TPasLLMUInt64(high(TPasLLMInt32)),min(TPasLLMUInt64(high(TPasLLMSizeInt)),Context.MaximumStorageBufferRange) div sizeof(TPasLLMFloat)) then begin
  exit;
 end;
 Count:=Gate.Rows*aPositions;
 Context.Lock.Acquire;
 try

  // Keep the ordinary projections available if the two intermediate vectors do not fit.
  GateBuffer:=Scratch(Context,0,Count,true);
  UpBuffer:=Scratch(Context,1,Count,true);
  if (not assigned(GateBuffer)) or (not assigned(UpBuffer)) or (not TryPrepareReadback(Context,Down.Rows*aPositions)) then begin
   exit;
  end;
  if not assigned(UploadVector(Context,0,aInput,true)) then begin
   exit;
  end;

  Activate:=Context.GetKernel('gated',[],[]);

  GPU.BeginKernelBatch;
  try
   if aPositions=1 then begin
    Gate.RecordProjection(GPU,Gate.ProjectionKernel(Context),VectorInput,GateBuffer,0,false);
    Up.RecordProjection(GPU,Up.ProjectionKernel(Context),VectorInput,UpBuffer);
   end else begin
    Gate.RecordRows(GPU,VectorInput,GateBuffer,aPositions,0,Gate.Rows,false);
    Up.RecordRows(GPU,VectorInput,UpBuffer,aPositions,0,Up.Rows);
   end;
   GPU.RecordKernel(Activate,[GateBuffer,UpBuffer,GateBuffer],['rows','count','aCount1','aCount2','bCount1','bCount2','yCount1','yCount2'],
                    [1,Count,1,1,1,1,1,1],min(65535,1+((Count-1) div 256)));
   if aPositions=1 then begin
    Down.RecordProjection(GPU,Down.ProjectionKernel(Context),GateBuffer,fVectorOutput);
   end else begin
    Down.RecordRows(GPU,GateBuffer,fVectorOutput,aPositions,0,Down.Rows);
   end;
  except
   GPU.EndKernelBatch(false);
   raise;
  end;
  GPU.EndKernelBatch(true);

  SetLength(aOutput,Down.Rows*aPositions);
  Context.ReadBuffer(fVectorOutput,0,pointer(aOutput),length(aOutput)*SizeOf(TPasLLMFloat));
  CountResident(length(Gate.Tiles)+length(Up.Tiles)+length(Down.Tiles));
  result:=true;
 finally
  Context.Lock.Release;
 end;

end;

// Copy the existing prefix on the device before publishing either replacement.
function TPasLLMLanguageWeights.TryGrowKV(const aGPU:TPasLLMBackendGPU;var aKeys,aValues:TPasLLMFloatDynamicArray;
                                         const aCount,aUsed:TPasLLMSizeInt):boolean;
var NewKeys,NewValues:TPasLLMFloatDynamicArray;
    OldK,OldV,K,V:TPasLLMGPUBuffer;
    Context:TPasLLMGPUContext;
begin

 result:=false;
 Context:=aGPU.GPUContext;
 if (aUsed<=0) or (aUsed>aCount) or (aUsed>length(aKeys)) or (aUsed>length(aValues)) or
    (TPasLLMUInt64(aCount)>high(TPasLLMUInt32)) or
    ((TPasLLMUInt64(aCount)*SizeOf(TPasLLMFloat))>Context.MaximumStorageBufferRange) then begin
  exit;
 end;

 SetLength(NewKeys,aCount);
 SetLength(NewValues,aCount);
 try
  Context.Lock.Acquire;
  try

   // Keep the old pair available if only one of the larger buffers fits.
   OldK:=StateBuffer(Context,aKeys);
   OldV:=StateBuffer(Context,aValues);
   if (not assigned(OldK)) or (not assigned(OldV)) then begin
    exit;
   end;
   K:=StateBuffer(Context,NewKeys,true,false);
   V:=StateBuffer(Context,NewValues,true,false);
   if (not assigned(K)) or (not assigned(V)) then begin
    exit;
   end;

   aGPU.DispatchKernel('inklingcachegrow',[OldK,OldV,K,V],['used','count'],[aUsed,aCount],
                       min(65535,1+((aCount-1) div 256)));

  finally
   Context.Lock.Release;
  end;

  ReleaseState(aKeys);
  ReleaseState(aValues);
  aKeys:=NewKeys;
  aValues:=NewValues;
  result:=true;

 finally
  if not result then begin
   ReleaseState(NewKeys);
   ReleaseState(NewValues);
  end;
 end;

end;

function TPasLLMLanguageWeights.StateBuffer(const aContext:TPasLLMGPUContext;const aMemory:TPasLLMFloatDynamicArray;
                                           const aMutable,aUpload:boolean;const aReserveLimit:TPasLLMUInt64):TPasLLMGPUBuffer;
var Index:TPasLLMInt32;
    State:TPasLLMRecurrentState;
    Bytes:TPasLLMSizeInt;
begin

 for Index:=0 to fStates.Count-1 do begin
  State:=TPasLLMRecurrentState(fStates[Index]);
  if pointer(State.fHost)=pointer(aMemory) then begin
   result:=State.fBuffer;
   exit;
  end;
 end;

 Bytes:=length(aMemory)*SizeOf(TPasLLMFloat);
 if not aContext.CanCacheDeviceBuffer(Bytes,aReserveLimit) then begin
  result:=nil;
  exit;
 end;

 State:=TPasLLMRecurrentState.Create(aMemory,aMutable);
 try
  State.fBuffer:=aContext.TryAllocateDeviceBuffer(Bytes);
  if not assigned(State.fBuffer) then begin
   result:=nil;
   exit;
  end;
  if aUpload then begin
   aContext.WriteBuffer(State.fBuffer,0,pointer(aMemory),Bytes);
  end;
  fStates.Add(State);
  result:=State.fBuffer;
  State:=nil;
 finally
  FreeAndNil(State);
 end;

end;

function TPasLLMLanguageWeights.RunRecurrent(const aDevice:TPasLLMBackendGPU;const aKernel:TPasLLMUTF8String;
                                            const aInput,aMemory,aOutput:TPasLLMFloatDynamicArray;const aNames:array of TPasLLMUTF8String;
                                            const aValues:array of TPasLLMUInt32;const aGroupsX,aGroupsY:TPasLLMUInt32):boolean;
var Context:TPasLLMGPUContext;
    State:TPasLLMGPUBuffer;
begin

 Context:=aDevice.GPUContext;
 Context.Lock.Acquire;
 try
  State:=StateBuffer(Context,aMemory);
  if not assigned(State) then begin
   result:=false;
   exit;
  end;
  PrepareVectors(Context,aInput,aOutput);
  aDevice.DispatchKernel(aKernel,[VectorInput,State,fVectorOutput],aNames,aValues,aGroupsX,aGroupsY);
  Context.ReadBuffer(fVectorOutput,0,pointer(aOutput),length(aOutput)*SizeOf(TPasLLMFloat));
  result:=true;
 finally
  Context.Lock.Release;
 end;

end;

// Leave space for activations and KV state when caching weights in their GGUF representation.
function AutomaticDenseCacheLimit(const aContext:TPasLLMGPUContext):TPasLLMInt64;
var Capacity:TPasLLMUInt64;
begin
 Capacity:=aContext.DeviceMemoryBytes;
 result:=Capacity-min(Capacity div 4,TPasLLMUInt64(2) shl 30);
end;

// Admit both banks under the same lock and budget as the individual packed projections.
function TPasLLMLanguageWeights.PrepareExpertBanks(const aContext:TPasLLMGPUContext;const aLayer,aWidth,aExperts:TPasLLMInt32;
                                                   const aGate,aDown:string;const aUp:string):TPasLLMPackedExpertBanks;
var Banks:TPasLLMPackedExpertBanks;
    Bank:PPasLLMPackedExpertBank;
    Tensors:array[0..2] of TPasLLMGGUFTensor;
    Tensor:TPasLLMGGUFTensor;
    Locks:array[0..2] of TCriticalSection;
    Tile:TPasLLMPackedTiles;
    Data:TPasLLMUInt8DynamicArray;
    Index,Expert,Depth,BlockSize,Count,MatrixCount,Inner:TPasLLMInt32;
    Bytes,Limit,Offset:TPasLLMInt64;
    Key,GatePrefix,DownPrefix,UpPrefix:string;
begin

 result:=nil;
 if (not fGGUF) or (fPlacement<>TPasLLMLanguagePlacement.Layers) or (aLayer<0) or (aLayer>=fDepth) or
    (aExperts<1) or (aExperts>256) or ((aUp='') and (aExperts>128)) then begin
  exit;
 end;
 if (not (fOps is TPasLLMCondLayersGPU)) or (TPasLLMCondLayersGPU(fOps).Backend.GPUContext<>aContext) or
    (not TPasLLMOffload.UsesDevice(aLayer,fDepth,fDeviceLayers)) or (aContext.MaximumStorageBufferRange=0) then begin
  exit;
 end;
 if length(fBankLayers)=0 then begin
  SetLength(fBankLayers,fDepth);
 end;
 if fBankLayers[aLayer].Checked then begin
  Banks:=fBankLayers[aLayer].Banks;
  if assigned(Banks) and (Banks.fMatrices[0].Name=aGate) and (Banks.fMatrices[1].Name=aDown) and
     (Banks.fMatrices[2].Name=aUp) then begin
   result:=Banks;
  end;
  exit;
 end;
 fBankLayers[aLayer].Checked:=true;

 Limit:=fDenseBudget;
 if fAutoDenseCache then begin
  Limit:=AutomaticDenseCacheLimit(aContext);
 end;
 if Limit<=fStats.DenseBytes then begin
  exit;
 end;

 // A previously streamed expert can own only its last tile if the other tiles exceeded the budget.
 GatePrefix:='gguf/'+aGate+'#';
 DownPrefix:='gguf/'+aDown+'#';
 UpPrefix:='gguf/'+aUp+'#';
 for Key in fDense.Keys do begin
  if (pos(GatePrefix,Key)=1) or (pos(DownPrefix,Key)=1) or ((aUp<>'') and (pos(UpPrefix,Key)=1)) then begin
   exit;
  end;
 end;

 Banks:=TPasLLMPackedExpertBanks.Create;
 try
  Banks.fMatrices[0].Name:=aGate;
  Banks.fMatrices[1].Name:=aDown;
  Banks.fMatrices[2].Name:=aUp;
  MatrixCount:=2+ord(aUp<>'');
  Inner:=0;
  Bytes:=0;

  // Check descriptor ranges and model shapes before allocating any buffers.
  for Index:=0 to MatrixCount-1 do begin

   Bank:=@Banks.fMatrices[Index];
   Tensor:=PackedSource(Bank^.Name,Locks[Index]);
   Tensors[Index]:=Tensor;
   if not assigned(Tensor) then begin
    exit;
   end;
   if ((aUp='') and (Tensor.GGMLType<>TPasLLMGGMLType.NVFP4)) or
      ((aUp<>'') and (not (Tensor.GGMLType in [TPasLLMGGMLType.F32,TPasLLMGGMLType.BF16,TPasLLMGGMLType.Q8_0,
                                               TPasLLMGGMLType.IQ4_XS,TPasLLMGGMLType.Q4_K,TPasLLMGGMLType.Q5_K,TPasLLMGGMLType.Q6_K]))) or
      (Tensor.CountDimensions<>3) or (Tensor.Dimensions[2]<>aExperts) or
      (Tensor.Dimensions[0]<1) or (Tensor.Dimensions[0]>65535) or (Tensor.Dimensions[1]<1) or (Tensor.Dimensions[1]>65535) or
      (Tensor.DataSize<1) or (Tensor.DataSize>high(TPasLLMInt32)) or (TPasLLMUInt64(Tensor.DataSize)>aContext.MaximumStorageBufferRange) then begin
    exit;
   end;

   Depth:=Tensor.Dimensions[0];
   Bank^.Rows:=Tensor.Dimensions[1];
   BlockSize:=TPasLLMGGUF.GGMLTypeBlockSize(Tensor.GGMLType);
   Bank^.Blocks:=Depth div BlockSize;
   Bank^.BlockBytes:=TPasLLMGGUF.GGMLTypeSize(Tensor.GGMLType);
   if ((Depth mod BlockSize)<>0) or ((Depth mod 4)<>0) or
      ((Tensor.DataSize mod 4)<>0) or (Tensor.DataSize<>(((Int64(aExperts)*Bank^.Rows)*Bank^.Blocks)*Bank^.BlockBytes)) then begin
    exit;
   end;
   inc(Bytes,Tensor.DataSize);

   if Index=0 then begin
    if (Depth<>aWidth) or ((aUp='') and odd(Bank^.Rows)) then begin
     exit;
    end;
    Inner:=Bank^.Rows div (1+ord(aUp=''));
   end else if ((Index=1) and ((Depth<>Inner) or (Bank^.Rows<>aWidth))) or
               ((Index=2) and ((Depth<>aWidth) or (Bank^.Rows<>Inner))) then begin
    exit;
   end;

  end;

  if (Bytes>(Limit-fStats.DenseBytes)) or (not aContext.CanCacheDeviceBuffer(Bytes)) then begin
   exit;
  end;
  // Keep room for the remaining layers, vocabulary projection and growing verification workspace.
  if (aUp<>'') and (((Bytes+fStats.ExpertBankBytes)>(Limit div 2)) or
                     (not aContext.CanCacheDeviceBuffer((Bytes*2)+fStats.ExpertBankBytes))) then begin
   exit;
  end;
  for Index:=0 to MatrixCount-1 do begin
   Banks.fMatrices[Index].Buffer:=aContext.TryAllocateDeviceBuffer(Tensors[Index].DataSize);
   if not assigned(Banks.fMatrices[Index].Buffer) then begin
    exit;
   end;
  end;

  // Each ordinary expert descriptor addresses its own rows in the same allocation.
  SetLength(Data,4 shl 20);
  for Index:=0 to MatrixCount-1 do begin
   Bank:=@Banks.fMatrices[Index];
   Offset:=0;
   while Offset<Tensors[Index].DataSize do begin
    Count:=min(Int64(length(Data)),Tensors[Index].DataSize-Offset);
    Locks[Index].Acquire;
    try
     Tensors[Index].ReadDataRange(Offset,Count,pointer(Data));
    finally
     Locks[Index].Release;
    end;
    aContext.WriteBuffer(Bank^.Buffer,Offset,pointer(Data),Count);
    inc(Offset,Count);
   end;

   Tile:=[Bank^.Buffer];
   SetLength(Bank^.Views,aExperts);
   for Expert:=0 to aExperts-1 do begin
    Bank^.Views[Expert]:=TPasLLMPackedMatrix.Create(Tensors[Index].Dimensions[0],Bank^.Rows,Bank^.Rows,
                                                    Bank^.Blocks,Bank^.BlockBytes,false,Tile);
    Bank^.Views[Expert].fWeightRow:=Expert*Bank^.Rows;
   end;
  end;

  fBankLayers[aLayer].Banks:=Banks;
  result:=Banks;
  Banks:=nil;
  inc(fStats.DenseBytes,Bytes);
  inc(fStats.ExpertBankBytes,Bytes);
 finally
  FreeAndNil(Banks);
 end;

end;

function TPasLLMLanguageWeights.ProjectTile(const aName:string;const aExpert,aWidth:integer;const aInput:TPasLLMFloatDynamicArray;
                                            const aFirst,aCount:Int64;const aRead:TPasLLMLanguageTileReader;
                                            const aSoftCap:TPasLLMFloat):TPasLLMFloatDynamicArray;
var Ops:TPasLLMCondLayers;
    GPU:TPasLLMCondLayersGPU;
    Resident:TPasLLMGPUBuffer;
    Entry,Other:TExpertTile;
    Index,Oldest:integer;
    Slot:cardinal;
    Key:string;
    Bytes,Limit:TPasLLMInt64;
    Values:TPasLLMFloatDynamicArray;
    X,W:TPasLLMCondTensor;
begin

 Ops:=fOps;
 if not TPasLLMOffload.UsesDevice(PlacementLayer(aName,fDepth),fDepth,fDeviceLayers) then begin
  Ops:=fHost;
 end;
 Entry:=nil;
 Resident:=nil;
 Bytes:=aCount*SizeOf(TPasLLMFloat);
 Key:='';
 if (aExpert<0) and (Ops is TPasLLMCondLayersGPU) and (fDenseBudget>0) then begin
  Key:=DenseTileKey(aName,aFirst,aCount);
  if fDense.TryGet(Key,Resident) then begin
   inc(fStats.DenseHits);
  end;
 end;

 if (aExpert>=0) and (fPlacement=TPasLLMLanguagePlacement.Tiered) then begin

  // Only repeated routed tiles enter the bounded cache. Cold expert misses run on the CPU.
  inc(fClock);
  Key:=aName+'/'+IntToStr(aFirst)+'/'+IntToStr(aCount);
  for Index:=0 to fEntries.Count-1 do begin
   Other:=TExpertTile(fEntries[Index]);
   if Other.Key=Key then begin
    Entry:=Other;
    break;
   end;
  end;

  if assigned(Entry) then begin
   inc(fStats.ExpertHits);
  end else begin
   inc(fStats.ExpertMisses);
   Slot:=0;
   for Index:=1 to length(Key) do begin
    Slot:=((Slot*31)+ord(Key[Index])) and high(fSeen);
   end;
   if (fSeen[Slot]=Key) and (Bytes<=fBudget) then begin
    while fStats.ExpertBytes>fBudget-Bytes do begin
     Oldest:=0;
     for Index:=1 to fEntries.Count-1 do begin
      if TExpertTile(fEntries[Index]).LastUse<TExpertTile(fEntries[Oldest]).LastUse then begin
       Oldest:=Index;
      end;
     end;
     Drop(Oldest);
    end;

    Values:=aRead(aName,aFirst,aCount);
    Entry:=TExpertTile.Create;
    Entry.Key:=Key;
    Entry.Values:=Values;
    fEntries.Add(Entry);
    inc(fStats.ExpertBytes,Bytes);
   end else begin
    Ops:=fHost;
    fSeen[Slot]:=Key;
   end;
  end;
 end;

 if assigned(Entry) then begin
  Entry.LastUse:=fClock;
  Values:=Entry.Values;
 end else if not assigned(Resident) then begin
  Values:=aRead(aName,aFirst,aCount);
 end;
 Ops.BeginLayer;
 try
  X:=Ops.Load(aInput,aWidth);
  if Ops is TPasLLMCondLayersGPU then begin
   inc(fStats.GPUProjections);
   GPU:=TPasLLMCondLayersGPU(Ops);

   // Keep the first eligible dense tiles on the device. A sweep across a large model cannot evict them.
   if (aExpert<0) and (Key<>'') and (not assigned(Resident)) then begin

    // Native FP32 tiles share the packed weight budget. Expanded tiles keep their smaller limit.
    Limit:=fDenseBudget;
    if fAutoDenseCache and fGGUF and (DataType(aName)='F32') then begin
     Limit:=AutomaticDenseCacheLimit(GPU.Backend.GPUContext);
    end;

    if (Bytes<=(Limit-fStats.DenseBytes)) and GPU.Backend.GPUContext.CanCacheDeviceBuffer(Bytes) then begin
     Resident:=GPU.Backend.GPUContext.TryAllocateDeviceBuffer(Bytes);
    end;

    if assigned(Resident) then begin
     try
      GPU.Backend.GPUContext.WriteBuffer(Resident,0,pointer(Values),Bytes);
      fDense.Add(Key,Resident);
     except
      Resident.Free;
      raise;
     end;
     inc(fStats.DenseBytes,Bytes);
    end;
   end;
   if assigned(Resident) then begin
    W:=Default(TPasLLMCondTensor);
    W.Width:=aWidth;
    W.Rows:=aCount div aWidth;
    W.Buffer:=Resident;
   end else begin
    W:=GPU.LoadWeight(Values,aWidth,Entry);
   end;
   if X.Rows=1 then begin
    result:=Ops.Read(GPU.ProjectVector(X,W,aSoftCap));
   end else begin
    result:=Ops.Read(Ops.Project(X,W));
   end;
  end else begin
   inc(fStats.CPUProjections);
   W:=Ops.Load(Values,aWidth);
   result:=Ops.Read(Ops.Project(X,W));

   // CPU placement applies the same cap to the completed dot products.
   if aSoftCap>0.0 then begin
    Activate(pointer(result),length(result),TPasLLMActivation.SoftCap,aSoftCap);
   end;
  end;
 finally
  Ops.EndLayer;
 end;

end;

function TPasLLMLanguageWeights.Read(const aName:string):TPasLLMFloatDynamicArray;
var Dims:TPasLLMSafeTensorsShape;
    Count:TPasLLMInt64;
    Index:TPasLLMInt32;
begin

 Dims:=Shape(aName);
 Count:=1;
 for Index:=0 to length(Dims)-1 do begin
  if (Dims[Index]<1) or (Count>((High(TPasLLMSizeInt) div SizeOf(TPasLLMFloat)) div Dims[Index])) then begin
   raise ERangeError.Create('Tensor exceeds addressable memory: '+aName);
  end;
  Count:=Count*Dims[Index];
 end;

 result:=Slice(aName,0,Count);

end;

function TPasLLMLanguageWeights.TryPackedVector(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aRows,aExpert:TPasLLMInt32;
                                                const aSoftCap:TPasLLMFloat;out aOutput:TPasLLMFloatDynamicArray):boolean;
begin
 result:=false;
end;

function TPasLLMLanguageWeights.TryPackedRows(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aWidth,aRows:TPasLLMInt32;
                                              out aOutput:TPasLLMFloatDynamicArray):boolean;
begin
 result:=false;
end;

// Run a single-token projection from the checkpoint's packed rows. Only one upload tile needs host memory.
function TPasLLMLanguageWeights.ProjectPackedGGUF(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aRows:TPasLLMInt32;
                                                  const aTensor:TPasLLMGGUFTensor;const aBase:TPasLLMInt64;const aPermutedHeads:boolean;
                                                  const aLock:TCriticalSection;const aSoftCap:TPasLLMFloat):TPasLLMFloatDynamicArray;
var GPU:TPasLLMBackendGPU;
    Context:TPasLLMGPUContext;
    Kernel:TPasLLMGPUKernel;
    Weight,Temporary:TPasLLMGPUBuffer;
    Matrix:TPasLLMPackedMatrix;
    ResidentTiles:TPasLLMPackedTiles;
    Recording:boolean;
    Blocks,BlockSize,BlockBytes,First,Count,TileRows,HeaderBytes:TPasLLMInt32;
    RowBytes,Limit,Bytes,AlignedBytes:TPasLLMInt64;
    Raw:TPasLLMUInt8DynamicArray;
    Key:string;

 procedure FinishBatch(const aSubmit:boolean);
 begin
  if Recording then begin
   Recording:=false;
   GPU.EndKernelBatch(aSubmit);
  end;
 end;

begin

 GPU:=TPasLLMCondLayersGPU(fOps).Backend;
 Context:=GPU.GPUContext;
 BlockSize:=TPasLLMGGUF.GGMLTypeBlockSize(aTensor.GGMLType);
 Blocks:=length(aInput) div BlockSize;
 BlockBytes:=TPasLLMGGUF.GGMLTypeSize(aTensor.GGMLType);
 RowBytes:=TPasLLMInt64(Blocks)*BlockBytes;

 // Both three-bit formats have 110-byte blocks. Mark each tile with its encoding and keep the IQ3_S codebook beside it.
 HeaderBytes:=0;
 if aTensor.GGMLType=TPasLLMGGMLType.IQ3_S then begin
  HeaderBytes:=SizeOf(TPasLLMUInt32)+PasLLMIQ3SGridBytes;
 end else if aTensor.GGMLType=TPasLLMGGMLType.Q3_K then begin
  HeaderBytes:=SizeOf(TPasLLMUInt32);
 end;

 Limit:=fDenseBudget;
 if fAutoDenseCache then begin
  Limit:=AutomaticDenseCacheLimit(Context);
 end;

 // A dispatch fits both the device's portable group count and a bounded staging buffer.
 Bytes:=16 shl 20;
 if Limit>0 then begin
  Bytes:=min(Bytes,Limit);
 end;
 TileRows:=min(Int64(65535),max(Int64(1),(Bytes-HeaderBytes) div RowBytes));
 result:=nil;
 SetLength(result,aRows);
 Recording:=false;
 Context.Lock.Acquire;
 try
  // These vectors cross the host boundary once per projection and are reused across layers.
  PrepareVectors(Context,aInput,result);

  Matrix:=CachedMatrix(aName);
  if assigned(Matrix) then begin
   GPU.BeginKernelBatch;
   Recording:=true;
   Matrix.RecordProjection(GPU,Matrix.ProjectionKernel(Context),VectorInput,fVectorOutput);
   if aSoftCap>0.0 then begin
    GPU.RecordSoftCap(fVectorOutput,aRows,aSoftCap);
   end;
   FinishBatch(true);
   Context.ReadBuffer(fVectorOutput,0,pointer(result),length(result)*SizeOf(TPasLLMFloat));
   CountResident(length(Matrix.Tiles));
   exit;
  end;

  // The initial tile upload uses the same projection kernel as later cache hits.
  Kernel:=PackedProjectionKernel(Context,BlockBytes);
  if Limit>0 then begin
   SetLength(ResidentTiles,1+((aRows-1) div TileRows));
  end;
  First:=0;
  while First<aRows do begin
   Count:=min(aRows-First,TileRows);
   Bytes:=Count*RowBytes;
   AlignedBytes:=((Bytes+HeaderBytes)+3) and (not Int64(3));
   Key:='gguf/'+aName+'/'+IntToStr(First);
   Temporary:=nil;
   try

    // Read and upload only on a cache miss. Q6_K ends on a halfword for odd block counts.
    if fDense.TryGet(Key,Weight) then begin
     inc(fStats.DenseHits);
    end else begin
     FinishBatch(true);
     SetLength(Raw,AlignedBytes);
     if HeaderBytes>0 then begin
      PPasLLMUInt32(pointer(Raw))^:=ord(aTensor.GGMLType);
      if aTensor.GGMLType=TPasLLMGGMLType.IQ3_S then begin
       PasLLMCopyIQ3SGrid(@Raw[SizeOf(TPasLLMUInt32)]);
      end;
     end;

     aLock.Acquire;
     try
      aTensor.ReadDataRange(((aBase div BlockSize)*BlockBytes)+(First*RowBytes),Bytes,@Raw[HeaderBytes]);
     finally
      aLock.Release;
     end;

     Weight:=nil;
     if (AlignedBytes<=(Limit-fStats.DenseBytes)) and Context.CanCacheDeviceBuffer(AlignedBytes) then begin
      Weight:=Context.TryAllocateDeviceBuffer(AlignedBytes);
     end;
     if assigned(Weight) then begin
      Temporary:=Weight;
      Context.WriteBuffer(Weight,0,pointer(Raw),AlignedBytes);
      fDense.Add(Key,Weight);
      Temporary:=nil;
      inc(fStats.DenseBytes,AlignedBytes);
     end else begin
      Temporary:=Context.AllocateBuffer(AlignedBytes,TPasLLMGPUBufferUsage.DeviceLocal);
      Weight:=Temporary;
      Context.WriteBuffer(Weight,0,pointer(Raw),AlignedBytes);
     end;
    end;

    // All resident tiles write disjoint rows of the same result in one submission.
    if not Recording then begin
     GPU.BeginKernelBatch;
     Recording:=true;
    end;
    GPU.RecordKernel(Kernel,[VectorInput,Weight,fVectorOutput],['blocks','blockBytes','firstRow'],
                     [Blocks,BlockBytes,First],Count);

    // Earlier tiles may already have been submitted. The final tile completes the shared output.
    if (aSoftCap>0.0) and ((First+Count)=aRows) then begin
     GPU.RecordSoftCap(fVectorOutput,aRows,aSoftCap);
    end;

    if assigned(Temporary) then begin
     FinishBatch(true);
     ResidentTiles:=nil;
    end else if assigned(ResidentTiles) then begin
     ResidentTiles[First div TileRows]:=Weight;
    end;
    inc(fStats.GPUProjections);

   finally
    if assigned(Temporary) then begin
     FinishBatch(false);
     Temporary.Free;
    end;
   end;
   inc(First,Count);
  end;

  FinishBatch(true);
  Context.ReadBuffer(fVectorOutput,0,pointer(result),length(result)*SizeOf(TPasLLMFloat));
  if assigned(ResidentTiles) then begin
   Matrix:=TPasLLMPackedMatrix.Create(length(aInput),aRows,TileRows,Blocks,BlockBytes,aPermutedHeads,ResidentTiles);
   try
    fMatrices.Add(aName,Matrix);
   except
    Matrix.Free;
    raise;
   end;
  end;
 finally
  FinishBatch(false);
  Context.Lock.Release;
 end;

end;

function TPasLLMLanguageWeights.Linear(const aName:string;const aInput:TPasLLMFloatDynamicArray;
                                       const aExpert:TPasLLMInt32;const aSoftCap:TPasLLMFloat):TPasLLMFloatDynamicArray;
begin
 result:=ProjectRows(aName,aInput,length(aInput),aExpert,aSoftCap);
end;

function TPasLLMLanguageWeights.LinearDecodedExpert(const aName:string;const aInput:TPasLLMFloatDynamicArray;
                                                    const aExpert,aRows:integer;const aRead:TPasLLMLanguageTileReader):TPasLLMFloatDynamicArray;
var Width,First,Count:integer;
    Part:TPasLLMFloatDynamicArray;
    Base:Int64;
begin

 Width:=length(aInput);
 if (aExpert<0) or (aRows<1) or (Width=0) or (not assigned(aRead)) or
    (Int64(aRows)*Width>High(Int64) div (Int64(aExpert)+1)) then begin
  raise ERangeError.Create('Invalid decoded expert projection '+aName);
 end;
 {$if SizeOf(Pointer)<8}
 if aRows>(High(TPasLLMSizeInt) div SizeOf(TPasLLMFloat)) then begin
  raise ERangeError.Create('Decoded expert output exceeds addressable memory: '+aName);
 end;
 {$ifend}
 Base:=Int64(aExpert)*aRows*Width;
 result:=nil;
 SetLength(result,aRows);
 First:=0;
 while First<aRows do begin
  Count:=min(aRows-First,max(1,(1024*1024) div Width));
  Part:=ProjectTile(aName,aExpert,Width,aInput,Base+(Int64(First)*Width),Int64(Count)*Width,aRead);
  Move(Part[0],result[First],Count*SizeOf(TPasLLMFloat));
  inc(First,Count);
 end;

end;

// Confirmed rows use the same host activation precision as the corresponding individual projections.
function TPasLLMLanguageWeights.VerifyLinearRows(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
begin
 inc(fVerifyProjections);
 try
  result:=LinearRows(aName,aInput,aWidth);
 finally
  dec(fVerifyProjections);
 end;
end;

function TPasLLMLanguageWeights.LinearRows(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32;
                                           const aExpert:TPasLLMInt32):TPasLLMFloatDynamicArray;
begin
 result:=ProjectRows(aName,aInput,aWidth,aExpert,0.0);
end;

type TPasLLMRowDot=function(const aWeight,aInput:PPasLLMFloatArray;const aWidth:TPasLLMInt32):TPasLLMFloat;
                            {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}

function DotRow(const aWeight,aInput:PPasLLMFloatArray;const aWidth:TPasLLMInt32):TPasLLMFloat;
                {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
var Column:TPasLLMInt32;
begin
 result:=0.0;
 for Column:=0 to aWidth-1 do begin
  result:=result+(aWeight^[Column]*aInput^[Column]);
 end;
end;

{$ifdef cpuamd64}
// Accumulate a decoded GGUF row with two independent vector sums.
function DotRowAVX(const aWeight,aInput:PPasLLMFloatArray;const aWidth:TPasLLMInt32):TPasLLMFloat;
                    assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
 {$ifndef fpc}
 .noframe
 {$endif}
 vxorps ymm0,ymm0,ymm0
 vxorps ymm1,ymm1,ymm1
@Loop:
 vmovups ymm2,[rcx]
 vmovups ymm3,[rcx+32]
 vfmadd231ps ymm0,ymm2,[rdx]
 vfmadd231ps ymm1,ymm3,[rdx+32]
 add rcx,64
 add rdx,64
 sub r8d,16
 jnz @Loop
 vaddps ymm0,ymm0,ymm1
 vextractf128 xmm1,ymm0,1
 vaddps xmm0,xmm0,xmm1
 vhaddps xmm0,xmm0,xmm0
 vhaddps xmm0,xmm0,xmm0
 vzeroupper
end;

type TPasLLMPackedDotScales=array[0..15] of TPasLLMFloat;
     TPasLLMPackedDot=function(const aPacked:PPasLLMUInt8Array;const aInput:PPasLLMFloatArray;const aWidth:TPasLLMInt32;
                               var aScales:TPasLLMPackedDotScales):TPasLLMFloat; {$ifdef fpc}ms_abi_default;{$endif}

// Decode each 32-weight Q4_K group in registers, keeping the two sums in the order of DotRowAVX.
function DotRowQ4K(const aPacked:PPasLLMUInt8Array;const aInput:PPasLLMFloatArray;const aWidth:TPasLLMInt32;
                   var aScales:TPasLLMPackedDotScales):TPasLLMFloat; assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
const Nibbles:TPasLLMUInt32=$0f0f0f0f;
asm
 {$ifndef fpc}
 .noframe
 {$endif}
 vxorps ymm0,ymm0,ymm0
 vxorps ymm1,ymm1,ymm1

@Block:
 // Gather the low six bits of the first four scales and minima.
 mov eax,[rcx+4]
 mov r10d,[rcx+8]
 mov r11d,eax
 and r11d,$3f3f3f3f
 mov [r9],r11d
 mov r11d,r10d
 and r11d,$3f3f3f3f
 mov [r9+8],r11d

 // The final four combine two high bits from those bytes with a separate nibble.
 shr eax,2
 and eax,$30303030
 mov r11d,[rcx+12]
 and r11d,$0f0f0f0f
 or eax,r11d
 mov [r9+4],eax
 shr r10d,2
 and r10d,$30303030
 mov eax,[rcx+12]
 shr eax,4
 and eax,$0f0f0f0f
 or r10d,eax
 mov [r9+12],r10d

 // Apply the two FP16 block factors once to all eight groups.
 vmovd xmm2,dword ptr [rcx]
 vcvtph2ps xmm2,xmm2
 vshufps xmm3,xmm2,xmm2,$55
 vbroadcastss ymm2,xmm2
 vbroadcastss ymm3,xmm3
 vpmovzxbd ymm4,qword ptr [r9]
 vpmovzxbd ymm5,qword ptr [r9+8]
 vcvtdq2ps ymm4,ymm4
 vcvtdq2ps ymm5,ymm5
 vmulps ymm4,ymm4,ymm2
 vmulps ymm5,ymm5,ymm3
 vmovups [r9],ymm4
 vmovups [r9+32],ymm5

 xor r10d,r10d
@Group:
 vbroadcastss ymm4,dword ptr [r9+r10*4]
 vbroadcastss ymm5,dword ptr [r9+r10*4+32]
 mov eax,r10d
 shr eax,1
 shl eax,5
 lea rax,[rcx+rax+16]
 xor r11d,r11d

@Half:
 // Two consecutive groups share bytes, with the second group in the high nibbles.
 vmovdqu xmm2,[rax+r11]
 test r10d,1
 jz @Low
 vpsrlw xmm2,xmm2,4
@Low:
 vpbroadcastd xmm3,dword ptr [rip+Nibbles]
 vpand xmm2,xmm2,xmm3
 vpmovzxbd ymm3,xmm2
 vpsrldq xmm2,xmm2,8
 vpmovzxbd ymm2,xmm2
 vcvtdq2ps ymm3,ymm3
 vcvtdq2ps ymm2,ymm2
 vmulps ymm3,ymm3,ymm4
 vmulps ymm2,ymm2,ymm4
 vsubps ymm3,ymm3,ymm5
 vsubps ymm2,ymm2,ymm5
 vfmadd231ps ymm0,ymm3,[rdx]
 vfmadd231ps ymm1,ymm2,[rdx+32]

 add rdx,64
 add r11d,16
 cmp r11d,32
 jb @Half
 inc r10d
 cmp r10d,8
 jb @Group
 add rcx,144
 sub r8d,256
 jnz @Block

 vaddps ymm0,ymm0,ymm1
 vextractf128 xmm1,ymm0,1
 vaddps xmm0,xmm0,xmm1
 vhaddps xmm0,xmm0,xmm0
 vhaddps xmm0,xmm0,xmm0
 vzeroupper
end;

// Combine the two Q6_K bit planes before multiplying by the signed scale of each 16 weights.
function DotRowQ6K(const aPacked:PPasLLMUInt8Array;const aInput:PPasLLMFloatArray;const aWidth:TPasLLMInt32;
                   var aScales:TPasLLMPackedDotScales):TPasLLMFloat; assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
const Nibbles:TPasLLMUInt32=$0f0f0f0f;
      HighBits:TPasLLMUInt32=$30303030;
      Bias:TPasLLMUInt32=$20202020;
asm
 {$ifndef fpc}
 .noframe
 {$endif}
 vxorps ymm0,ymm0,ymm0
 vxorps ymm1,ymm1,ymm1

@Block:
 // The FP16 scale occupies the last two bytes, including in the last block of a file.
 movzx eax,word ptr [rcx+208]
 vmovd xmm2,eax
 vcvtph2ps xmm2,xmm2
 vbroadcastss ymm2,xmm2
 vpmovsxbd ymm3,qword ptr [rcx+192]
 vpmovsxbd ymm4,qword ptr [rcx+200]
 vcvtdq2ps ymm3,ymm3
 vcvtdq2ps ymm4,ymm4
 vmulps ymm3,ymm3,ymm2
 vmulps ymm4,ymm4,ymm2
 vmovups [r9],ymm3
 vmovups [r9+32],ymm4
 xor r10d,r10d

@Group:
 // Each half has four groups sharing one high plane and two low planes.
 mov eax,r10d
 and eax,4
 shl eax,3
 vmovdqu ymm3,[rcx+rax+128]
 add eax,eax
 mov r11d,r10d
 and r11d,1
 shl r11d,5
 add eax,r11d
 vmovdqu ymm2,[rcx+rax]
 test r10d,2
 jz @Low
 vpsrlw ymm2,ymm2,4
@Low:
 vpbroadcastd ymm5,dword ptr [rip+Nibbles]
 vpand ymm2,ymm2,ymm5
 mov eax,r10d
 and eax,3
 add eax,eax
 vmovd xmm4,eax
 vpsrlw ymm3,ymm3,xmm4
 vpsllw ymm3,ymm3,4
 vpbroadcastd ymm5,dword ptr [rip+HighBits]
 vpand ymm3,ymm3,ymm5
 vpor ymm2,ymm2,ymm3
 vpbroadcastd ymm5,dword ptr [rip+Bias]
 vpsubb ymm2,ymm2,ymm5
 vextracti128 xmm3,ymm2,1

 // The first and second 16 codes use consecutive scales and the same two accumulators.
 vbroadcastss ymm5,dword ptr [r9+r10*8]
 vpmovsxbd ymm4,xmm2
 vpsrldq xmm2,xmm2,8
 vpmovsxbd ymm2,xmm2
 vcvtdq2ps ymm4,ymm4
 vcvtdq2ps ymm2,ymm2
 vmulps ymm4,ymm4,ymm5
 vmulps ymm2,ymm2,ymm5
 vfmadd231ps ymm0,ymm4,[rdx]
 vfmadd231ps ymm1,ymm2,[rdx+32]
 vbroadcastss ymm5,dword ptr [r9+r10*8+4]
 vpmovsxbd ymm4,xmm3
 vpsrldq xmm3,xmm3,8
 vpmovsxbd ymm3,xmm3
 vcvtdq2ps ymm4,ymm4
 vcvtdq2ps ymm3,ymm3
 vmulps ymm4,ymm4,ymm5
 vmulps ymm3,ymm3,ymm5
 vfmadd231ps ymm0,ymm4,[rdx+64]
 vfmadd231ps ymm1,ymm3,[rdx+96]

 add rdx,128
 inc r10d
 cmp r10d,8
 jb @Group
 add rcx,210
 sub r8d,256
 jnz @Block

 vaddps ymm0,ymm0,ymm1
 vextractf128 xmm1,ymm0,1
 vaddps xmm0,xmm0,xmm1
 vhaddps xmm0,xmm0,xmm0
 vhaddps xmm0,xmm0,xmm0
 vzeroupper
end;
{$endif}

type TPasLLMScaledCodes=array[0..255] of TPasLLMInt16;
     TPasLLMGroupMinima=array[0..15] of TPasLLMInt16;

{$ifdef cpuamd64}
function ScaledMinimumAVX2(const aMinima,aSums:pointer):TPasLLMInt32; assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
 {$ifndef fpc}
 .noframe
 {$endif}
 vmovdqu ymm0,[rcx]
 vpmaddwd ymm0,ymm0,[rdx]
 vextracti128 xmm1,ymm0,1
 vpaddd xmm0,xmm0,xmm1
 vphaddd xmm0,xmm0,xmm0
 vphaddd xmm0,xmm0,xmm0
 vmovd eax,xmm0
 vzeroupper
end;
{$endif}

// Expand one GGUF superblock into signed, scaled integer levels and its eight group minima.
procedure DecodeScaledBlock(const aWeight:PPasLLMUInt8Array;const aQ4:boolean;out aCodes:TPasLLMScaledCodes;
                            out aMinima:TPasLLMGroupMinima;out aScale,aOffset:TPasLLMFloat);
type TPasLLMSubscales=array[0..15] of TPasLLMInt32;
var GroupIndex,Index,Half,Subscale,Minimum,Base,LowA,LowB,HighBits:TPasLLMInt32;
    Scales:TPasLLMSubscales;
begin

 if aQ4 then begin

  // Each pair of groups shares the low and high nibbles of the same 32 bytes.
  aScale:=ConvertFloat16ToFloat32(PPasLLMUInt16(@aWeight^[0])^);
  aOffset:=ConvertFloat16ToFloat32(PPasLLMUInt16(@aWeight^[2])^);
  for GroupIndex:=0 to 7 do begin
   if GroupIndex<4 then begin
    Scales[GroupIndex]:=aWeight^[4+GroupIndex] and 63;
    Minimum:=aWeight^[8+GroupIndex] and 63;
   end else begin
    Scales[GroupIndex]:=(aWeight^[8+GroupIndex] and 15) or ((aWeight^[GroupIndex] shr 6) shl 4);
    Minimum:=(aWeight^[8+GroupIndex] shr 4) or ((aWeight^[4+GroupIndex] shr 6) shl 4);
   end;
   aMinima[GroupIndex*2]:=Minimum;
   aMinima[(GroupIndex*2)+1]:=Minimum;
  end;
  for GroupIndex:=0 to 3 do begin
   for Index:=0 to 31 do begin
    LowA:=aWeight^[(16+(GroupIndex*32))+Index];
    Base:=(GroupIndex*64)+Index;
    aCodes[Base]:=(LowA and 15)*Scales[GroupIndex*2];
    aCodes[Base+32]:=(LowA shr 4)*Scales[(GroupIndex*2)+1];
   end;
  end;

 end else begin

  // Each pair of low bytes and one high byte supply four signed six-bit levels.
  aScale:=ConvertFloat16ToFloat32(PPasLLMUInt16(@aWeight^[208])^);
  aOffset:=0.0;
  for GroupIndex:=0 to 15 do begin
   Scales[GroupIndex]:=TPasLLMInt8(aWeight^[192+GroupIndex]);
  end;
  for Half:=0 to 1 do begin
   for Index:=0 to 31 do begin
    LowA:=aWeight^[(Half*64)+Index];
    LowB:=aWeight^[((Half*64)+32)+Index];
    HighBits:=aWeight^[((Half*32)+128)+Index];
    Base:=(Half*128)+Index;
    Subscale:=(Half*8)+(Index shr 4);
    aCodes[Base]:=(((LowA and 15) or ((HighBits and 3) shl 4))-32)*Scales[Subscale];
    aCodes[Base+32]:=(((LowB and 15) or ((HighBits and 12) shl 2))-32)*Scales[Subscale+2];
    aCodes[Base+64]:=(((LowA shr 4) or (HighBits and 48))-32)*Scales[Subscale+4];
    aCodes[Base+96]:=(((LowB shr 4) or ((HighBits shr 2) and 48))-32)*Scales[Subscale+6];
   end;
  end;

 end;

end;

{$ifdef cpuamd64}
// All products fit in signed 32 bits, so the vector reduction preserves the exact integer sum.
function ScaledDotAVX2(const aCodes,aValues:pointer):TPasLLMInt32; assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
 {$ifndef fpc}
 .noframe
 {$endif}
 xor eax,eax
 vpxor ymm0,ymm0,ymm0
@Chunk:
 vpmovsxbw ymm1,dqword ptr [rdx+rax]
 vpmaddwd ymm1,ymm1,yword ptr [rcx+rax*2]
 vpaddd ymm0,ymm0,ymm1
 add eax,16
 cmp eax,256
 jb @Chunk
 vextracti128 xmm1,ymm0,1
 vpaddd xmm0,xmm0,xmm1
 vphaddd xmm0,xmm0,xmm0
 vphaddd xmm0,xmm0,xmm0
 vmovd eax,xmm0
 vzeroupper
end;
{$endif}

{$ifdef cpuamd64}
const Q8KDotFeatures=PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_F16C_Mask;

type TPasLLMRowBlockShape=packed record
      Positions:TPasLLMInt32;
      Blocks:TPasLLMInt32;
      Bytes:TPasLLMInt32;
     end;

// Transpose four groups at a time within each 128-bit lane, matching the packed weight lanes.
procedure InterleaveQ8KValues(const aInput,aOutput:pointer;const aGroupStep,aHalfStep:TPasLLMSizeInt); assembler;
                             {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
 {$ifndef fpc}
 .noframe
 {$endif}
@Half:
 vmovdqu ymm0,[rcx]
 vmovdqu ymm1,[rcx+r8]
 lea rax,[rcx+r8*2]
 vmovdqu ymm2,[rax]
 vmovdqu ymm3,[rax+r8]
 vpunpckldq ymm4,ymm0,ymm1
 vpunpckhdq ymm5,ymm0,ymm1
 vpunpckldq ymm0,ymm2,ymm3
 vpunpckhdq ymm1,ymm2,ymm3
 vpunpcklqdq ymm2,ymm4,ymm0
 vpunpckhqdq ymm3,ymm4,ymm0
 vmovdqu [rdx],ymm2
 vmovdqu [rdx+32],ymm3
 vpunpcklqdq ymm2,ymm5,ymm1
 vpunpckhqdq ymm3,ymm5,ymm1
 vmovdqu [rdx+64],ymm2
 vmovdqu [rdx+96],ymm3
 test r9,r9
 jz @Done
 add rcx,r9
 add rdx,128
 xor r9d,r9d
 jmp @Half
@Done:
 vzeroupper
end;

// Keep the positions of one superblock contiguous while output rows stream through the workers.
procedure InterleaveQ8KRows(var aJob:TPasLLMHostRows);
var BlockIndex,Position,GroupStep,HalfStep:TPasLLMInt32;
    Input,Output:PPasLLMQ8KBlock;
begin
 if aJob.Encoding=TPasLLMGGMLType.Q4_K then begin
  GroupStep:=64;
  HalfStep:=32;
 end else begin
  GroupStep:=32;
  HalfStep:=128;
 end;
 SetLength(aJob.Q8KInterleaved,(aJob.Width div 256)*aJob.Positions);
 for BlockIndex:=0 to (aJob.Width div 256)-1 do begin
  for Position:=0 to aJob.Positions-1 do begin
   Input:=@aJob.Q8KRows[Position][BlockIndex];
   Output:=@aJob.Q8KInterleaved[(BlockIndex*aJob.Positions)+Position];
   Output^.Scale:=Input^.Scale;
   Output^.Sums:=Input^.Sums;
   InterleaveQ8KValues(@Input^.Values,@Output^.Values,GroupStep,HalfStep);
  end;
 end;
end;

// One output row. Keep its eight vectors of unsigned codes live until all positions consume the superblock.
procedure InterleavedRowAVX2(const aWeight,aInputs,aSums:pointer;const aShape:pointer); assembler;
                             {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
const Nibbles:array[0..3] of TPasLLMUInt64=($0f0f0f0f0f0f0f0f,$0f0f0f0f0f0f0f0f,$0f0f0f0f0f0f0f0f,$0f0f0f0f0f0f0f0f);
      HighBits:array[0..3] of TPasLLMUInt64=($3030303030303030,$3030303030303030,$3030303030303030,$3030303030303030);
      LowSix:TPasLLMUInt32=$3f3f3f3f;
      EvenScales:array[0..15] of TPasLLMUInt8=(0,128,0,128,2,128,2,128,4,128,4,128,6,128,6,128);
      OddScales:array[0..15] of TPasLLMUInt8=(1,128,1,128,3,128,3,128,5,128,5,128,7,128,7,128);
      SignedScales:array[0..31] of TPasLLMUInt8=(0,1,0,1,4,5,4,5,8,9,8,9,12,13,12,13,
                                                2,3,2,3,6,7,6,7,10,11,10,11,14,15,14,15);
asm
 {$ifndef fpc}
 .noframe
 {$endif}
 sub rsp,168
 vmovdqu [rsp+0],xmm6
 vmovdqu [rsp+16],xmm7
 vmovdqu [rsp+32],xmm8
 vmovdqu [rsp+48],xmm9
 vmovdqu [rsp+64],xmm10
 vmovdqu [rsp+80],xmm11
 vmovdqu [rsp+96],xmm12
 vmovdqu [rsp+112],xmm13
 vmovdqu [rsp+128],xmm14
 vmovdqu [rsp+144],xmm15
 mov r10d,[r9+4]
 cmp dword ptr [r9+8],144
 jne @Q6Block

@Q4Block:
 // Each byte supplies an even and an odd group's level at the same column.
 vmovdqu ymm12,[rcx+16]
 vmovdqu ymm13,[rcx+48]
 vmovdqu ymm14,[rcx+80]
 vmovdqu ymm15,[rcx+112]
 vpunpckldq ymm0,ymm12,ymm13
 vpunpckhdq ymm1,ymm12,ymm13
 vpunpckldq ymm2,ymm14,ymm15
 vpunpckhdq ymm3,ymm14,ymm15
 vpunpcklqdq ymm12,ymm0,ymm2
 vpunpckhqdq ymm13,ymm0,ymm2
 vpunpcklqdq ymm14,ymm1,ymm3
 vpunpckhqdq ymm15,ymm1,ymm3
 vpand ymm0,ymm12,[rip+Nibbles]
 vpsrlw ymm4,ymm12,4
 vpand ymm4,ymm4,[rip+Nibbles]
 vpand ymm1,ymm13,[rip+Nibbles]
 vpsrlw ymm5,ymm13,4
 vpand ymm5,ymm5,[rip+Nibbles]
 vpand ymm2,ymm14,[rip+Nibbles]
 vpsrlw ymm6,ymm14,4
 vpand ymm6,ymm6,[rip+Nibbles]
 vpand ymm3,ymm15,[rip+Nibbles]
 vpsrlw ymm7,ymm15,4
 vpand ymm7,ymm7,[rip+Nibbles]

 // Gather the six-bit scales and minima in group order.
 vmovq xmm12,qword ptr [rcx+4]
 vpsrld xmm13,xmm12,2
 vpbroadcastd xmm14,dword ptr [rip+LowSix]
 vpand xmm12,xmm12,xmm14
 vpand xmm13,xmm13,[rip+HighBits]
 mov eax,[rcx+12]
 vmovd xmm14,eax
 shr eax,4
 vpinsrd xmm14,xmm14,eax,1
 vpand xmm14,xmm14,[rip+Nibbles]
 vpor xmm13,xmm13,xmm14
 vpunpckldq xmm12,xmm12,xmm13
 vpshufb xmm8,xmm12,[rip+EvenScales]
 vinserti128 ymm8,ymm8,xmm8,1
 vpshufb xmm9,xmm12,[rip+OddScales]
 vinserti128 ymm9,ymm9,xmm9,1
 vpunpckhbw xmm10,xmm12,xmm12
 vpmovzxbw ymm10,xmm10
 vmovd xmm11,dword ptr [rcx]
 vcvtph2ps xmm11,xmm11
 xor r11d,r11d

@Q4Position:
 // Eight nibble products per word fit exactly. The group scales widen their sum to dwords.
 vpmaddubsw ymm12,ymm0,[rdx+4]
 vpmaddubsw ymm13,ymm1,[rdx+36]
 vpaddw ymm12,ymm12,ymm13
 vpmaddubsw ymm13,ymm2,[rdx+68]
 vpmaddubsw ymm14,ymm3,[rdx+100]
 vpaddw ymm13,ymm13,ymm14
 vpaddw ymm12,ymm12,ymm13
 vpmaddwd ymm12,ymm12,ymm8
 vmovdqa ymm15,ymm12
 vpmaddubsw ymm12,ymm4,[rdx+132]
 vpmaddubsw ymm13,ymm5,[rdx+164]
 vpaddw ymm12,ymm12,ymm13
 vpmaddubsw ymm13,ymm6,[rdx+196]
 vpmaddubsw ymm14,ymm7,[rdx+228]
 vpaddw ymm13,ymm13,ymm14
 vpaddw ymm12,ymm12,ymm13
 vpmaddwd ymm12,ymm12,ymm9
 vpaddd ymm12,ymm15,ymm12
 vpmaddwd ymm13,ymm10,[rdx+260]
 vphaddd ymm12,ymm12,ymm13
 vextracti128 xmm13,ymm12,1
 vpaddd xmm12,xmm12,xmm13
 vphaddd xmm12,xmm12,xmm12
 vcvtdq2ps xmm12,xmm12
 vbroadcastss xmm13,dword ptr [rdx]
 vmulps xmm13,xmm13,xmm11
 vmulps xmm12,xmm12,xmm13
 vhsubps xmm12,xmm12,xmm12
 vaddss xmm12,xmm12,[r8+r11*4]
 vmovss [r8+r11*4],xmm12
 add rdx,292
 inc r11d
 cmp r11d,[r9]
 jb @Q4Position
 add rcx,144
 dec r10d
 jnz @Q4Block
 jmp @Done

@Q6Block:
 // Each half has two low nibble planes and a shared two-bit plane.
 mov eax,32
@Q6Half:
 vmovdqu ymm12,[rcx+rax*2]
 vmovdqu ymm13,[rcx+rax*2+32]
 vmovdqu ymm14,[rcx+rax+128]
 vpsllw ymm8,ymm14,4
 vpand ymm8,ymm8,[rip+HighBits]
 vpand ymm15,ymm12,[rip+Nibbles]
 vpor ymm8,ymm8,ymm15
 vpsllw ymm9,ymm14,2
 vpand ymm9,ymm9,[rip+HighBits]
 vpand ymm15,ymm13,[rip+Nibbles]
 vpor ymm9,ymm9,ymm15
 vpand ymm10,ymm14,[rip+HighBits]
 vpsrlw ymm12,ymm12,4
 vpand ymm12,ymm12,[rip+Nibbles]
 vpor ymm10,ymm10,ymm12
 vpsrlw ymm11,ymm14,2
 vpand ymm11,ymm11,[rip+HighBits]
 vpsrlw ymm13,ymm13,4
 vpand ymm13,ymm13,[rip+Nibbles]
 vpor ymm11,ymm11,ymm13
 vpunpckldq ymm12,ymm8,ymm9
 vpunpckhdq ymm13,ymm8,ymm9
 vpunpckldq ymm14,ymm10,ymm11
 vpunpckhdq ymm15,ymm10,ymm11
 vpunpcklqdq ymm0,ymm12,ymm14
 vpunpckhqdq ymm1,ymm12,ymm14
 vpunpcklqdq ymm2,ymm13,ymm15
 vpunpckhqdq ymm3,ymm13,ymm15
 test eax,eax
 jz @Q6Scales
 vmovdqa ymm4,ymm0
 vmovdqa ymm5,ymm1
 vmovdqa ymm6,ymm2
 vmovdqa ymm7,ymm3
 xor eax,eax
 jmp @Q6Half

@Q6Scales:
 // The scale of each sixteen weights follows its lane through the transpose.
 vpmovsxbw ymm10,dqword ptr [rcx+192]
 vperm2i128 ymm8,ymm10,ymm10,$00
 vperm2i128 ymm9,ymm10,ymm10,$11
 vpshufb ymm8,ymm8,[rip+SignedScales]
 vpshufb ymm9,ymm9,[rip+SignedScales]
 vpsllw ymm10,ymm10,5
 movzx eax,word ptr [rcx+208]
 vmovd xmm11,eax
 vcvtph2ps xmm11,xmm11
 xor r11d,r11d

@Q6Position:
 // Four unsigned six-bit products fit per word. Widen before joining the other four.
 vpmaddubsw ymm12,ymm0,[rdx+4]
 vpmaddubsw ymm13,ymm1,[rdx+36]
 vpaddw ymm12,ymm12,ymm13
 vpmaddwd ymm12,ymm12,ymm8
 vpmaddubsw ymm13,ymm2,[rdx+68]
 vpmaddubsw ymm14,ymm3,[rdx+100]
 vpaddw ymm13,ymm13,ymm14
 vpmaddwd ymm13,ymm13,ymm8
 vpaddd ymm12,ymm12,ymm13
 vmovdqa ymm15,ymm12
 vpmaddubsw ymm12,ymm4,[rdx+132]
 vpmaddubsw ymm13,ymm5,[rdx+164]
 vpaddw ymm12,ymm12,ymm13
 vpmaddwd ymm12,ymm12,ymm9
 vpmaddubsw ymm13,ymm6,[rdx+196]
 vpmaddubsw ymm14,ymm7,[rdx+228]
 vpaddw ymm13,ymm13,ymm14
 vpmaddwd ymm13,ymm13,ymm9
 vpaddd ymm12,ymm12,ymm13
 vpaddd ymm12,ymm12,ymm15
 vpmaddwd ymm13,ymm10,[rdx+260]
 vpsubd ymm12,ymm12,ymm13
 vextracti128 xmm13,ymm12,1
 vpaddd xmm12,xmm12,xmm13
 vphaddd xmm12,xmm12,xmm12
 vphaddd xmm12,xmm12,xmm12
 vcvtdq2ps xmm12,xmm12
 vmulss xmm13,xmm11,[rdx]
 vmulss xmm12,xmm12,xmm13
 vaddss xmm12,xmm12,[r8+r11*4]
 vmovss [r8+r11*4],xmm12
 add rdx,292
 inc r11d
 cmp r11d,[r9]
 jb @Q6Position
 add rcx,210
 dec r10d
 jnz @Q6Block

@Done:
 vmovdqu xmm6,[rsp+0]
 vmovdqu xmm7,[rsp+16]
 vmovdqu xmm8,[rsp+32]
 vmovdqu xmm9,[rsp+48]
 vmovdqu xmm10,[rsp+64]
 vmovdqu xmm11,[rsp+80]
 vmovdqu xmm12,[rsp+96]
 vmovdqu xmm13,[rsp+112]
 vmovdqu xmm14,[rsp+128]
 vmovdqu xmm15,[rsp+144]
 add rsp,168
 vzeroupper
end;
{$endif}

// Eight output rows share at most 32 positions and one or two 256-column panels in the first-level cache.
const ProjectionTileRows=8;

// The grouped kernels share a weight tile across positions, including isolated FP32 fallbacks.
procedure GroupedBlockRows(const aJob:PPasLLMHostRows;const aFrom,aTo:TPasLLMSizeInt);
var Row,Position,First,Count:TPasLLMSizeInt;
    Sums,Decoded:TPasLLMFloatDynamicArray;
    Weight:PPasLLMUInt8Array;
    Dot:TPasLLMRowDot;
    Sum:TPasLLMFloat;
begin

 // Each worker owns its scratch buffers. Extreme inputs use the same dot product as an all-float row.
 SetLength(Sums,aJob^.Positions*ProjectionTileRows);
 Dot:=DotRow;
 Decoded:=nil;
 if aJob^.Q8KMixed then begin
  SetLength(Decoded,aJob^.Width);
  {$ifdef cpuamd64}
  if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_FMA3_Mask)<>0 then begin
   Dot:=DotRowAVX;
  end;
  {$endif}
 end;

 First:=aFrom;
 Count:=0;
 for Row:=aFrom to aTo do begin

  // Each tile ends at the worker boundary, even when the row count is not a multiple of eight.
  Weight:=@aJob^.PackedData^[Row*aJob^.Stride];
  if Row>=(First+Count) then begin
   First:=Row;
   Count:=min(ProjectionTileRows,(aTo-First)+1);
   PasLLMDotGroupedQ8K(aJob^.Encoding,Weight,aJob^.Width,aJob^.Q8KRows,pointer(Sums),true,Count);
  end;

  // A mixed row needs just one float expansion for all the exceptional positions.
  if aJob^.Q8KMixed then begin
   TPasLLMGGUF.Dequantize(aJob^.Encoding,Weight,pointer(Decoded),aJob^.Width);
  end;

  // Results use the stride of the full output, even for a partial weight tile.
  for Position:=0 to aJob^.Positions-1 do begin
   if assigned(aJob^.Q8KRows[Position]) then begin
    Sum:=Sums[((Row-First)*aJob^.Positions)+Position];
   end else begin
    Sum:=Dot(pointer(Decoded),@aJob^.Input^[Position*aJob^.Width],aJob^.Width);
   end;
   aJob^.Output^[(Position*aJob^.Outputs)+Row]:=Sum;
  end;

 end;

end;

{$ifdef cpuamd64}
// An output tile stays in worker-local memory until every panel has contributed in column order.
procedure InterleavedMatrixAVX2(const aJob:PPasLLMHostRows;const aFrom,aTo,aBytes:TPasLLMSizeInt);
var Shape:TPasLLMRowBlockShape;
    Sums:TPasLLMFloatDynamicArray;
    First,Count,Row,BlockIndex,Blocks,Panel,Position:TPasLLMSizeInt;
    Inputs:PPasLLMQ8KBlock;
    Sum:TPasLLMFloat;
begin

 // Two panels of 32 activation blocks occupy 18.25 KiB. Short prompts fit more columns.
 Shape.Positions:=aJob^.Positions;
 Shape.Bytes:=aBytes;
 Blocks:=aJob^.Width div 256;
 Panel:=max(1,64 div Shape.Positions);
 SetLength(Sums,Shape.Positions*ProjectionTileRows);
 First:=aFrom;
 while First<=aTo do begin

  // Interleaving places the successive positions of each superblock next to each other.
  Count:=min(ProjectionTileRows,(aTo-First)+1);
  FillChar(Sums[0],(Count*Shape.Positions)*SizeOf(TPasLLMFloat),0);
  BlockIndex:=0;
  while BlockIndex<Blocks do begin
   Shape.Blocks:=min(Panel,Blocks-BlockIndex);
   Inputs:=@aJob^.Q8KInterleaved[BlockIndex*Shape.Positions];
   for Row:=0 to Count-1 do begin
    InterleavedRowAVX2(@aJob^.PackedData^[((First+Row)*aJob^.Stride)+(BlockIndex*aBytes)],
                       Inputs,@Sums[Row*Shape.Positions],@Shape);
   end;
   inc(BlockIndex,Shape.Blocks);
  end;

  // Only the final values are transposed into the position-major output.
  for Position:=0 to Shape.Positions-1 do begin
   for Row:=0 to Count-1 do begin
    Sum:=Sums[(Row*Shape.Positions)+Position];
    aJob^.Output^[((Position*aJob^.Outputs)+First)+Row]:=Sum;
   end;
  end;
  inc(First,Count);

 end;

end;
{$endif}

// Share the decoded integer levels across the Q8_K activations before advancing to the next superblock.
procedure QuantizedBlockRows(const aJob:PPasLLMHostRows;const aFrom,aTo:TPasLLMSizeInt);
var Row,Position,BlockIndex,Index,BlockBytes:TPasLLMSizeInt;
    Product,Minimum:TPasLLMInt32;
    Codes:TPasLLMScaledCodes;
    Minima:TPasLLMGroupMinima;
    Weight:PPasLLMUInt8Array;
    Block:PPasLLMQ8KBlock;
    Scale,Offset,Factor,Correction,Contribution:TPasLLMFloat;
    Sums,Decoded:TPasLLMFloatDynamicArray;
    FloatDot:TPasLLMRowDot;
    {$ifdef cpuamd64}
    RoundToFP32:boolean;
    Rounded:TPasLLMFloat;
    {$endif}
    Q4:boolean;
begin

 Q4:=aJob^.Encoding=TPasLLMGGMLType.Q4_K;
 BlockBytes:=TPasLLMGGUF.GGMLTypeSize(aJob^.Encoding);
 {$ifdef cpuamd64}
 RoundToFP32:=(PasLLMCPUFeatures and Q8KDotFeatures)=Q8KDotFeatures;
 if assigned(aJob^.Q8KInterleaved) then begin
  InterleavedMatrixAVX2(aJob,aFrom,aTo,BlockBytes);
  exit;
 end;
 {$endif}
 SetLength(Sums,aJob^.Positions);
 FloatDot:=DotRow;
 Decoded:=nil;
 if aJob^.Q8KMixed then begin
  SetLength(Decoded,aJob^.Width);
  {$ifdef cpuamd64}
  if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_FMA3_Mask)<>0 then begin
   FloatDot:=DotRowAVX;
  end;
  {$endif}
 end;
 // Q6_K has no minimum correction.
 Minimum:=0;
 Correction:=0.0;
 for Row:=aFrom to aTo do begin
  FillChar(Sums[0],length(Sums)*sizeOf(TPasLLMFloat),#0);
  Weight:=@aJob^.PackedData^[Row*aJob^.Stride];
  for BlockIndex:=0 to (aJob^.Width div 256)-1 do begin
   DecodeScaledBlock(Weight,Q4,Codes,Minima,Scale,Offset);
   if aJob^.Q8KMixed then begin
    // The FP32 rows use the very same decoded levels as their quantized neighbors.
    for Index:=0 to 255 do begin
     Contribution:=Scale*Codes[Index];
     if Q4 then begin
      Contribution:=Contribution-(Offset*Minima[Index shr 4]);
     end;
     Decoded[(BlockIndex*256)+Index]:=Contribution;
    end;
   end;
   for Position:=0 to aJob^.Positions-1 do begin
    if not assigned(aJob^.Q8KRows[Position]) then begin
     continue;
    end;
    Block:=@aJob^.Q8KRows[Position][BlockIndex];
    {$ifdef cpuamd64}
    if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0 then begin
     Product:=ScaledDotAVX2(@Codes,@Block^.Values);
    end else
    {$endif}
    begin
     Product:=0;
     for Index:=0 to 255 do begin
      inc(Product,Codes[Index]*Block^.Values[Index]);
     end;
    end;
    Factor:=Scale*Block^.Scale;
    if Q4 then begin
     {$ifdef cpuamd64}
     if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0 then begin
      Minimum:=ScaledMinimumAVX2(@Minima,@Block^.Sums);
     end else
     {$endif}
     begin
      Minimum:=0;
      for Index:=0 to 15 do begin
       inc(Minimum,Minima[Index]*Block^.Sums[Index]);
      end;
     end;
     Correction:=Offset*Block^.Scale;
    end;

    // The single-position SIMD dot rounds the integer conversion and both products to FP32.
    {$ifdef cpuamd64}
    if RoundToFP32 then begin
     Rounded:=Product;
     Contribution:=Factor*Rounded;
     if Q4 then begin
      Rounded:=Minimum;
      Rounded:=Correction*Rounded;
      Contribution:=Contribution-Rounded;
     end;
     Sums[Position]:=Sums[Position]+Contribution;
    end else
    {$endif}
    if Q4 then begin
     Contribution:=(Factor*Product)-(Correction*Minimum);
     Sums[Position]:=Sums[Position]+Contribution;
    end else begin
     Sums[Position]:=Sums[Position]+(Factor*Product);
    end;
   end;
   Weight:=@Weight^[BlockBytes];
  end;
  for Position:=0 to aJob^.Positions-1 do begin
   if not assigned(aJob^.Q8KRows[Position]) then begin
    Sums[Position]:=FloatDot(pointer(Decoded),@aJob^.Input^[Position*aJob^.Width],aJob^.Width);
   end;
   aJob^.Output^[(Position*aJob^.Outputs)+Row]:=Sums[Position];
  end;
 end;

end;

procedure ProjectPackedRows(const aData:pointer;const aFromIndex,aToIndex:TPasMPNativeInt);
{$ifdef cpuamd64}
const PackedFeatures=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask) or PasLLMCPUFeatures_X86_F16C_Mask;
{$endif}
var Job:PPasLLMHostRows;
    Values:TPasLLMFloatDynamicArray;
    Input,Weights:PPasLLMFloatArray;
    Row,Position:TPasLLMSizeInt;
    Dot:TPasLLMRowDot;
    DirectFloats:boolean;
    {$ifdef cpuamd64}
    PackedDot:TPasLLMPackedDot;
    Scales:TPasLLMPackedDotScales;
    {$endif}
    Sum:TPasLLMFloat;
begin

 Job:=aData;

 // The activation blocks are shared read-only by every output row and worker.
 if Job^.Q8KGrouped then begin
  GroupedBlockRows(Job,aFromIndex,aToIndex);
  exit;
 end;
 if assigned(Job^.Q8KDot) then begin
  if Job^.Positions>1 then begin
   QuantizedBlockRows(Job,aFromIndex,aToIndex);
  end else begin
   for Row:=aFromIndex to aToIndex do begin
    Sum:=Job^.Q8KDot(@Job^.PackedData^[Row*Job^.Stride],Job^.Q8K);
    Job^.Output^[Row]:=Sum;
   end;
  end;
  exit;
 end;

 {$ifdef cpuamd64}
 // A single query consumes each quantized weight only once.
 if (Job^.Positions=1) and ((PasLLMCPUFeatures and PackedFeatures)=PackedFeatures) then begin
  case Job^.Encoding of
   TPasLLMGGMLType.Q4_K:begin
    PackedDot:=DotRowQ4K;
   end;
   TPasLLMGGMLType.Q6_K:begin
    PackedDot:=DotRowQ6K;
   end;
   else begin
    PackedDot:=nil;
   end;
  end;
  if assigned(PackedDot) then begin
   for Row:=aFromIndex to aToIndex do begin
    Sum:=PackedDot(@Job^.PackedData^[Row*Job^.Stride],Job^.Input,Job^.Width,Scales);
    Job^.Output^[Row]:=Sum;
   end;
   exit;
  end;
 end;
 {$endif}

 // Decode into worker-local storage and reuse each weight row across all prompt positions.
 Dot:=DotRow;
 {$ifdef cpuamd64}
 if ((Job^.Width and 15)=0) and ((PasLLMCPUFeatures and PasLLMCPUFeatures_X86_FMA3_Mask)<>0) then begin
  Dot:=DotRowAVX;
 end;
 {$endif}

 // A checkpoint may request one-byte alignment. Copy its unaligned floats before using typed loads.
 DirectFloats:=(Job^.Encoding=TPasLLMGGMLType.F32) and ((TPasLLMPtrUInt(Job^.PackedData) and (SizeOf(TPasLLMFloat)-1))=0);
 Values:=nil;
 if not DirectFloats then begin
  SetLength(Values,Job^.Width);
 end;

 for Row:=aFromIndex to aToIndex do begin
  if DirectFloats then begin
   Weights:=PPasLLMFloatArray(@Job^.PackedData^[Row*Job^.Stride]);
  end else begin
   Weights:=pointer(Values);
   TPasLLMGGUF.Dequantize(Job^.Encoding,@Job^.PackedData^[Row*Job^.Stride],Weights,Job^.Width);
  end;

  for Position:=0 to Job^.Positions-1 do begin
   Input:=@Job^.Input^[Position*Job^.Width];
   Sum:=Dot(Weights,Input,Job^.Width);
   Job^.Output^[(Position*Job^.Outputs)+Row]:=Sum;
  end;
 end;

end;

// The worker caps only its own completed rows, including the scalar tail of each position.
procedure TPasLLMLanguageWeights.PackedRows(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;
                                           const aFromIndex,aToIndex:TPasMPNativeInt);
var Job:PPasLLMHostRows;
    Position:TPasLLMSizeInt;
begin

 Job:=aData;
 ProjectPackedRows(aData,aFromIndex,aToIndex);
 if Job^.SoftCap>0.0 then begin
  for Position:=0 to Job^.Positions-1 do begin
   PasLLMTransform(@Job^.Output^[(Position*Job^.Outputs)+aFromIndex],aToIndex-aFromIndex+1,
                   TPasLLMTransform.SoftCap,Job^.SoftCap);
  end;
 end;

end;

type TPasLLMHeadJob=record
      FixedContext:TPasLLMInt32;
      Query:PPasLLMFloatArray;
      Keys:PPasLLMFloatArray;
      Values:PPasLLMFloatArray;
      PendingKeys:PPasLLMFloatArray;
      PendingValues:PPasLLMFloatArray;
      Indices:PPasLLMInt32Array;
      Scale:TPasLLMFloat;
      Output:PPasLLMFloatArray;
      Heads:TPasLLMInt32;
      GroupSize:TPasLLMInt32;
      HeadWidth:TPasLLMInt32;
      KVWidth:TPasLLMInt32;
      Start:TPasLLMInt32;
      Rows:TPasLLMInt32;
      Window:TPasLLMInt32;
      Dot:TPasLLMRowDot;
     end;
     PPasLLMHeadJob=^TPasLLMHeadJob;

// A negative window selects scaled attention. Gemma uses unscaled scores and keeps the new rows outside the ring.
procedure AttentionHeads(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;
                         const aFromIndex,aToIndex:TPasMPNativeInt);
var Job:PPasLLMHeadJob;
    Scores:TPasLLMFloatDynamicArray;
    Index,Offset:TPasLLMSizeInt;
    Position,FirstPosition,Count,Previous,Width:TPasLLMInt32;
    Query,Output:PPasLLMFloatArray;
    Maximum,Scale:TPasLLMFloat;
    Total:TPasLLMDouble;

 function Visible(const aHistory,aPending:PPasLLMFloatArray;const aPosition,aOffset:TPasLLMSizeInt):PPasLLMFloatArray;
                  {$if defined(fpc) and defined(CAN_INLINE)}inline;{$ifend}
 var Row:TPasLLMSizeInt;
 begin
  if assigned(Job^.Indices) then begin
   Row:=Job^.Indices^[aPosition];
  end else begin
   Row:=aPosition;
  end;
  if assigned(aPending) and (Row>=Job^.Start) then begin
   result:=@aPending^[((Row-Job^.Start)*Job^.KVWidth)+aOffset];
  end else begin
   if Job^.Window>0 then begin
    Row:=Row mod Job^.Window;
   end;
   result:=@aHistory^[(Row*Job^.KVWidth)+aOffset];
  end;
 end;

begin

 Job:=aData;
 Width:=Job^.HeadWidth;
 Count:=Job^.Start+Job^.Rows;
 if Job^.FixedContext>0 then begin
  Count:=Job^.FixedContext;
 end;
 if Job^.Window>0 then begin
  Count:=min(Count,Job^.Window);
 end;
 SetLength(Scores,Count);
 for Index:=aFromIndex to aToIndex do begin

  // Consecutive query heads share one key/value head. Each output head has one owner.
  Position:=Job^.Start+(Index div Job^.Heads);
  if Job^.FixedContext>0 then begin
   Position:=Job^.FixedContext-1;
  end;
  Offset:=((Index mod Job^.Heads) div Job^.GroupSize)*Width;
  Query:=@Job^.Query^[Index*Width];
  Output:=@Job^.Output^[Index*Width];
  if (Job^.Window<0) and (not assigned(Job^.Indices)) then begin
   PasLLM.Backend.CPU.Attention(Output,pointer(Scores),Query,@Job^.Keys^[Offset],@Job^.Values^[Offset],
                                Width,Job^.KVWidth,Position+1,0.0);
   continue;
  end;

  FirstPosition:=0;
  if Job^.Window>0 then begin
   FirstPosition:=max(0,Position-Job^.Window+1);
  end;
  Count:=Position-FirstPosition+1;
  Maximum:=-MaxSingle;
  for Previous:=0 to Count-1 do begin
   Scores[Previous]:=Job^.Dot(Query,Visible(Job^.Keys,Job^.PendingKeys,FirstPosition+Previous,Offset),Width)*Job^.Scale;
   Maximum:=max(Maximum,Scores[Previous]);
  end;

  // The exponentials share a maximum. Accumulation follows the order of the visible positions.
  PasLLMTransform(pointer(Scores),Count,TPasLLMTransform.ShiftedExp,Maximum);
  Total:=0.0;
  for Previous:=0 to Count-1 do begin
   Total:=Total+Scores[Previous];
  end;
  Scale:=1.0/Total;
  for Previous:=0 to Count-1 do begin
   AddFloatsWithFactor(Output,Visible(Job^.Values,Job^.PendingValues,FirstPosition+Previous,Offset),Width,Scores[Previous]*Scale);
  end;

 end;

end;

function TPasLLMLanguageWeights.HostAttention(const aQuery,aKeys,aValues:TPasLLMFloatDynamicArray;
                                              const aWidth,aKVWidth,aHeadWidth,aStart,aWindow:TPasLLMInt32;
                                              const aPendingKeys,aPendingValues:TPasLLMFloatDynamicArray;
                                              const aIndices:TPasLLMInt32DynamicArray;
                                              const aFixedContext:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Job:TPasLLMHeadJob;
    Pool:TPasMP;
    Count,History,Index:TPasLLMSizeInt;
begin

 result:=nil;
 if (aWidth<=0) or (aKVWidth<=0) or (aHeadWidth<=0) or (aStart<0) or ((aWidth mod aKVWidth)<>0) or
    ((aKVWidth mod aHeadWidth)<>0) or (length(aQuery)=0) or ((length(aQuery) mod aWidth)<>0) then begin
  raise EArgumentException.Create('Invalid attention dimensions');
 end;
 Job.Rows:=length(aQuery) div aWidth;
 History:=aStart+Job.Rows;
 // Cross-attention and non-causal towers share one visible range across all rows.
 Job.FixedContext:=aFixedContext;
 if aFixedContext<>0 then begin
  if (aFixedContext<0) or (aStart<>0) or (aWindow>=0) or assigned(aIndices) or
     assigned(aPendingKeys) or assigned(aPendingValues) then begin
   raise EArgumentException.Create('Invalid fixed attention context');
  end;
  History:=aFixedContext;
 end;
 Job.Indices:=pointer(aIndices);
 Job.Scale:=1.0;
 if assigned(aIndices) then begin

  // The indexer emits one ordered list of visible tokens for all heads of a single query.
  if (Job.Rows<>1) or (aWindow>=0) or (length(aIndices)<>History) or assigned(aPendingKeys) then begin
   raise EArgumentException.Create('Invalid indexed attention dimensions');
  end;
  for Index:=0 to length(aIndices)-1 do begin
   if (aIndices[Index]<0) or (aIndices[Index]>=(length(aKeys) div aKVWidth)) then begin
    raise EArgumentException.Create('Invalid indexed attention position');
   end;
  end;
  Job.Scale:=1.0/sqrt(aHeadWidth);

 end;
 if assigned(aPendingKeys) then begin
  History:=aStart;
  if (length(aPendingKeys)<>(TPasLLMSizeInt(Job.Rows)*aKVWidth)) or (length(aPendingKeys)<>length(aPendingValues)) then begin
   raise EArgumentException.Create('Invalid pending attention rows');
  end;
 end;
 if aWindow>0 then begin
  History:=min(History,aWindow);
 end;
 if ((TPasLLMInt64(History)*aKVWidth)>length(aKeys)) or (length(aKeys)<>length(aValues)) then begin
  raise EArgumentException.Create('Invalid attention cache');
 end;

 // The query and cache stay read-only until the last head returns.
 SetLength(result,length(aQuery));
 Job.Query:=pointer(aQuery);
 Job.Keys:=pointer(aKeys);
 Job.Values:=pointer(aValues);
 Job.PendingKeys:=pointer(aPendingKeys);
 Job.PendingValues:=pointer(aPendingValues);
 Job.Output:=pointer(result);
 Job.Heads:=aWidth div aHeadWidth;
 Job.GroupSize:=aWidth div aKVWidth;
 Job.HeadWidth:=aHeadWidth;
 Job.KVWidth:=aKVWidth;
 Job.Start:=aStart;
 Job.Window:=aWindow;
 Job.Dot:=DotRow;
 {$ifdef cpuamd64}
 if ((aHeadWidth and 15)=0) and ((PasLLMCPUFeatures and PasLLMCPUFeatures_X86_FMA3_Mask)<>0) then begin
  Job.Dot:=DotRowAVX;
 end;
 {$endif}

 // Small contexts cost less than waking all workers.
 Pool:=fHost.Pool;
 Count:=Job.Heads*Job.Rows;
 if assigned(Pool) and (Count>1) and ((TPasLLMInt64(length(aQuery))*(History+Job.Rows))>=65536) then begin
  {$if declared(PasMPStaticRanges)}
  Pool.ParallelForStatic(@Job,0,Count-1,AttentionHeads);
  {$else}
  Pool.Invoke(Pool.ParallelFor(@Job,0,Count-1,AttentionHeads,1,PasMPDefaultDepth,nil,0,0,0,false));
  {$ifend}
 end else begin
  AttentionHeads(nil,0,@Job,0,Count-1);
 end;

end;

function TPasLLMLanguageWeights.TryHostRows(const aTensor:TPasLLMGGUFTensor;const aLock:TCriticalSection;const aInput:TPasLLMFloatDynamicArray;
                                           const aWidth,aOutputs:TPasLLMInt32;const aBase:TPasLLMInt64;
                                           const aSoftCap:TPasLLMFloat;out aOutput:TPasLLMFloatDynamicArray;
                                           const aPrepared,aShared:pointer):boolean;
var Job:TPasLLMHostRows;
    Bytes:TPasLLMUInt8DynamicArray;
    Mapped:PPasLLMUInt8Array;
    InputRow:TPasLLMFloatDynamicArray;
    RowData:PPasLLMFloatArray;
    RowWidth:TPasLLMSizeInt;
    BlockSize,First,Count,TileRows,Position:TPasLLMInt32;
    {$if not declared(PasMPStaticRanges)}
    Grain:TPasLLMInt32;
    {$ifend}
    Quantized:boolean;
    Stride:TPasLLMInt64;
    Pool:TPasMP;
begin

 // Only directly named, row-aligned checkpoint matrices use this path.
 result:=false;
 if (not assigned(aTensor)) or (aTensor.CountDimensions<2) or (aTensor.Dimensions[0]<>aWidth) or
    (not TPasLLMGGUF.CanDequantize(aTensor.GGMLType)) then begin
  exit;
 end;
 BlockSize:=TPasLLMGGUF.GGMLTypeBlockSize(aTensor.GGMLType);
 if ((aWidth mod BlockSize)<>0) or (aBase<0) or ((aBase mod aWidth)<>0) or
    ((TPasLLMInt64(aOutputs)*aWidth)>(aTensor.CountElements-aBase)) then begin
  exit;
 end;
 Stride:=TPasLLMInt64(aWidth div BlockSize)*TPasLLMGGUF.GGMLTypeSize(aTensor.GGMLType);
 if Stride>(8 shl 20) then begin
  exit;
 end;
 {$if sizeof(pointer)<8}
 if aWidth>(high(TPasLLMSizeInt) div sizeof(TPasLLMFloat)) then begin
  exit;
 end;
 {$ifend}

 // A batch needs a stable address for every matrix until all workers return.
 Mapped:=aTensor.GetDataPointer;
 if assigned(aPrepared) and (not assigned(Mapped)) then begin
  exit;
 end;
 if assigned(aShared) then begin
  Job:=PPasLLMHostRows(aShared)^;
 end;
 Job.Encoding:=aTensor.GGMLType;
 Job.Input:=pointer(aInput);
 Job.Width:=aWidth;
 Job.Stride:=Stride;
 Job.Outputs:=aOutputs;
 Job.Positions:=length(aInput) div aWidth;
 Job.SoftCap:=aSoftCap;

 // Quantize once per projection, before dividing the output rows into tiles.
 if not assigned(aShared) then begin
  Job.Q8KDot:=nil;
  Job.Q8KMixed:=false;
  Job.Q8KGrouped:=false;
 end;
 if fCPUQ8KActivations and ((Job.Positions<=PasLLMVerifyBlockLimit) or (fVerifyProjections>0)) and
    (not assigned(aShared)) and
    (Job.Encoding in [TPasLLMGGMLType.Q4_K,TPasLLMGGMLType.Q6_K,TPasLLMGGMLType.Q5_K,TPasLLMGGMLType.Q8_0,
                      TPasLLMGGMLType.IQ4_XS,TPasLLMGGMLType.NVFP4,TPasLLMGGMLType.MXFP4]) then begin
  Job.Q8KGrouped:=not (Job.Encoding in [TPasLLMGGMLType.Q4_K,TPasLLMGGMLType.Q6_K]);
  if (Job.Positions=1) and (not Job.Q8KGrouped) then begin
   Quantized:=PasLLMQuantizeQ8K(aInput,Job.Q8K);
  end else begin
   // Each prompt or speculative position uses the same activation scale and arithmetic as its scalar token.
   Quantized:=false;
   RowWidth:=(aWidth+255) and (not 255);
   InputRow:=nil;
   if RowWidth<>aWidth then begin
    SetLength(InputRow,RowWidth);
   end;
   SetLength(Job.Q8KRows,Job.Positions);
   for Position:=0 to Job.Positions-1 do begin
    RowData:=@aInput[TPasLLMSizeInt(Position)*aWidth];
    if assigned(InputRow) then begin
     Move(RowData^[0],InputRow[0],aWidth*SizeOf(TPasLLMFloat));
     RowData:=pointer(InputRow);
    end;
    if PasLLMQuantizeQ8KRow(RowData,RowWidth,Job.Q8KRows[Position]) then begin
     Quantized:=true;
    end else begin
     Job.Q8KMixed:=true;
    end;
   end;
  end;

  if Quantized then begin
   if not Job.Q8KGrouped then begin
    {$ifdef cpuamd64}
    if (Job.Positions>1) and (not Job.Q8KMixed) and
       ((PasLLMCPUFeatures and Q8KDotFeatures)=Q8KDotFeatures) then begin
     InterleaveQ8KRows(Job);
    end;
    {$endif}
    if Job.Encoding=TPasLLMGGMLType.Q4_K then begin
     Job.Q8KDot:=PasLLMDotQ4KQ8K;
    end else begin
     Job.Q8KDot:=PasLLMDotQ6KQ8K;
    end;
   end;
  end else begin
   Job.Q8KGrouped:=false;
  end;
 end;

 SetLength(aOutput,TPasLLMSizeInt(Job.Positions)*aOutputs);
 if assigned(aPrepared) then begin
  Job.PackedData:=@Mapped^[(aBase div aWidth)*Stride];
  Job.Output:=pointer(aOutput);
  PPasLLMHostRows(aPrepared)^:=Job;
  result:=true;
  exit;
 end;

 // Otherwise read bounded tiles under the shared file lock and submit each contiguous group of rows.
 TileRows:=min(TPasLLMInt64(aOutputs),(8 shl 20) div Stride);
 if assigned(Mapped) and (Job.Q8KGrouped or assigned(Job.Q8KDot)) then begin
  // All mapped rows can share one parallel invocation and the same quantized activation buffer.
  TileRows:=aOutputs;
 end else if not assigned(Mapped) then begin
  SetLength(Bytes,TileRows*Job.Stride);
 end;
 Pool:=fHost.Pool;
 First:=0;
 while First<aOutputs do begin
  Count:=min(TileRows,aOutputs-First);
  if assigned(Mapped) then begin
   Job.PackedData:=@Mapped^[((aBase div aWidth)+First)*Stride];
  end else begin
   Job.PackedData:=pointer(Bytes);
   aLock.Acquire;
   try
    aTensor.ReadDataRange(((aBase div aWidth)+First)*Stride,Count*Job.Stride,Job.PackedData);
   finally
    aLock.Release;
   end;
  end;
  Job.Output:=@aOutput[First];
  if assigned(Pool) and (Count>=64) then begin
   {$if declared(PasMPStaticRanges)}
   Pool.ParallelForStatic(@Job,0,Count-1,PackedRows,8);
   {$else}
   Grain:=max(8,Count div max(1,Pool.CountJobWorkerThreads*2));
   Pool.Invoke(Pool.ParallelFor(@Job,0,Count-1,PackedRows,Grain,PasMPDefaultDepth,nil,0,0,0,false));
   {$ifend}
  end else begin
   PackedRows(nil,0,@Job,0,Count-1);
  end;
  inc(First,Count);
 end;
 inc(fStats.CPUProjections);
 result:=true;

end;

type TPasLLMProjectionJobs=array of TPasLLMHostRows;
     PPasLLMProjectionJobs=^TPasLLMProjectionJobs;

// Each range intersects one or more matrices. Crossing a boundary changes the output pointer and the row stride.
procedure ProjectionRange(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;
                          const aFromIndex,aToIndex:TPasMPNativeInt);
var Jobs:PPasLLMProjectionJobs;
    Index,First,Last:TPasLLMSizeInt;
begin

 Jobs:=aData;
 First:=0;
 for Index:=0 to length(Jobs^)-1 do begin
  Last:=First+(Jobs^[Index].Outputs-1);
  if Last>=aFromIndex then begin
   ProjectPackedRows(@Jobs^[Index],max(First,aFromIndex)-First,min(Last,aToIndex)-First);
  end;
  if Last>=aToIndex then begin
   break;
  end;
  First:=Last+1;
 end;

end;

// All inputs and mapped weights stay alive until the synchronous pass returns. Unsupported layouts use the normal loader.
function TPasLLMLanguageWeights.TryHostBatch(const aNames:array of string;const aInputs:array of TPasLLMFloatDynamicArray;
                                             const aWidth:TPasLLMInt32;const aExperts:TPasLLMInt32DynamicArray;
                                             out aOutputs:TPasLLMFloatDynamicArrayDynamicArray):boolean;
var Jobs:TPasLLMProjectionJobs;
    Values:TPasLLMFloatDynamicArrayDynamicArray;
    Matrix:TPasLLMGGUFLayout;
    Count,Slot,Index,Item,InputIndex,Previous,Axis,Rows:TPasLLMSizeInt;
    Total,Base:TPasLLMInt64;
    Pool:TPasMP;
    Shared:PPasLLMHostRows;
begin

 result:=false;
 if (not fGGUF) or (aWidth<=0) or (length(aNames)=0) or (length(aInputs)=0) or
    (assigned(aExperts) and (fPlacement<>TPasLLMLanguagePlacement.Layers)) then begin
  exit;
 end;
 Count:=max(1,length(aExperts));
 if (length(aInputs)<>1) and (length(aInputs)<>Count) then begin
  exit;
 end;
 for Index:=0 to length(aNames)-1 do begin
  if assigned(DeviceForLayer(aNames[Index])) then begin
   exit;
  end;
 end;

 // Resolve each matrix once, even when many selected experts share the same bank.
 Axis:=ord(assigned(aExperts));
 SetLength(Jobs,Count*length(aNames));
 SetLength(Values,length(Jobs));
 Total:=0;
 for Index:=0 to length(aNames)-1 do begin
  Matrix:=Layout(aNames[Index]);
  if (not assigned(Matrix.Tensor)) or assigned(Matrix.Second) or (Matrix.Order<>TPasLLMGGUFOrder.Plain) or
     (Matrix.Transform<>TPasLLMGGUFTransform.Identity) or (length(Matrix.Dims)<>(Axis+2)) or
     (Matrix.Dims[Axis+1]<>aWidth) or (Matrix.Dims[Axis]<1) or (Matrix.Dims[Axis]>high(TPasLLMInt32)) then begin
   exit;
  end;
  Rows:=Matrix.Dims[Axis];
  for Slot:=0 to Count-1 do begin

   // A down projection has its own activation row for each expert. The input projections share one row.
   InputIndex:=Slot mod length(aInputs);
   Item:=(Index*Count)+Slot;
   Base:=Matrix.Base;
   if assigned(aExperts) then begin
    if (aExperts[Slot]<0) or (aExperts[Slot]>=Matrix.Dims[0]) then begin
     exit;
    end;
    inc(Base,(TPasLLMInt64(aExperts[Slot])*Rows)*aWidth);
   end;
   inc(Total,Rows);
   if (Total>high(TPasLLMInt32)) or (length(aInputs[InputIndex])=0) or
      ((length(aInputs[InputIndex]) mod aWidth)<>0) or
      ((length(aInputs[InputIndex]) div aWidth)>((high(TPasLLMSizeInt) div SizeOf(TPasLLMFloat)) div Rows)) then begin
    exit;
   end;

   // Equal layouts reuse the quantized input and its optional interleaved prompt panels.
   Shared:=nil;
   for Previous:=0 to Item-1 do begin
    if (Jobs[Previous].Input=pointer(aInputs[InputIndex])) and (Jobs[Previous].Encoding=Matrix.Tensor.GGMLType) then begin
     Shared:=@Jobs[Previous];
     break;
    end;
   end;
   if not TryHostRows(Matrix.Tensor,nil,aInputs[InputIndex],aWidth,Rows,Base,0.0,Values[Item],@Jobs[Item],Shared) then begin
    exit;
   end;

  end;
 end;

 // Submit the concatenated row space once. Every output retains its own position-major layout.
 Pool:=fHost.Pool;
 if assigned(Pool) and (Total>=64) then begin
  {$if declared(PasMPStaticRanges)}
  Pool.ParallelForStatic(@Jobs,0,Total-1,ProjectionRange,8);
  {$else}
  Pool.Invoke(Pool.ParallelFor(@Jobs,0,Total-1,ProjectionRange,8,PasMPDefaultDepth,nil,0,0,0,false));
  {$ifend}
 end else begin
  ProjectionRange(nil,0,@Jobs,0,Total-1);
 end;
 inc(fStats.CPUProjections,length(Jobs));
 inc(fStats.CPUBatches);
 aOutputs:=Values;
 result:=true;

end;

procedure TPasLLMLanguageWeights.LinearPair(const aFirst,aSecond:string;const aInput:TPasLLMFloatDynamicArray;
                                          const aWidth:TPasLLMInt32;out aLeft,aRight:TPasLLMFloatDynamicArray);
var Rows:TPasLLMFloatDynamicArrayDynamicArray;
begin
 if TryHostBatch([aFirst,aSecond],[aInput],aWidth,nil,Rows) then begin
  aLeft:=Rows[0];
  aRight:=Rows[1];
 end else begin
  aLeft:=LinearRows(aFirst,aInput,aWidth);
  aRight:=LinearRows(aSecond,aInput,aWidth);
 end;
end;

procedure TPasLLMLanguageWeights.LinearQKV(const aQueryName,aKeyName,aValueName:string;const aInput:TPasLLMFloatDynamicArray;
                                         const aWidth:TPasLLMInt32;out aQuery,aKey,aValue:TPasLLMFloatDynamicArray);
var Rows:TPasLLMFloatDynamicArrayDynamicArray;
begin
 if TryHostBatch([aQueryName,aKeyName,aValueName],[aInput],aWidth,nil,Rows) then begin
  aQuery:=Rows[0];
  aKey:=Rows[1];
  aValue:=Rows[2];
 end else begin
  aQuery:=LinearRows(aQueryName,aInput,aWidth);
  aKey:=LinearRows(aKeyName,aInput,aWidth);
  aValue:=LinearRows(aValueName,aInput,aWidth);
 end;
end;

function TPasLLMLanguageWeights.TryDeviceRows(const aName:string;const aInput:TPasLLMFloatDynamicArray;
                                             const aWidth,aOutputs:TPasLLMInt32;out aOutput:TPasLLMFloatDynamicArray;
                                             const aPermutedHeads:boolean):boolean;
var GPU:TPasLLMBackendGPU;
    Context:TPasLLMGPUContext;
    Matrix:TPasLLMPackedMatrix;
    Input:TPasLLMGPUBuffer;
    Positions:TPasLLMInt32;
begin

 result:=false;
 GPU:=DeviceForLayer(aName);
 if not assigned(GPU) then begin
  exit;
 end;
 Context:=GPU.GPUContext;
 Context.Lock.Acquire;
 try
  Matrix:=CachedMatrix(aName);
  Positions:=length(aInput) div aWidth;
  if (not assigned(Matrix)) or (Matrix.PermutedHeads<>aPermutedHeads) or (Matrix.Width<>aWidth) or (Matrix.Rows<>aOutputs) or
     (Positions>65535) or {$if sizeof(pointer)>4}(length(aInput)>high(TPasLLMInt32)) or {$ifend}
     ((TPasLLMInt64(Positions)*aOutputs)>high(TPasLLMInt32)) or
     ((TPasLLMUInt64(max(length(aInput),TPasLLMSizeInt(Positions)*aOutputs))*sizeof(TPasLLMFloat))>Context.MaximumStorageBufferRange) then begin
   exit;
  end;
  Input:=UploadVector(Context,0,aInput,true);
  if (not assigned(Input)) or (not TryPrepareReadback(Context,Positions*aOutputs)) then begin
   exit;
  end;

  // Dispatch all input positions against the resident weights before reading back their result rows.
  GPU.BeginKernelBatch;
  try
   Matrix.RecordRows(GPU,Input,fVectorOutput,Positions,0,aOutputs);
  except
   GPU.EndKernelBatch(false);
   raise;
  end;
  GPU.EndKernelBatch(true);
  SetLength(aOutput,TPasLLMSizeInt(Positions)*aOutputs);
  Context.ReadBuffer(fVectorOutput,0,pointer(aOutput),length(aOutput)*sizeof(TPasLLMFloat));
  CountResident(length(Matrix.fTiles));
  result:=true;
 finally
  Context.Lock.Release;
 end;

end;

// A block can reach a packed matrix before any single position. One position uploads the resident device tiles that the
// block projection binds as well. Each matrix tries this once until the cache is cleared.
procedure TPasLLMLanguageWeights.PrepareDeviceRows(const aName:string;const aWidth,aOutputs:TPasLLMInt32);
var GPU:TPasLLMBackendGPU;
    Context:TPasLLMGPUContext;
    Input,Output:TPasLLMFloatDynamicArray;
    Pending:boolean;
begin

 GPU:=DeviceForLayer(aName);
 if (not assigned(GPU)) or ((aWidth mod 32)<>0) then begin
  exit;
 end;

 // Resident matrices and earlier attempts keep their state.
 Context:=GPU.GPUContext;
 Context.Lock.Acquire;
 try
  Pending:=(not assigned(CachedMatrix(aName))) and (fPreparedRows.IndexOf(aName)<0);
  if Pending then begin
   fPreparedRows.Add(aName);
  end;
 finally
  Context.Lock.Release;
 end;

 // The projected values of the zero position are not needed.
 if Pending then begin
  SetLength(Input,aWidth);
  TryPackedVector(aName,Input,aOutputs,-1,0.0,Output);
 end;

end;

function TPasLLMLanguageWeights.ProjectRows(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aWidth,aExpert:TPasLLMInt32;
                                            const aSoftCap:TPasLLMFloat):TPasLLMFloatDynamicArray;
const TileValues=1024*1024;
var Dims:TPasLLMSafeTensorsShape;
    Part:TPasLLMFloatDynamicArray;
    Inputs,Outputs,First,Count,Rows,Row,Rank,Axis,OutputAxis:TPasLLMInt32;
    Base,Width:TPasLLMInt64;
    Tensor:TPasLLMGGUFTensor;
    Lock:TCriticalSection;
    Mapped:pointer;
    MappedOps:TPasLLMCondLayers;

 // A resident BF16 matrix needs only the input upload and one readback. Reuse both buffers across layers.
 function TryMappedRows(out aOutput:TPasLLMFloatDynamicArray):boolean;
 var Device:TPasLLMBackendGPU;
     Context:TPasLLMGPUContext;
     Matrix,Input:TPasLLMGPUBuffer;
     Bytes,Limit:TPasLLMUInt64;
 begin
  result:=false;
  Device:=DeviceForLayer(aName);
  if not assigned(Device) then begin
   exit;
  end;
  Context:=Device.GPUContext;
  Limit:=(Context.DeviceMemoryBytes div 4)*3;
  Bytes:=TPasLLMUInt64(aWidth)*TPasLLMUInt32(Outputs)*SizeOf(TPasLLMUInt16);
  if (Limit=0) or (Bytes>Context.MaximumStorageBufferRange) or
     ((TPasLLMUInt64(Rows)*TPasLLMUInt32(max(aWidth,Outputs)))>
      min(TPasLLMUInt64(high(TPasLLMInt32)),Context.MaximumStorageBufferRange div SizeOf(TPasLLMFloat))) then begin
   exit;
  end;

  // The tiled path remains available if either the cache or the staging allocation is full.
  Context.Lock.Acquire;
  try
   Matrix:=Context.GetWeight(Mapped,Bytes,self,Limit);
   if not assigned(Matrix) then begin
    exit;
   end;
   Input:=UploadVector(Context,0,aInput,true);
   if (not assigned(Input)) or (not TryPrepareReadback(Context,Rows*Outputs)) then begin
    exit;
   end;

   // Use the same reductions as the packed conditioning layer, including the two-row vector case.
   if Rows<=2 then begin
    Device.DispatchKernel('condvector',[Input,Matrix,fVectorOutput],['depth','count','branches','target1'],
                          [aWidth,Outputs,Rows,Outputs],(Outputs+3) div 4);
   end else begin
    Device.DispatchKernel('condproject',[Input,Matrix,fVectorOutput],['rows','columns','depth','format'],
                          [Rows,Outputs,aWidth,1],(Outputs+15) div 16,(Rows+15) div 16);
   end;
   SetLength(aOutput,Rows*Outputs);
   Context.ReadBuffer(fVectorOutput,0,pointer(aOutput),length(aOutput)*SizeOf(TPasLLMFloat));
   inc(fStats.GPUProjections);
   result:=true;
  finally
   Context.Lock.Release;
  end;
 end;

 function ProjectMappedTile:TPasLLMFloatDynamicArray;
 var Matrix:TPasLLMTensor;
     Address:TPasLLMPtrUInt;
 begin

  Address:=TPasLLMPtrUInt(Mapped)+(TPasLLMPtrUInt(First)*TPasLLMPtrUInt(aWidth)*SizeOf(TPasLLMUInt16));
  Matrix:=TPasLLMTensor.Create(pointer(Address),TPasLLMTensorDataType.BF16,[TPasLLMSizeInt(Count)*aWidth]);
  try
   MappedOps.BeginLayer;
   try
    result:=MappedOps.Read(MappedOps.ProjectPacked(MappedOps.Load(aInput,aWidth),Matrix,self));
    if MappedOps<>fHost then begin
     inc(fStats.GPUProjections);
    end;
   finally
    MappedOps.EndLayer;
   end;
  finally
   Matrix.Free;
  end;

 end;

begin

 Dims:=Shape(aName);
 Rank:=length(Dims);
 OutputAxis:=ord(aExpert>=0);
 if (Rank<(OutputAxis+2)) or ((aExpert>=0) and (Rank<>3)) then begin
  raise EConvertError.Create('Invalid matrix rank: '+aName);
 end;

 // Spatial and temporal patch filters flatten the axes following the output channel.
 Width:=1;
 for Axis:=OutputAxis+1 to Rank-1 do begin
  if (Dims[Axis]<1) or (Width>(High(TPasLLMInt32) div Dims[Axis])) then begin
   raise ERangeError.Create('Invalid projection width: '+aName);
  end;
  Width:=Width*Dims[Axis];
 end;
 if ((aWidth<=0) or (Width<>aWidth)) or ((length(aInput)=0) or ((length(aInput) mod aWidth)<>0)) then begin
  raise EConvertError.Create('Invalid projection input: '+aName);
 end;

 Rows:=length(aInput) div aWidth;
 if (Dims[OutputAxis]<1) or (Dims[OutputAxis]>High(TPasLLMInt32)) or
    (Dims[OutputAxis]>((High(TPasLLMSizeInt) div SizeOf(TPasLLMFloat)) div Rows)) then begin
  raise ERangeError.Create('Invalid projection output width: '+aName);
 end;

 Outputs:=Dims[OutputAxis];
 Base:=0;
 if aExpert>=0 then begin
  if aExpert>=Dims[0] then begin
   raise ERangeError.Create('Expert outside tensor: '+aName);
  end;
  Base:=(TPasLLMInt64(aExpert)*Outputs)*aWidth;
 end;

 // Tiered expert placement keeps its own admission and eviction policy.
 if fGGUF and ((aExpert<0) or (fPlacement=TPasLLMLanguagePlacement.Layers)) then begin
  if (Rows=1) and ((aWidth mod 32)=0) then begin
   if TryPackedVector(aName,aInput,Outputs,aExpert,aSoftCap,result) then begin
    exit;
   end;
  end;
  if not assigned(DeviceForLayer(aName)) then begin
   Tensor:=PackedSource(aName,Lock);
   if TryHostRows(Tensor,Lock,aInput,aWidth,Outputs,Base,aSoftCap,result) then begin
    exit;
   end;
   if (Rows>1) and (aExpert<0) and (aSoftCap=0.0) and TryPackedRows(aName,aInput,aWidth,Outputs,result) then begin
    exit;
   end;
  end else if (Rows>1) and (aExpert<0) and (aSoftCap=0.0) then begin
   PrepareDeviceRows(aName,aWidth,Outputs);
   if TryDeviceRows(aName,aInput,aWidth,Outputs,result) then begin
    exit;
   end;
   if TryPackedRows(aName,aInput,aWidth,Outputs,result) then begin
    exit;
   end;
  end;
 end;

 // Read only the selected expert and bounded output tiles, including for the vocabulary head.
 First:=0;
 Inputs:=max(1,TileValues div aWidth);
 Mapped:=nil;
 MappedOps:=nil;
 if fUseMappedBF16 and (not fGGUF) and (aExpert<0) and (Rank=2) and (aSoftCap=0.0) and (not odd(aWidth)) then begin
  if assigned(DeviceForLayer(aName)) then begin
   MappedOps:=fOps;
  end else if fMappedHostBF16 then begin
   MappedOps:=fHost;
  end;
  if assigned(MappedOps) then begin
   Mapped:=MappedBF16(aName);
  end;
  if assigned(Mapped) then begin
   // Keep weights in their checkpoint representation across calls. Bound each device buffer to 64 MiB.
   Inputs:=max(1,((64*1024*1024) div SizeOf(TPasLLMUInt16)) div aWidth);
   if Outputs<=Inputs then begin
    Count:=Outputs;
    if TryMappedRows(Part) then begin
     result:=Part;
    end else begin
     result:=ProjectMappedTile;
    end;
    exit;
   end;
  end;
 end;

 SetLength(result,TPasLLMSizeInt(Rows)*Outputs);
 while First<Outputs do begin

  Count:=min(Outputs-First,Inputs);
  if assigned(Mapped) then begin
   Part:=ProjectMappedTile;
  end else begin
   Part:=ProjectTile(aName,aExpert,aWidth,aInput,Base+(TPasLLMInt64(First)*aWidth),TPasLLMInt64(Count)*aWidth,Slice,aSoftCap);
  end;

  for Row:=0 to Rows-1 do begin
   Move(Part[Row*Count],result[(TPasLLMSizeInt(Row)*Outputs)+First],Count*SizeOf(TPasLLMFloat));
  end;
  inc(First,Count);

 end;

end;

{ TPasLLMLanguageSnapshot }

constructor TPasLLMLanguageSnapshot.Create(const aWeights:TPasLLMLanguageWeights;const aPosition:TPasLLMInt32);
begin
 inherited Create;
 fWeights:=aWeights;
 fPosition:=aPosition;
 fPinned:=false;
 fValid:=true;
 fCopies:=nil;
 fHostBytes:=0;
 fDeviceBytes:=0;
end;

destructor TPasLLMLanguageSnapshot.Destroy;
var Context:TPasLLMGPUContext;
begin

 // Device copies are freed under the lock of their context.
 if assigned(fWeights) then begin
  fWeights.fSnapshots.Remove(self);
  if (fDeviceBytes>0) and (fWeights.fOps is TPasLLMCondLayersGPU) then begin
   Context:=TPasLLMCondLayersGPU(fWeights.fOps).Backend.GPUContext;
   Context.Lock.Acquire;
   try
    ReleaseDevice;
   finally
    Context.Lock.Release;
   end;
  end;
 end;
 ReleaseDevice;
 fCopies:=nil;

 inherited Destroy;

end;

// The caller holds the lock of the device context.
procedure TPasLLMLanguageSnapshot.ReleaseDevice;
var Index:TPasLLMInt32;
begin
 for Index:=0 to length(fCopies)-1 do begin
  if assigned(fCopies[Index].Device) then begin
   FreeAndNil(fCopies[Index].Device);
   fValid:=false;
  end;
 end;
 fDeviceBytes:=0;
end;

{ TPasLLMLanguageDecoder }

constructor TPasLLMLanguageDecoder.Create(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject);
begin

 inherited Create;

 fWeights:=aWeights;
 fNorms:=TPasLLMStringHashMap<TPasLLMFloatDynamicArray>.Create(nil);
 fRootConfig:=aConfig;
 fConfig:=aConfig.Properties['text_config'] as TPasJSONItemObject;
 if not assigned(fConfig) then begin
  fConfig:=fRootConfig;
 end;

end;

destructor TPasLLMLanguageDecoder.Destroy;
begin
 ClearVerification;
 FreeAndNil(fNorms);
 inherited Destroy;
end;

// Each decoder owns the immutable scales read from either a GGUF tensor or a SafeTensors shard.
function TPasLLMLanguageDecoder.ReadNorm(const aName:string):TPasLLMFloatDynamicArray;
var Key:TPasLLMUTF8String;
begin
 Key:=TPasLLMUTF8String(aName);
 if not fNorms.TryGet(Key,result) then begin
  result:=fWeights.Read(aName);
  fNorms.Add(Key,result);
 end;
end;

procedure TPasLLMLanguageDecoder.CacheNorm(const aName:string);
begin
 if fWeights.Has(aName) then begin
  ReadNorm(aName);
 end;
end;

function TPasLLMLanguageDecoder.EncodeAudio(const aAudio:TPasLLMLanguageAudio):TPasLLMFloatDynamicArray;
begin
 result:=nil;
 raise EArgumentException.Create('The selected decoder does not support audio input');
end;

function TPasLLMLanguageDecoder.OutputWeight:string;
begin
 if fWeights.Has('lm_head.weight') then begin
  result:='lm_head.weight';
 end else if fWeights.Has('model.language_model.embed_tokens.weight') then begin
  result:='model.language_model.embed_tokens.weight';
 end else begin
  result:='model.embed_tokens.weight';
 end;
end;

function TPasLLMLanguageDecoder.OutputSoftCap:TPasLLMFloat;
begin
 result:=0.0;
end;

function TPasLLMLanguageDecoder.OutputVocabulary(const aProjected:TPasLLMInt32):TPasLLMInt32;
begin
 result:=aProjected;
end;

function TPasLLMLanguageDecoder.Logits(const aHidden:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
begin
 result:=fWeights.Linear(OutputWeight,aHidden,-1,OutputSoftCap);
end;

function TPasLLMLanguageDecoder.LogitsRows(const aRows:TPasLLMFloatDynamicArrayDynamicArray):TPasLLMFloatDynamicArrayDynamicArray;
var Inputs,Outputs:TPasLLMFloatDynamicArray;
    Row,Width,Stride,Vocabulary:TPasLLMInt32;
    Column:TPasLLMSizeInt;
    Cap:TPasLLMFloat;
begin

 // Pack the final normalized vectors as rows of a single vocabulary projection.
 if (length(aRows)=0) or (length(aRows)>PasLLMVerifyBlockLimit) then begin
  raise ERangeError.Create('Invalid language output block size');
 end;

 Width:=length(aRows[0]);
 if (Width=0) or (Width>((high(TPasLLMSizeInt) div SizeOf(TPasLLMFloat)) div length(aRows))) then begin
  raise ERangeError.Create('Invalid language output width');
 end;

 SetLength(Inputs,TPasLLMSizeInt(length(aRows))*Width);
 for Row:=0 to length(aRows)-1 do begin
  if length(aRows[Row])<>Width then begin
   raise ERangeError.Create('Inconsistent language output width');
  end;
  Move(aRows[Row][0],Inputs[TPasLLMSizeInt(Row)*Width],Width*SizeOf(TPasLLMFloat));
 end;

 Outputs:=fWeights.VerifyLinearRows(OutputWeight,Inputs,Width);

 Stride:=length(Outputs) div length(aRows);
 Vocabulary:=OutputVocabulary(Stride);
 if (Vocabulary<=0) or (Vocabulary>Stride) or ((length(Outputs) mod length(aRows))<>0) then begin
  raise ERangeError.Create('Invalid language output vocabulary');
 end;

 // Discard padding separately in each row. Capping applies to logits after the full dot product.
 result:=nil;
 SetLength(result,length(aRows));
 Cap:=OutputSoftCap;
 for Row:=0 to length(aRows)-1 do begin

  result[Row]:=copy(Outputs,TPasLLMSizeInt(Row)*Stride,Vocabulary);
  if Cap>0.0 then begin
   for Column:=0 to Vocabulary-1 do begin
    result[Row][Column]:=Cap*tanh(result[Row][Column]/Cap);
   end;
  end;

 end;

end;

function TPasLLMLanguageDecoder.Verifying:boolean;
begin
 result:=length(fVerifyRows)>0;
end;

function TPasLLMLanguageDecoder.NeedsVerifyBase:boolean;
begin
 result:=true;
end;

function TPasLLMLanguageDecoder.LayerStates(const aLayer:TPasLLMInt32):TPasLLMLanguageStates;
begin
 result:=nil;
end;

function TPasLLMLanguageDecoder.CollectLayerStates(const aSlots:TPasLLMInt32):TPasLLMLanguageStates;
var Layer,Index,Count:TPasLLMInt32;
    States:TPasLLMLanguageStates;
begin

 result:=nil;
 Count:=0;
 for Layer:=0 to aSlots-1 do begin
  States:=LayerStates(Layer);
  if Count+length(States)>length(result) then begin
   SetLength(result,(Count*2)+length(States)+16);
  end;
  for Index:=0 to length(States)-1 do begin
   result[Count]:=States[Index];
   inc(Count);
  end;
 end;
 SetLength(result,Count);

end;

procedure TPasLLMLanguageDecoder.CaptureVerifyStates(const aRow,aSlot:TPasLLMInt32;const aStates:TPasLLMLanguageStates;
                                                    const aRecording:boolean);
var Snapshot:TPasLLMLanguageSnapshot;
    Row:PPasLLMLanguageVerifyRow;
begin

 // The final row is already live in the decoder. Only intermediate prefixes need copies.
 if not Verifying then begin
  exit;
 end;
 if (aRow<0) or (aRow>=length(fVerifyRows)) or (aSlot<0) then begin
  raise ERangeError.Create('Invalid speculative layer or row');
 end;
 if (aRow=length(fVerifyRows)-1) or (length(aStates)=0) then begin
  exit;
 end;

 Row:=@fVerifyRows[aRow];
 if length(Row^.Layers)<=aSlot then begin
  SetLength(Row^.Layers,(aSlot*2)+16);
 end;
 if assigned(Row^.Layers[aSlot]) then begin
  raise EInvalidOperation.Create('Speculative layer captured twice');
 end;

 Snapshot:=fWeights.SaveStates(fVerifyPosition+aRow+1,aStates,aRecording);
 if not assigned(Snapshot) then begin
  raise EOutOfMemory.Create('Cannot retain speculative layer state');
 end;
 Row^.Layers[aSlot]:=Snapshot;

end;

procedure TPasLLMLanguageDecoder.CaptureVerifyHidden(const aRow:TPasLLMInt32;const aHidden:TPasLLMFloatDynamicArray);
begin
 if Verifying then begin
  if (aRow<0) or (aRow>=length(fVerifyRows)) then begin
   raise ERangeError.Create('Invalid speculative hidden row');
  end;
  fVerifyRows[aRow].Hidden:=copy(aHidden);
 end;
end;

function TPasLLMLanguageDecoder.VerifiedHidden(const aRow:TPasLLMInt32):TPasLLMFloatDynamicArray;
begin
 if (aRow<0) or (aRow>=length(fVerifyRows)) or (length(fVerifyRows[aRow].Hidden)=0) then begin
  raise ERangeError.Create('No speculative hidden state at this row');
 end;
 result:=fVerifyRows[aRow].Hidden;
end;

procedure TPasLLMLanguageDecoder.VerifyRows(const aTokens:array of TPasLLMInt32;const aPosition,aRoPE:TPasLLMInt32;
                                           out aRows:TPasLLMFloatDynamicArrayDynamicArray);
begin
 aRows:=nil;
 raise EInvalidOperation.Create('The selected decoder has no verification block implementation');
end;

procedure TPasLLMLanguageDecoder.BeginVerification(const aTokens:array of TPasLLMInt32;const aPosition,aRoPE:TPasLLMInt32;
                                                  out aRows:TPasLLMFloatDynamicArrayDynamicArray);
var Row:TPasLLMInt32;
    States:TPasLLMLanguageStates;
begin

 if Verifying or (aPosition<>CachedPositions) or (length(aTokens)=0) or (length(aTokens)>PasLLMVerifyBlockLimit) or
    (aPosition>(high(TPasLLMInt32)-length(aTokens))) then begin
  raise EInvalidOperation.Create('Invalid speculative block or decoder position');
 end;

 // Commit(0) at the empty prefix simply resets the decoder. Plain attention needs only its length.
 fVerifyPosition:=aPosition;
 SetLength(fVerifyRows,length(aTokens));
 try
  if (aPosition>0) and NeedsVerifyBase then begin
   States:=MutableStates;
   if length(States)>0 then begin
    fVerifyBase:=fWeights.SaveStates(aPosition,States);
    if not assigned(fVerifyBase) then begin
     raise EOutOfMemory.Create('Cannot retain the start of the speculative block');
    end;
   end;
  end;

  inc(fWeights.fVerifyProjections);
  try
   VerifyRows(aTokens,aPosition,aRoPE,aRows);
  finally
   dec(fWeights.fVerifyProjections);
  end;

  if (length(aRows)<>length(aTokens)) or (CachedPositions<>aPosition+length(aTokens)) then begin
   raise EInvalidOperation.Create('Decoder did not evaluate the full speculative block');
  end;
  for Row:=0 to length(aTokens)-1 do begin
   if length(fVerifyRows[Row].Hidden)=0 then begin
    raise EInvalidOperation.Create('Decoder did not capture a speculative hidden state');
   end;
  end;

 except
  ClearVerification;
  raise;
 end;

end;

procedure TPasLLMLanguageDecoder.CommitVerifyRows(const aCount:TPasLLMInt32);
var Slot:TPasLLMInt32;
    Snapshot:TPasLLMLanguageSnapshot;
begin

 if aCount=length(fVerifyRows) then begin
  exit;
 end;

 if aCount=0 then begin
  if fVerifyPosition=0 then begin
   Reset;
   exit;
  end;
  if assigned(fVerifyBase) then begin
   RestoreSnapshot(fVerifyBase);
   exit;
  end;
 end else begin

  // KV rows are append-only. Restore only the memories and rings that later rows modified.
  for Slot:=0 to length(fVerifyRows[aCount-1].Layers)-1 do begin
   Snapshot:=fVerifyRows[aCount-1].Layers[Slot];
   if assigned(Snapshot) then begin
    fWeights.RestoreStates(Snapshot,LayerStates(Slot));
   end;
  end;

 end;
 Truncate(fVerifyPosition+aCount);

end;

procedure TPasLLMLanguageDecoder.FinishVerification(const aCount:TPasLLMInt32);
begin
 if (not Verifying) or (aCount<0) or (aCount>length(fVerifyRows)) then begin
  raise ERangeError.Create('Invalid number of accepted speculative rows');
 end;
 CommitVerifyRows(aCount);
 ClearVerification;
end;

procedure TPasLLMLanguageDecoder.ClearVerification;
var Row,Slot:TPasLLMInt32;
begin

 for Row:=0 to length(fVerifyRows)-1 do begin
  for Slot:=0 to length(fVerifyRows[Row].Layers)-1 do begin
   FreeAndNil(fVerifyRows[Row].Layers[Slot]);
  end;
 end;
 fVerifyRows:=nil;
 FreeAndNil(fVerifyBase);

end;

function TPasLLMLanguageDecoder.CachedPositions:TPasLLMInt32;
begin
 result:=-1;
end;

function TPasLLMLanguageDecoder.MutableStates:TPasLLMLanguageStates;
begin
 result:=nil;
end;

procedure TPasLLMLanguageDecoder.Truncate(const aPosition:TPasLLMInt32);
begin
 raise EInvalidOperation.Create('The selected decoder cannot shorten its cached prefix');
end;

// Nil when the decoder holds no prefix it could resume from or the device cannot hold the copies.
function TPasLLMLanguageDecoder.SaveSnapshot:TPasLLMLanguageSnapshot;
var Position:TPasLLMInt32;
begin
 Position:=CachedPositions;
 if Position>0 then begin
  result:=fWeights.SaveStates(Position,MutableStates);
 end else begin
  result:=nil;
 end;
end;

// The key/value rows before the position are still those of the snapshot when the prefix has not changed since.
procedure TPasLLMLanguageDecoder.RestoreSnapshot(const aSnapshot:TPasLLMLanguageSnapshot);
begin
 if (aSnapshot.Position<=0) or (aSnapshot.Position>CachedPositions) then begin
  raise ERangeError.Create('Language snapshot outside the cached prefix');
 end;
 fWeights.RestoreStates(aSnapshot,MutableStates);
 Truncate(aSnapshot.Position);
end;

end.
