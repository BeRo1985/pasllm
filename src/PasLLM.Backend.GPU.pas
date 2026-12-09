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
unit PasLLM.Backend.GPU;
{$i PasLLM.inc}

interface

uses SysUtils,
     Classes,
     SyncObjs,
     Math,
     PasLLM.Collections,
     PasMP,
     PasLLM.Types,
     PasLLM.Tensor,
     PasLLM.Graph,
     PasLLM.Backend,
     GUSL.ShaderLanguage.Types,
     GUSL.ShaderLanguage;

// Maximum number of 32-bit words in a kernel's push constants.
const PasLLMGPUMaximumPushConstantWords=32;

// Cached weights leave room for active inference buffers. A growing KV history still leaves room for scratch allocations.
const PasLLMGPUWeightCacheReserve=TPasLLMUInt64(2) shl 30;
      PasLLMGPUHistoryReserve=TPasLLMUInt64(256) shl 20;

type EPasLLMBackendGPU=class(Exception);

     TPasLLMGPUPushConstantData=array[0..PasLLMGPUMaximumPushConstantWords-1] of TPasLLMUInt32;

     TPasLLMGPUBufferUsage=(DeviceLocal,Upload,ReadBack);

     // Device storage with a known byte size and backend resource.
     { TPasLLMGPUBuffer }
     TPasLLMGPUBuffer=class
      private
       fResource:TObject;
       fSize:TPasLLMSizeUInt;
      public
       constructor Create(const aResource:TObject;const aSize:TPasLLMSizeUInt); reintroduce;
       destructor Destroy; override;
       property Resource:TObject read fResource;
       property Size:TPasLLMSizeUInt read fSize;
     end;

     // Compiled compute kernel with reflected arguments and push constants.
     { TPasLLMGPUKernel }
     TPasLLMGPUKernel=class
      protected
       fName:TPasLLMUTF8String; // Name of the kernel source
       fCountBindings:TPasLLMInt32; // Storage buffers of the kernel, bindings 0 to fCountBindings-1
       fPushConstantNames:TPasLLMUTF8StringDynamicArray; // Names of the push constants
       fPushConstantOffsets:TPasLLMInt32DynamicArray; // Byte offsets of the push constants
       fPushConstantSize:TPasLLMInt32; // Bytes of the push constant block
       fWorkgroupSize:array[0..2] of TPasLLMUInt32; // Size of a workgroup
       function PushConstantOffset(const aName:TPasLLMUTF8String):TPasLLMInt32;
       procedure SetLayout(const aReflection:TGUSLReflection);
      public
       constructor Create(const aName:TPasLLMUTF8String); reintroduce;
       destructor Destroy; override;
       procedure SetUInt32(var aData:TPasLLMGPUPushConstantData;const aName:TPasLLMUTF8String;const aValue:TPasLLMUInt32);
       procedure SetFloat(var aData:TPasLLMGPUPushConstantData;const aName:TPasLLMUTF8String;const aValue:TPasLLMFloat);
       property Name:TPasLLMUTF8String read fName;
       property CountBindings:TPasLLMInt32 read fCountBindings;
     end;

     TPasLLMGPUPointers=array of Pointer;

     { TPasLLMGPUContextWeight }

     // Device copy of model data the backends read but never write
     TPasLLMGPUContextWeight=record
      Data:Pointer; // Host memory, for a list of experts that of the first one
      Size:TPasLLMSizeInt; // Bytes of the device copy
      Buffer:TPasLLMGPUBuffer; // Device copy
      Owner:TObject; // Model the data belongs to
      Experts:TPasLLMGPUPointers; // Host memory of each expert of a list, nil for plain data
     end;

     TPasLLMGPUContextWeights=array of TPasLLMGPUContextWeight;

     TPasLLMGPUContextWeightIndices=TPasLLMHashMap<Pointer,TPasLLMInt32>;

     TPasLLMGPUContextKernels=TPasLLMStringHashMap<TPasLLMGPUKernel>;

     TPasLLMGPUShortRequest=record
      Rows,BlockBytes:TPasLLMInt32;
      Prompt:boolean;
     end;

     // Owns compute kernels, device buffers and cached model weights.
     { TPasLLMGPUContext }
     TPasLLMGPUContext=class
      private
       fKernels:TPasLLMGPUContextKernels; // Compiled kernels by name and specialization
       fShortKernels,fPromptKernels:TPasLLMGPUContextKernels;
       fShortLock,fPromptLock,fQueueLock,fProjectionCompilerLock:TPasMPCriticalSection;
       fRequests:array of TPasLLMGPUShortRequest;
       fNextRequest:TPasLLMSizeInt;
       fWorkAvailable,fWorkComplete:TEvent;
       fWorker:TThread;
       fVectorCompiler,fMatrixCompiler:TGUSLCompiler;
       fWeights:TPasLLMGPUContextWeights; // Device copies of model weights
       fCountWeights:TPasLLMInt32;
       fWeightIndices:TPasLLMGPUContextWeightIndices; // Index in fWeights by host pointer
       fExpertIndices:TPasLLMGPUContextWeightIndices; // Index in fWeights of a list of experts by its first expert
       fTables:TPasLLMGPUBuffer; // Levels of Q40NL and Q41NL
       fLock:TPasMPCriticalSection; // One execution at a time
       function CachedProjection(const aRows,aBlockBytes:TPasLLMUInt32;const aPrompt,aCompile:boolean):TPasLLMGPUKernel;
       procedure RunShortRequests;
       function ResolveModule(const aName:TPasLLMUTF8String;out aSource:TPasLLMUTF8String):boolean;
      protected
       fCompiler:TGUSLCompiler;
       fDeviceMemoryBytes:TPasLLMUInt64;
       fMaximumStorageBufferRange:TPasLLMUInt64;
       fCapabilities:TGUSLCapabilities; // What the kernels may use on this device
       fMatMulGroupSize:TPasLLMUInt32;
       fMatMulRowsPerGroup:TPasLLMUInt32;
       fNormGroupSize:TPasLLMUInt32;
       fAttentionGroupSize:TPasLLMUInt32;
       fPromptMatrixPositions:TPasLLMInt32; // Fewest positions for the prompt kernel of packed GGUF rows
       fPromptMatrixBF16Positions:TPasLLMInt32; // Fewest positions for the prompt kernel of packed BF16 rows
       procedure InitializeTables;
       function AvailableDeviceMemoryBytes:TPasLLMUInt64; virtual;
       procedure ClearResources;
       function CreateWeightBuffer(const aData:Pointer;const aSize:TPasLLMSizeInt):TPasLLMGPUBuffer; virtual;
       procedure WriteArena(const aBuffer:TPasLLMGPUBuffer;const aData:Pointer;const aSize:TPasLLMSizeInt); virtual; abstract;
       function CreateKernel(const aName:TPasLLMUTF8String;const aSpecNames:array of TPasLLMUTF8String;const aSpecValues:array of TPasLLMUInt32):TPasLLMGPUKernel; virtual; abstract;
      public
       // Hold Lock when retiring application-owned buffers after queued device work.
       procedure WaitIdle; virtual; abstract;
       constructor Create; reintroduce;
       destructor Destroy; override;
       function AllocateBuffer(const aSize:TPasLLMSizeInt;const aUsage:TPasLLMGPUBufferUsage):TPasLLMGPUBuffer; virtual; abstract;
       // Optional persistent storage. Insufficient memory returns nil, other failures propagate.
       function TryAllocateBuffer(const aSize:TPasLLMSizeInt;const aUsage:TPasLLMGPUBufferUsage):TPasLLMGPUBuffer; virtual;
       function TryAllocateDeviceBuffer(const aSize:TPasLLMSizeInt):TPasLLMGPUBuffer; virtual;
       function CanCacheDeviceBuffer(const aBytes:TPasLLMUInt64;const aReserveLimit:TPasLLMUInt64=PasLLMGPUWeightCacheReserve):boolean;
       procedure WriteBuffer(const aBuffer:TPasLLMGPUBuffer;const aOffset:TPasLLMSizeInt;const aData:Pointer;const aSize:TPasLLMSizeInt); virtual; abstract;
       procedure ReadBuffer(const aBuffer:TPasLLMGPUBuffer;const aOffset:TPasLLMSizeInt;const aData:Pointer;const aSize:TPasLLMSizeInt); virtual; abstract;
       // The named specialization. A lookup with aCompile=false returns nil for a cold pipeline.
       function GetKernel(const aName:TPasLLMUTF8String;const aSpecNames:array of TPasLLMUTF8String;const aSpecValues:array of TPasLLMUInt32;
                          const aCompile:boolean=true):TPasLLMGPUKernel;
       function CompileKernel(const aName,aSource:TPasLLMUTF8String;const aTarget:TGUSLTarget):boolean;
       function KernelCompiler(const aName,aSource:TPasLLMUTF8String;const aTarget:TGUSLTarget;const aError:ExceptClass):TGUSLCompiler;
       function ShortKernel(const aPositions,aBlockBytes:TPasLLMInt32):TPasLLMGPUKernel;
       procedure PrepareShortKernels(const aMaximumRows:TPasLLMInt32;const aBlockBytes:array of TPasLLMInt32;const aPromptTiles:boolean=false);
       procedure WaitForShortKernels;
       // The device copy of read-only model data, uploaded on first use
       // A nonzero cache limit lets callers stream a weight when it would exceed the budget.
       function GetWeight(const aData:Pointer;const aSize:TPasLLMSizeInt;const aOwner:TObject;
                          const aCacheLimit:TPasLLMUInt64=0):TPasLLMGPUBuffer;
       // The experts of a list one after the other in one device buffer, aExpertSize bytes each, uploaded on first use
       function GetExperts(const aExperts:TPasLLMTensors;const aExpertSize:TPasLLMSizeInt;const aOwner:TObject):TPasLLMGPUBuffer;
       // Frees the device copies of the data of a model
       procedure ReleaseWeights(const aOwner:TObject);
       property LookupTables:TPasLLMGPUBuffer read fTables;
       property Compiler:TGUSLCompiler read fCompiler;
       property Lock:TPasMPCriticalSection read fLock;
       property Capabilities:TGUSLCapabilities read fCapabilities;
       property DeviceMemoryBytes:TPasLLMUInt64 read fDeviceMemoryBytes;
       property MaximumStorageBufferRange:TPasLLMUInt64 read fMaximumStorageBufferRange;
       property PromptMatrixPositions:TPasLLMInt32 read fPromptMatrixPositions;
       property PromptMatrixBF16Positions:TPasLLMInt32 read fPromptMatrixBF16Positions;
     end;

     { TPasLLMGPULocation }

     // Where the data of a tensor lies on the device
     TPasLLMGPULocation=record
      Buffer:TPasLLMGPUBuffer;
      Offset:TPasLLMSizeInt; // Bytes from the start of the buffer
     end;

     { TPasLLMGPUMirror }

     // Device copy of host memory of the caller: a key or value cache, a vector of a model, a bound result
     TPasLLMGPUMirror=record
      Data:Pointer;
      Size:TPasLLMSizeInt;
      Buffer:TPasLLMGPUBuffer;
     end;

     PPasLLMGPUMirror=^TPasLLMGPUMirror;
     TPasLLMGPUMirrors=array of TPasLLMGPUMirror;

     TPasLLMGPUMirrorIndices=TPasLLMHashMap<Pointer,TPasLLMInt32>;

     TPasLLMGPUArenaOffsets=TPasLLMStringHashMap<TPasLLMSizeInt>;

     TPasLLMGPUNodeArenaOffsets=array of TPasLLMSizeInt;

     { TPasLLMBackendGPU }

     // Computes graphs on the GPU device of a context. Weights are uploaded once into the context, the memory the
     // caller binds into graphs (caches, vectors, results) gets copies in this backend, on which the device is then the
     // authority; ReadBackHostData and HostDataChanged keep the host side in step where the caller needs it. Small data
     // of an execution (token ids, embedding rows, sines and cosines) goes through a host visible arena.
     TPasLLMBackendGPU=class(TPasLLMBackend)
      private
       fContext:TPasLLMGPUContext;
       fOwner:TObject; // Model the weights belong to
       fIntermediate:TPasLLMGPUBuffer; // Buffer plan of the executor on the device
       fIntermediateSize:TPasLLMSizeInt;
       fAttentionTiles:TPasLLMGPUBuffer; // Partial softmax sums shared by successive attention nodes
       fArena:TPasLLMGPUBuffer; // Host visible data of an execution
       fArenaSize:TPasLLMSizeInt;
       fArenaData:TPasLLMUInt8DynamicArray; // Host side of the arena while it is filled
       fArenaUsed:TPasLLMSizeInt;
       fArenaOffsets:TPasLLMGPUNodeArenaOffsets; // Arena offset of each node, -1 for none
       fTableOffsets:TPasLLMGPUArenaOffsets; // Arena offsets of the sine and cosine tables by their parameters
       fMirrors:TPasLLMGPUMirrors;
       fCountMirrors:TPasLLMInt32;
       fMirrorIndices:TPasLLMGPUMirrorIndices;
       fLocked:Boolean; // True between BeginGraph and EndGraph
       function MirrorBuffer(const aData:Pointer;const aSize:TPasLLMSizeInt;const aUpload:Boolean):TPasLLMGPUBuffer;
       function Locate(const aTensor:TPasLLMGraphTensor):TPasLLMGPULocation;
       function ArenaAppend(const aData:Pointer;const aSize:TPasLLMSizeInt):TPasLLMSizeInt;
       function TableOffset(const aHeadDim,aPosition,aColumns,aRotaryDim:TPasLLMInt32;const aTheta:TPasLLMFloat):TPasLLMSizeInt;
       procedure PrepareNode(const aTensor:TPasLLMGraphTensor);
       procedure PrepareGraph(const aGraph:TPasLLMGraph;const aBufferSize:TPasLLMSizeInt);
       procedure SetRows(const aKernel:TPasLLMGPUKernel;var aData:TPasLLMGPUPushConstantData;const aPrefix:TPasLLMUTF8String;const aTensor:TPasLLMGraphTensor;const aLocation:TPasLLMGPULocation;const aElementSize:TPasLLMSizeInt);
       function AttentionTileCount(const aTensor:TPasLLMGraphTensor;out aColumns:TPasLLMSizeInt):TPasLLMSizeInt;
       procedure RecordNode(const aTensor:TPasLLMGraphTensor);
      protected
       procedure BeginCommands; virtual; abstract;
       procedure ReleaseCommands; virtual;
       procedure Barrier; virtual; abstract;
       procedure Submit; virtual; abstract;
       procedure CopyBuffer(const aSource,aDestination:TPasLLMGPUBuffer;const aSourceOffset,aDestinationOffset,aSize:TPasLLMSizeInt); virtual; abstract;
       procedure RecordDispatch(const aKernel:TPasLLMGPUKernel;const aBuffers:array of TPasLLMGPUBuffer;const aData:TPasLLMGPUPushConstantData;const aGroupsX,aGroupsY,aGroupsZ:TPasLLMUInt32); virtual; abstract;
      public
       constructor Create(const aContext:TPasLLMGPUContext;const aOwner:TObject); reintroduce;
       destructor Destroy; override;
       // Synchronously run one kernel on resident buffers while the caller holds the context lock.
       procedure DispatchKernel(const aName:TPasLLMUTF8String;const aBuffers:array of TPasLLMGPUBuffer;
                          const aNames:array of TPasLLMUTF8String;const aValues:array of TPasLLMUInt32;
                          const aGroupsX:TPasLLMUInt32;const aGroupsY:TPasLLMUInt32=1;const aGroupsZ:TPasLLMUInt32=1);

       // Record dependent kernels under the same context lock and wait once for the entire batch.
       procedure BeginKernelBatch;
       procedure RecordKernel(const aKernel:TPasLLMGPUKernel;const aBuffers:array of TPasLLMGPUBuffer;
                              const aNames:array of TPasLLMUTF8String;const aValues:array of TPasLLMUInt32;
                              const aGroupsX:TPasLLMUInt32;const aGroupsY:TPasLLMUInt32=1;const aGroupsZ:TPasLLMUInt32=1;
                              const aBarrier:boolean=true);
       procedure RecordSoftCap(const aBuffer:TPasLLMGPUBuffer;const aCount:TPasLLMInt32;const aCap:TPasLLMFloat);
       // Record a copy between two device buffers within a kernel batch.
       procedure RecordCopy(const aSource,aDestination:TPasLLMGPUBuffer;const aSourceOffset,aDestinationOffset,aSize:TPasLLMSizeInt;
                            const aBarrier:boolean=true);
       procedure EndKernelBatch(const aSubmit:boolean);
       function Supports(const aTensor:TPasLLMGraphTensor):Boolean; override;
       procedure Compute(const aTensor:TPasLLMGraphTensor); override;
       procedure BeginGraph(const aGraph:TPasLLMGraph;const aBufferSize:TPasLLMSizeInt); override;
       procedure EndGraph(const aGraph:TPasLLMGraph); override;
       function CanExecuteGraph:Boolean; override;
       procedure ExecuteGraph(const aGraph:TPasLLMGraph); override;
       procedure ExecuteRange(const aGraph:TPasLLMGraph;const aFirst,aLast:TPasLLMInt32); override;
       procedure UploadNode(const aTensor:TPasLLMGraphTensor); override;
       procedure DownloadNode(const aTensor:TPasLLMGraphTensor); override;
       procedure UpdateMirror(const aTensor:TPasLLMGraphTensor); override;
       procedure ReadBackHostData(const aData:Pointer;const aSize:TPasLLMSizeInt); override;
       procedure HostDataChanged(const aData:Pointer;const aSize:TPasLLMSizeInt); override;
       procedure ReleaseHostMirror(const aData:Pointer;const aReadBack:boolean); override;
      public
       property GPUContext:TPasLLMGPUContext read fContext;
     end;

implementation

uses {$if defined(darwin) or defined(macos)}PasLLM.Metal.API,{$ifend}
     PasLLM.Backend.CPU,
     PasLLM.Kernels;

// Maximum workgroups in a dispatch dimension.
const MaximumGroups=65535;
      ArenaAlignment=256;

type TPasLLMGPUPreparationThread=class(TThread)
      private
       fContext:TPasLLMGPUContext;
      protected
       procedure Execute; override;
      public
       constructor Create(const aContext:TPasLLMGPUContext); reintroduce;
     end;

constructor TPasLLMGPUPreparationThread.Create(const aContext:TPasLLMGPUContext);
begin
 inherited Create(true);
 fContext:=aContext;
end;

procedure TPasLLMGPUPreparationThread.Execute;
begin
 fContext.RunShortRequests;
end;


// Groups of aSize needed for aCount items, at least one and at most what a dispatch allows
function GroupsFor(const aCount,aSize:TPasLLMSizeInt):TPasLLMUInt32;
begin
 result:=TPasLLMUInt32(Min(Max((aCount+(aSize-1)) div aSize,1),MaximumGroups));
end;

{ TPasLLMGPUBuffer }

constructor TPasLLMGPUBuffer.Create(const aResource:TObject;const aSize:TPasLLMSizeUInt);
begin
 inherited Create;
 fResource:=aResource;
 fSize:=aSize;
end;

destructor TPasLLMGPUBuffer.Destroy;
begin
 FreeAndNil(fResource);
 inherited Destroy;
end;

{ TPasLLMGPUKernel }

constructor TPasLLMGPUKernel.Create(const aName:TPasLLMUTF8String);
begin
 inherited Create;
 fName:=aName;
end;

destructor TPasLLMGPUKernel.Destroy;
begin
 fPushConstantNames:=nil;
 fPushConstantOffsets:=nil;
 inherited Destroy;
end;

// Record how the kernel arguments map onto its device resources.
procedure TPasLLMGPUKernel.SetLayout(const aReflection:TGUSLReflection);
var Index:TPasLLMInt32;
begin

 fCountBindings:=length(aReflection.Bindings);
 fPushConstantSize:=aReflection.PushConstantSize;

 if fPushConstantSize>(PasLLMGPUMaximumPushConstantWords*SizeOf(TPasLLMUInt32)) then begin
  raise EPasLLMBackendGPU.Create(('Kernel "'+fName)+'" has too many push constants');
 end;

 fPushConstantNames:=nil;
 fPushConstantOffsets:=nil;
 SetLength(fPushConstantNames,length(aReflection.PushConstants));
 SetLength(fPushConstantOffsets,length(aReflection.PushConstants));

 for Index:=0 to length(aReflection.PushConstants)-1 do begin
  fPushConstantNames[Index]:=aReflection.PushConstants[Index].Name;
  fPushConstantOffsets[Index]:=aReflection.PushConstants[Index].Offset;
 end;

 // Copy the three reflected workgroup dimensions.
 for Index:=0 to 2 do begin
  fWorkgroupSize[Index]:=aReflection.WorkgroupSize[Index].Value;
 end;

end;

// Look up the byte offset of a named push constant.
function TPasLLMGPUKernel.PushConstantOffset(const aName:TPasLLMUTF8String):TPasLLMInt32;
var Index:TPasLLMInt32;
begin
 for Index:=0 to length(fPushConstantNames)-1 do begin
  if fPushConstantNames[Index]=aName then begin
   result:=fPushConstantOffsets[Index];
   exit;
  end;
 end;
 raise EPasLLMBackendGPU.Create(((('Kernel "'+fName)+'" has no push constant "')+aName)+'"');
end;

procedure TPasLLMGPUKernel.SetUInt32(var aData:TPasLLMGPUPushConstantData;const aName:TPasLLMUTF8String;const aValue:TPasLLMUInt32);
begin
 aData[PushConstantOffset(aName) shr 2]:=aValue;
end;

procedure TPasLLMGPUKernel.SetFloat(var aData:TPasLLMGPUPushConstantData;const aName:TPasLLMUTF8String;const aValue:TPasLLMFloat);
var Value:TPasLLMFloat;
begin
 Value:=aValue;
 aData[PushConstantOffset(aName) shr 2]:=PPasLLMUInt32(Pointer(@Value))^;
end;

{ TPasLLMGPUContext }

constructor TPasLLMGPUContext.Create;
begin
 inherited Create;
 fKernels:=TPasLLMGPUContextKernels.Create(nil);
 fShortKernels:=TPasLLMGPUContextKernels.Create(nil);
 fPromptKernels:=TPasLLMGPUContextKernels.Create(nil);
 fShortLock:=TPasMPCriticalSection.Create;
 fPromptLock:=TPasMPCriticalSection.Create;
 fQueueLock:=TPasMPCriticalSection.Create;
 fProjectionCompilerLock:=TPasMPCriticalSection.Create;
 fWorkAvailable:=TEvent.Create(nil,false,false,'');
 fWorkComplete:=TEvent.Create(nil,true,true,'');
 fWeights:=nil;
 fCountWeights:=0;
 fWeightIndices:=TPasLLMGPUContextWeightIndices.Create(-1);
 fExpertIndices:=TPasLLMGPUContextWeightIndices.Create(-1);
 fTables:=nil;
 fLock:=TPasMPCriticalSection.Create;
 fCompiler:=TGUSLCompiler.Create;
 fCompiler.Version:=TGUSLSPIRVVersion.SPIRV13;
 fCompiler.ModuleSource:=ResolveModule;
 fCompiler.DebugNames:=false;
 fPromptMatrixPositions:=8;
 fPromptMatrixBF16Positions:=8;
end;

destructor TPasLLMGPUContext.Destroy;
begin
 ClearResources;
 FreeAndNil(fWorkComplete);
 FreeAndNil(fWorkAvailable);
 FreeAndNil(fQueueLock);
 FreeAndNil(fShortLock);
 FreeAndNil(fPromptLock);
 FreeAndNil(fProjectionCompilerLock);
 FreeAndNil(fVectorCompiler);
 FreeAndNil(fMatrixCompiler);
 FreeAndNil(fCompiler);
 FreeAndNil(fLock);
 inherited Destroy;
end;

// Release cached kernels, weight buffers and lookup tables.
procedure TPasLLMGPUContext.ClearResources;
var Item:TPasLLMGPUKernel;
    Index:TPasLLMInt32;
begin

 // The concrete backend calls this before releasing its device. Unused requests may be discarded.
 if assigned(fWorker) then begin
  fWorker.Terminate;
  fWorkAvailable.SetEvent;
  fWorker.WaitFor;
  FreeAndNil(fWorker);
 end;

 if assigned(fShortKernels) then begin
  for Item in fShortKernels.Values do begin
   Item.Free;
  end;
  FreeAndNil(fShortKernels);
 end;
 if assigned(fPromptKernels) then begin
  for Item in fPromptKernels.Values do begin
   Item.Free;
  end;
  FreeAndNil(fPromptKernels);
 end;

 if assigned(fKernels) then begin
  for Item in fKernels.Values do begin
   Item.Free;
  end;

  FreeAndNil(fKernels);
 end;

 // Release the device copies of model weights.
 for Index:=0 to fCountWeights-1 do begin
  FreeAndNil(fWeights[Index].Buffer);
 end;

 fWeights:=nil;
 fCountWeights:=0;
 FreeAndNil(fWeightIndices);
 FreeAndNil(fExpertIndices);
 FreeAndNil(fTables);

end;

// Upload the scalar and packed codebooks used by quantized matrix multiplication.
procedure TPasLLMGPUContext.InitializeTables;
// Two scalar codebooks precede four tables indexed by a packed pair of nibbles.
const LevelCount=(2*16)+(4*256);
var Index,LowLevel,HighLevel:TPasLLMInt32;
    Levels:array[0..LevelCount-1] of TPasLLMInt32;
begin

 // The levels of the nonlinear four-bit types for the matrix multiplication
 for Index:=0 to 15 do begin
  Levels[Index]:=Q40NLLookUpTable[Index];
  Levels[Index+16]:=Q41NLLookUpTable[Index];
 end;

 // Each table entry expands two neighboring nibbles into two signed bytes for a packed dot product
 for Index:=0 to 255 do begin
  LowLevel:=(Index and 15)-8;
  HighLevel:=(Index shr 4)-8;
  Levels[32+Index]:=(LowLevel and $ff) or ((HighLevel and $ff) shl 8);
  Levels[288+Index]:=(Levels[Index and 15] and $ff) or ((Levels[Index shr 4] and $ff) shl 8);
  Levels[544+Index]:=(Levels[16+(Index and 15)] and $ff) or ((Levels[16+(Index shr 4)] and $ff) shl 8);
  Levels[800+Index]:=((LowLevel*abs(LowLevel)) and $ff) or (((HighLevel*abs(HighLevel)) and $ff) shl 8);
 end;

 fTables:=AllocateBuffer(SizeOf(Levels),TPasLLMGPUBufferUsage.DeviceLocal);
 WriteBuffer(fTables,0,@Levels[0],SizeOf(Levels));

end;

function TPasLLMGPUContext.ResolveModule(const aName:TPasLLMUTF8String;out aSource:TPasLLMUTF8String):boolean;
begin
 if (aName='lanes') and (TGUSLCapability.SubgroupArithmetic in fCapabilities) then begin
  result:=PasLLMKernelSource('lib/subgrouplanes',aSource);
 end else if (aName='packets') and (TGUSLCapability.SubgroupShuffle in fCapabilities) then begin
  result:=PasLLMKernelSource('lib/packetshuffle',aSource);
 end else begin
  result:=PasLLMKernelSource('lib/'+aName,aSource);
 end;
end;

function TPasLLMGPUContext.TryAllocateBuffer(const aSize:TPasLLMSizeInt;const aUsage:TPasLLMGPUBufferUsage):TPasLLMGPUBuffer;
begin
 try
  result:=AllocateBuffer(aSize,aUsage);
 except
  on E:EOutOfMemory do begin
   result:=nil;
  end;
 end;
end;

function TPasLLMGPUContext.TryAllocateDeviceBuffer(const aSize:TPasLLMSizeInt):TPasLLMGPUBuffer;
begin
 result:=TryAllocateBuffer(aSize,TPasLLMGPUBufferUsage.DeviceLocal);
end;

function TPasLLMGPUContext.CreateWeightBuffer(const aData:Pointer;const aSize:TPasLLMSizeInt):TPasLLMGPUBuffer;
begin
 result:=AllocateBuffer(aSize,TPasLLMGPUBufferUsage.DeviceLocal);
 try
  WriteBuffer(result,0,aData,aSize);
 except
  FreeAndNil(result);
  raise;
 end;
end;

// Find or compile the compute kernel with its specialization values.
function TPasLLMGPUContext.GetKernel(const aName:TPasLLMUTF8String;const aSpecNames:array of TPasLLMUTF8String;const aSpecValues:array of TPasLLMUInt32;
                                     const aCompile:boolean):TPasLLMGPUKernel;
var Key:TPasLLMUTF8String;
    Index:TPasLLMInt32;
begin

 if (aName='ggufvector') and (length(aSpecNames)=2) and (length(aSpecValues)=2) and
    (aSpecNames[0]='shortPositions') and (aSpecNames[1]='fixedBlockBytes') then begin
  result:=CachedProjection(aSpecValues[0],aSpecValues[1],false,aCompile);
  exit;
 end;
 if (aName='ggufmatrix') and (length(aSpecNames)=4) and (length(aSpecValues)=4) and
    (aSpecNames[0]='blockBytes') and (aSpecNames[1]='tileRows') and (aSpecNames[2]='groupSize') and
    (aSpecNames[3]='weightVectors') and (aSpecValues[2]=(aSpecValues[1]*16)) and (aSpecValues[3]=(aSpecValues[1]*33)) then begin
  result:=CachedProjection(aSpecValues[1],aSpecValues[0],true,aCompile);
  exit;
 end;

 Key:=aName;

 for Index:=0 to Min(length(aSpecNames),length(aSpecValues))-1 do begin
  Key:=(((Key+'|')+aSpecNames[Index])+'=')+TPasLLMUTF8String(IntToStr(aSpecValues[Index]));
 end;

 // Look up or compile the kernel for this specialization.
 if not fKernels.TryGet(Key,result) then begin
  if not aCompile then begin
   result:=nil;
   exit;
  end;
  result:=CreateKernel(aName,aSpecNames,aSpecValues);
  fKernels.Add(Key,result);
 end;

end;

function TPasLLMGPUContext.CompileKernel(const aName,aSource:TPasLLMUTF8String;const aTarget:TGUSLTarget):boolean;
begin
 fCompiler.Capabilities:=fCapabilities;
 result:=fCompiler.Compile(aSource,aTarget);
end;

// The packed projections vary their driver specialization without changing the shader code or reflection.
function TPasLLMGPUContext.KernelCompiler(const aName,aSource:TPasLLMUTF8String;const aTarget:TGUSLTarget;const aError:ExceptClass):TGUSLCompiler;
var Cached:^TGUSLCompiler;
begin

 if aName='ggufvector' then begin
  Cached:=@fVectorCompiler;
 end else if aName='ggufmatrix' then begin
  Cached:=@fMatrixCompiler;
 end else begin
  Cached:=nil;
 end;

 if assigned(Cached) then begin
  fProjectionCompilerLock.Acquire;
  try
   if assigned(Cached^) then begin
    result:=Cached^;
    exit;
   end;

   result:=TGUSLCompiler.Create;
   try
    result.Version:=fCompiler.Version;
    result.ModuleSource:=ResolveModule;
    result.DebugNames:=false;
    result.Capabilities:=fCapabilities;
    if not result.Compile(aSource,aTarget) then begin
     raise aError.CreateFmt('%s %s:%d:%d: %s',[aName,result.ErrorModule,result.ErrorLine,result.ErrorColumn,result.ErrorMessage]);
    end;
    Cached^:=result;
   except
    result.Free;
    raise;
   end;
  finally
   fProjectionCompilerLock.Release;
  end;
 end else begin
  result:=fCompiler;
  if not CompileKernel(aName,aSource,aTarget) then begin
   raise aError.CreateFmt('%s %s:%d:%d: %s',[aName,result.ErrorModule,result.ErrorLine,result.ErrorColumn,result.ErrorMessage]);
  end;
 end;

end;

function TPasLLMGPUContext.CachedProjection(const aRows,aBlockBytes:TPasLLMUInt32;const aPrompt,aCompile:boolean):TPasLLMGPUKernel;
var Key:TPasLLMUTF8String;
    Cache:TPasLLMGPUContextKernels;
    Guard:TPasMPCriticalSection;
begin

 if aPrompt then begin
  Cache:=fPromptKernels;
  Guard:=fPromptLock;
 end else begin
  Cache:=fShortKernels;
  Guard:=fShortLock;
 end;
 Key:=TPasLLMUTF8String(IntToStr(aRows)+'/'+IntToStr(aBlockBytes));
 Guard.Acquire;
 try
  if not Cache.TryGet(Key,result) then begin
   if not aCompile then begin
    result:=nil;
    exit;
   end;
   if aPrompt then begin
    result:=CreateKernel('ggufmatrix',['blockBytes','tileRows','groupSize','weightVectors'],[aBlockBytes,aRows,aRows*16,aRows*33]);
   end else begin
    result:=CreateKernel('ggufvector',['shortPositions','fixedBlockBytes'],[aRows,aBlockBytes]);
   end;
   try
    Cache.Add(Key,result);
   except
    result.Free;
    raise;
   end;
  end;
 finally
  Guard.Release;
 end;

end;

function TPasLLMGPUContext.ShortKernel(const aPositions,aBlockBytes:TPasLLMInt32):TPasLLMGPUKernel;
begin
 result:=CachedProjection(aPositions,aBlockBytes,false,true);
end;

procedure TPasLLMGPUContext.PrepareShortKernels(const aMaximumRows:TPasLLMInt32;const aBlockBytes:array of TPasLLMInt32;const aPromptTiles:boolean);
var Index,Rows,Count,Tile:TPasLLMSizeInt;
begin

 if (aMaximumRows<2) or (length(aBlockBytes)=0) then begin
  exit;
 end;

 fQueueLock.Acquire;
 try
  if not assigned(fWorker) then begin
   fWorker:=TPasLLMGPUPreparationThread.Create(self);
   fWorker.Start;
  end;

  Count:=length(fRequests);
  SetLength(fRequests,Count+(min(16,aMaximumRows)-1+(ord(aPromptTiles)*2))*length(aBlockBytes));

  if aPromptTiles then begin
   // The MTP cache can use packed prompt tiles of an encoding that the trunk only uses for single rows.
   for Tile:=1 to 2 do begin
    for Index:=0 to high(aBlockBytes) do begin
     fRequests[Count].Rows:=Tile*8;
     fRequests[Count].BlockBytes:=aBlockBytes[Index];
     fRequests[Count].Prompt:=true;
     inc(Count);
    end;
   end;
  end;

  for Rows:=2 to min(16,aMaximumRows) do begin
   for Index:=0 to high(aBlockBytes) do begin
    fRequests[Count].Rows:=Rows;
    fRequests[Count].BlockBytes:=aBlockBytes[Index];
    fRequests[Count].Prompt:=false;
    inc(Count);
   end;
  end;

  fWorkComplete.ResetEvent;
  fWorkAvailable.SetEvent;
 finally
  fQueueLock.Release;
 end;

end;

procedure TPasLLMGPUContext.RunShortRequests;
var Request:TPasLLMGPUShortRequest;
    HaveWork:boolean;
{$if defined(darwin) or defined(macos)}
    Pool:Pointer;
{$ifend}
begin

 repeat
  fQueueLock.Acquire;
  try
   if TPasLLMGPUPreparationThread(fWorker).Terminated then begin
    exit;
   end;
   HaveWork:=fNextRequest<length(fRequests);
   if HaveWork then begin
    Request:=fRequests[fNextRequest];
    inc(fNextRequest);
   end else begin
    fRequests:=nil;
    fNextRequest:=0;
    fWorkComplete.SetEvent;
   end;
  finally
   fQueueLock.Release;
  end;

  if HaveWork then begin
{$if defined(darwin) or defined(macos)}
   Pool:=PasLLMMetalNewPool;
   try
{$ifend}
    try
     CachedProjection(Request.Rows,Request.BlockBytes,Request.Prompt,true);
    except
     // Optional preparation can fail. The first dispatch retries and reports the driver error to its caller.
     on Exception do begin
     end;
    end;
{$if defined(darwin) or defined(macos)}
   finally
    PasLLMMetalRelease(Pool);
   end;
{$ifend}
  end else begin
   fWorkAvailable.WaitFor(high(Cardinal));
  end;
 until false;

end;

procedure TPasLLMGPUContext.WaitForShortKernels;
begin
 fWorkComplete.WaitFor(high(Cardinal));
end;

// Backends with a driver budget can report how much of the heap is currently available.
function TPasLLMGPUContext.AvailableDeviceMemoryBytes:TPasLLMUInt64;
begin
 result:=fDeviceMemoryBytes;
end;

// Leave room for transient activations when weights and history share a device.
function TPasLLMGPUContext.CanCacheDeviceBuffer(const aBytes,aReserveLimit:TPasLLMUInt64):boolean;
var Available,Reserve:TPasLLMUInt64;
begin
 Available:=AvailableDeviceMemoryBytes;
 Reserve:=min(fDeviceMemoryBytes div 4,aReserveLimit);
 result:=(Available>=Reserve) and (aBytes<=(Available-Reserve));
end;

// Find or create the device copy of a tensor's weights.
function TPasLLMGPUContext.GetWeight(const aData:Pointer;const aSize:TPasLLMSizeInt;const aOwner:TObject;
                                     const aCacheLimit:TPasLLMUInt64):TPasLLMGPUBuffer;
var Index:TPasLLMInt32;
    Bytes:TPasLLMUInt64;
begin

 if fWeightIndices.TryGet(aData,Index) and (fWeights[Index].Size>=aSize) then begin
  result:=fWeights[Index].Buffer;
  exit;
 end;

 // Include weights belonging to other layers that share this device context.
 if aCacheLimit>0 then begin
  Bytes:=TPasLLMUInt64(aSize);
  for Index:=0 to fCountWeights-1 do begin
   inc(Bytes,TPasLLMUInt64(fWeights[Index].Size));
  end;

  // Keep working space available when other applications share the device.
  if (Bytes>aCacheLimit) or (not CanCacheDeviceBuffer(aSize)) then begin
   result:=nil;
   exit;
  end;
 end;

 // Upload the uncached weight into device storage.
 result:=CreateWeightBuffer(aData,aSize);

 if fCountWeights>=length(fWeights) then begin
  SetLength(fWeights,(fCountWeights*2)+16);
 end;

 Index:=fCountWeights;
 inc(fCountWeights);
 fWeights[Index].Data:=aData;
 fWeights[Index].Size:=aSize;
 fWeights[Index].Buffer:=result;
 fWeights[Index].Owner:=aOwner;
 fWeights[Index].Experts:=nil;
 fWeightIndices.Add(aData,Index);

end;

// Prepare device buffers for the expert matrices.
function TPasLLMGPUContext.GetExperts(const aExperts:TPasLLMTensors;const aExpertSize:TPasLLMSizeInt;const aOwner:TObject):TPasLLMGPUBuffer;
var Index,ExpertIndex:TPasLLMInt32;
    Size:TPasLLMSizeInt;
    Same:Boolean;
begin

 // The memory of the experts is the key, not the list: inference instances build their lists themselves, and a list of
 // a gone instance may leave its address to a list of another layer
 Size:=aExpertSize*length(aExperts);

 if (fExpertIndices.TryGet(aExperts[0].Values,Index) and (fWeights[Index].Size>=Size)) and
    (length(fWeights[Index].Experts)=length(aExperts)) then begin
  Same:=true;

  for ExpertIndex:=0 to length(aExperts)-1 do begin
   if fWeights[Index].Experts[ExpertIndex]<>aExperts[ExpertIndex].Values then begin
    Same:=false;
    break;
   end;
  end;

  if Same then begin
   result:=fWeights[Index].Buffer;
   exit;
  end;
 end;

 // Allocate a contiguous buffer for the expert weight rows.
 result:=AllocateBuffer(Size,TPasLLMGPUBufferUsage.DeviceLocal);

 for ExpertIndex:=0 to length(aExperts)-1 do begin
  WriteBuffer(result,ExpertIndex*aExpertSize,aExperts[ExpertIndex].Values,aExpertSize);
 end;

 if fCountWeights>=length(fWeights) then begin
  SetLength(fWeights,(fCountWeights*2)+16);
 end;

 Index:=fCountWeights;
 inc(fCountWeights);
 fWeights[Index].Data:=aExperts[0].Values;
 fWeights[Index].Size:=Size;
 fWeights[Index].Buffer:=result;
 fWeights[Index].Owner:=aOwner;
 fWeights[Index].Experts:=nil;
 SetLength(fWeights[Index].Experts,length(aExperts));

 for ExpertIndex:=0 to length(aExperts)-1 do begin
  fWeights[Index].Experts[ExpertIndex]:=aExperts[ExpertIndex].Values;
 end;

 fExpertIndices.Add(aExperts[0].Values,Index);

end;

// Remove the cached device buffers for the released weights.
procedure TPasLLMGPUContext.ReleaseWeights(const aOwner:TObject);
var Index,Count:TPasLLMInt32;
begin

 fLock.Acquire;

 try

  WaitIdle;
  Count:=0;

  for Index:=0 to fCountWeights-1 do begin
   if fWeights[Index].Owner=aOwner then begin
    FreeAndNil(fWeights[Index].Buffer);
    fWeights[Index].Experts:=nil;
   end else begin
    fWeights[Count]:=fWeights[Index];
    inc(Count);
   end;
  end;

  fCountWeights:=Count;
  fWeightIndices.Clear;
  fExpertIndices.Clear;

  for Index:=0 to fCountWeights-1 do begin
   if length(fWeights[Index].Experts)>0 then begin
    fExpertIndices.Add(fWeights[Index].Data,Index);
   end else begin
    fWeightIndices.Add(fWeights[Index].Data,Index);
   end;
  end;

 finally
  fLock.Release;
 end;

end;

{ TPasLLMBackendGPU }

constructor TPasLLMBackendGPU.Create(const aContext:TPasLLMGPUContext;const aOwner:TObject);
begin
 inherited Create;
 fContext:=aContext;
 fOwner:=aOwner;
 fIntermediate:=nil;
 fIntermediateSize:=0;
 fArena:=nil;
 fArenaSize:=0;
 fArenaData:=nil;
 fArenaUsed:=0;
 fArenaOffsets:=nil;
 fTableOffsets:=TPasLLMGPUArenaOffsets.Create(-1);
 fMirrors:=nil;
 fCountMirrors:=0;
 fMirrorIndices:=TPasLLMGPUMirrorIndices.Create(-1);
 fLocked:=false;
end;

// Release tensor mirrors, the device arena and its lookup tables.
destructor TPasLLMBackendGPU.Destroy;
var Index:TPasLLMInt32;
begin

 for Index:=0 to fCountMirrors-1 do begin
  FreeAndNil(fMirrors[Index].Buffer);
 end;

 fMirrors:=nil;
 FreeAndNil(fMirrorIndices);
 FreeAndNil(fTableOffsets);
 FreeAndNil(fArena);
 FreeAndNil(fIntermediate);
 FreeAndNil(fAttentionTiles);
 fArenaData:=nil;
 fArenaOffsets:=nil;
 inherited Destroy;

end;

// The device copy of memory of the caller; aUpload copies the host data into a new one
function TPasLLMBackendGPU.MirrorBuffer(const aData:Pointer;const aSize:TPasLLMSizeInt;const aUpload:Boolean):TPasLLMGPUBuffer;
var Index:TPasLLMInt32;
    Found:boolean;
    Mirror:PPasLLMGPUMirror;
begin

 Found:=fMirrorIndices.TryGet(aData,Index);
 if Found then begin
  Mirror:=@fMirrors[Index];
  if Mirror^.Size>=aSize then begin
   result:=Mirror^.Buffer;
   exit;
  end;
 end;

 // Publish the mirror only after its allocation and initial upload succeed.
 result:=fContext.AllocateBuffer(aSize,TPasLLMGPUBufferUsage.DeviceLocal);
 try
  if aUpload then begin
   fContext.WriteBuffer(result,0,aData,aSize);
  end;

  if Found then begin
   FreeAndNil(Mirror^.Buffer);
  end else begin
   if fCountMirrors>=length(fMirrors) then begin
    SetLength(fMirrors,(fCountMirrors*2)+16);
   end;

   Index:=fCountMirrors;
   fMirrorIndices.Add(aData,Index);
   inc(fCountMirrors);
  end;

 except
  FreeAndNil(result);
  raise;
 end;

 Mirror:=@fMirrors[Index];
 Mirror^.Data:=aData;
 Mirror^.Size:=aSize;
 Mirror^.Buffer:=result;

end;

// Locate the requested tensor storage in the GPU buffer plan.
function TPasLLMBackendGPU.Locate(const aTensor:TPasLLMGraphTensor):TPasLLMGPULocation;
begin

 case aTensor.Operation of
  TPasLLMGraphOperation.View:begin
   result:=Locate(aTensor.Sources[0]);
   inc(result.Offset,aTensor.ViewOffset);
  end;
  TPasLLMGraphOperation.Copy:begin
   result:=Locate(aTensor.Sources[1]);
  end;
  TPasLLMGraphOperation.RotateSinks:begin
   result:=Locate(aTensor.Sources[0]);
  end;
  TPasLLMGraphOperation.None:begin
   result.Offset:=0;

   case aTensor.Role of
    TPasLLMGraphTensorRole.Weight:begin
     if assigned(aTensor.Weight) or (length(aTensor.Experts)=0) then begin
      result.Buffer:=fContext.GetWeight(aTensor.Data,aTensor.DataSize,fOwner);
     end else begin
      result.Buffer:=fContext.GetExperts(aTensor.Experts,TPasLLMGraph.RowBytes(aTensor.DataType,aTensor.Counts[0])*aTensor.Counts[1],fOwner);
     end;
    end;
    TPasLLMGraphTensorRole.Input:begin
     result.Buffer:=fArena;
     result.Offset:=fArenaOffsets[aTensor.Index];
    end;
    else begin
     result.Buffer:=MirrorBuffer(aTensor.Data,aTensor.DataSize,true);
    end;
   end;
  end;
  else begin
   if aTensor.Role=TPasLLMGraphTensorRole.External then begin

    // A result bound to memory of the caller, read back after the execution
    result.Buffer:=MirrorBuffer(aTensor.Data,aTensor.DataSize,false);
    result.Offset:=0;
   end else begin
    result.Buffer:=fIntermediate;
    result.Offset:=aTensor.BufferOffset;
   end;
  end;
 end;

end;

// Reserve space in the device arena with the requested alignment.
function TPasLLMBackendGPU.ArenaAppend(const aData:Pointer;const aSize:TPasLLMSizeInt):TPasLLMSizeInt;
begin
 result:=(fArenaUsed+(ArenaAlignment-1)) and (not TPasLLMSizeInt(ArenaAlignment-1));
 if length(fArenaData)<(result+aSize) then begin
  SetLength(fArenaData,((result+aSize)*2)+4096);
 end;
 if aSize>0 then begin
  Move(aData^,fArenaData[result],aSize);
 end;
 fArenaUsed:=result+aSize;
end;

// The sines and cosines of aColumns positions from aPosition on, computed like the CPU backend does, in the arena once
// per execution and parameters
function TPasLLMBackendGPU.TableOffset(const aHeadDim,aPosition,aColumns,aRotaryDim:TPasLLMInt32;const aTheta:TPasLLMFloat):TPasLLMSizeInt;
var Key:TPasLLMUTF8String;
    Theta:TPasLLMFloat;
    Values:TPasLLMFloatDynamicArray;
    Column:TPasLLMInt32;
begin

 Theta:=aTheta;
 Key:=TPasLLMUTF8String((((((((IntToStr(aHeadDim)+'|')+IntToStr(aPosition))+'|')+IntToStr(aColumns))+'|')+IntToStr(aRotaryDim))+'|')+IntToStr(PPasLLMUInt32(Pointer(@Theta))^));

 if not fTableOffsets.TryGet(Key,result) then begin

  Values:=nil;
  SetLength(Values,aHeadDim*aColumns);

  for Column:=0 to aColumns-1 do begin
   CachedRoPEPrepare(@Values[Column*aHeadDim],aHeadDim,aPosition+Column,aTheta,aRotaryDim);
  end;

  result:=ArenaAppend(@Values[0],length(Values)*SizeOf(TPasLLMFloat));
  fTableOffsets.Add(Key,result);

 end;

end;

// Puts the host data a node needs into the arena: token ids, the gathered embedding rows, sines and cosines
procedure TPasLLMBackendGPU.PrepareNode(const aTensor:TPasLLMGraphTensor);
var Column,Token,RowSize:TPasLLMSizeInt;
    Table,Tokens:TPasLLMGraphTensor;
    Rows:TPasLLMUInt8DynamicArray;
begin

 case aTensor.Operation of
  TPasLLMGraphOperation.None:begin
   if aTensor.Role=TPasLLMGraphTensorRole.Input then begin
    fArenaOffsets[aTensor.Index]:=ArenaAppend(aTensor.Data,aTensor.DataSize);
   end;
  end;
  TPasLLMGraphOperation.GetRows:begin
   Table:=aTensor.Sources[0];
   Tokens:=aTensor.Sources[1];

   // Gather only the selected embedding rows into the upload arena.
   RowSize:=aTensor.RowSize;
   Rows:=nil;
   SetLength(Rows,RowSize*aTensor.Counts[1]);

   for Column:=0 to aTensor.Counts[1]-1 do begin
    Token:=PPasLLMInt32Array(Tokens.Data)^[Column];
    Move(PPasLLMUInt8Array(Table.Data)^[Token*Table.Strides[1]],Rows[Column*RowSize],RowSize);
   end;

   fArenaOffsets[aTensor.Index]:=ArenaAppend(@Rows[0],length(Rows));
  end;
  TPasLLMGraphOperation.RoPE:begin
   fArenaOffsets[aTensor.Index]:=TableOffset(aTensor.Counts[0],
                                             aTensor.IntegerParameters[PasLLMGraphRoPEPosition],
                                             aTensor.Counts[2],
                                             aTensor.IntegerParameters[PasLLMGraphRoPERotaryDim],
                                             aTensor.FloatParameters[0]);
  end;
  TPasLLMGraphOperation.RotateSinks:begin
   fArenaOffsets[aTensor.Index]:=TableOffset(aTensor.IntegerParameters[PasLLMGraphRotateSinksHeadDim],
                                             1,
                                             1,
                                             aTensor.IntegerParameters[PasLLMGraphRotateSinksRotaryDim],
                                             aTensor.FloatParameters[0]);
  end;
  else begin
  end;
 end;

end;

// The offset, the counts of the row dimensions and the strides of a tensor in elements of aElementSize bytes, as the
// push constants <prefix>Offset, <prefix>Count1, <prefix>Count2, <prefix>Stride1 to <prefix>Stride3
procedure TPasLLMBackendGPU.SetRows(const aKernel:TPasLLMGPUKernel;var aData:TPasLLMGPUPushConstantData;const aPrefix:TPasLLMUTF8String;const aTensor:TPasLLMGraphTensor;const aLocation:TPasLLMGPULocation;const aElementSize:TPasLLMSizeInt);
begin
 aKernel.SetUInt32(aData,aPrefix+'Offset',TPasLLMUInt32(aLocation.Offset div aElementSize));
 aKernel.SetUInt32(aData,aPrefix+'Count1',TPasLLMUInt32(Max(aTensor.Counts[1],1)));
 aKernel.SetUInt32(aData,aPrefix+'Count2',TPasLLMUInt32(Max(aTensor.Counts[2],1)));
 aKernel.SetUInt32(aData,aPrefix+'Stride1',TPasLLMUInt32(aTensor.Strides[1] div aElementSize));
 aKernel.SetUInt32(aData,aPrefix+'Stride2',TPasLLMUInt32(aTensor.Strides[2] div aElementSize));
 aKernel.SetUInt32(aData,aPrefix+'Stride3',TPasLLMUInt32(aTensor.Strides[3] div aElementSize));
end;

// Every write of the commands before is visible to every read and write of the commands after
function TPasLLMBackendGPU.Supports(const aTensor:TPasLLMGraphTensor):Boolean;
var WeightTensor:TPasLLMGraphTensor;
begin
 case aTensor.Operation of
  TPasLLMGraphOperation.None,
  TPasLLMGraphOperation.View:begin
   result:=true;
  end;
  TPasLLMGraphOperation.Fill,
  TPasLLMGraphOperation.Scale,
  TPasLLMGraphOperation.Clip,
  TPasLLMGraphOperation.Softcap,
  TPasLLMGraphOperation.RMSNorm,
  TPasLLMGraphOperation.Copy,
  TPasLLMGraphOperation.RotateSinks,
  TPasLLMGraphOperation.GatedActivation:begin
   result:=aTensor.DataType=TPasLLMTensorDataType.F32;
  end;
  TPasLLMGraphOperation.Add:begin
   result:=(aTensor.DataType=TPasLLMTensorDataType.F32) and ((aTensor.IntegerParameters[0]=0) or (aTensor.IntegerParameters[0]=1));
  end;
  TPasLLMGraphOperation.AddExpertScaled:begin
   result:=(aTensor.DataType=TPasLLMTensorDataType.F32) and (aTensor.Sources[2].DataType=TPasLLMTensorDataType.F32);
  end;
  TPasLLMGraphOperation.ExpertGate:begin
   result:=(aTensor.DataType=TPasLLMTensorDataType.F32) and (aTensor.Sources[0].Counts[0]<=256);
  end;
  TPasLLMGraphOperation.RoPE:begin
   result:=(aTensor.DataType=TPasLLMTensorDataType.F32) and ((aTensor.Counts[0] and 1)=0);
  end;
  TPasLLMGraphOperation.GetRows:begin
   result:=((aTensor.Sources[0].Operation=TPasLLMGraphOperation.None) and
           (aTensor.Sources[1].Role=TPasLLMGraphTensorRole.Input)) and
           (aTensor.Sources[1].DataType=TPasLLMTensorDataType.I32);
  end;
  TPasLLMGraphOperation.Quantize:begin
   result:=((aTensor.DataType in [TPasLLMTensorDataType.Q80,TPasLLMTensorDataType.F8_E5M2]) and
           (aTensor.Sources[0].DataType=TPasLLMTensorDataType.F32)) and
           ((aTensor.Counts[0] mod 32)=0);
  end;
  TPasLLMGraphOperation.MatMul,
  TPasLLMGraphOperation.MatMulExpert:begin
   WeightTensor:=aTensor.Sources[0];
   result:=((WeightTensor.Operation=TPasLLMGraphOperation.None) and
           (WeightTensor.Role=TPasLLMGraphTensorRole.Weight)) and
           ((WeightTensor.Counts[0] mod 32)=0);
   if result then begin
    if aTensor.Operation=TPasLLMGraphOperation.MatMulExpert then begin
     result:=(length(WeightTensor.Experts)>0) and (aTensor.Sources[2].DataType=TPasLLMTensorDataType.F32);
    end else begin
     result:=assigned(WeightTensor.Weight);
    end;
   end;
   if result then begin
    case aTensor.Sources[1].DataType of
     TPasLLMTensorDataType.Q80:begin
      result:=WeightTensor.DataType in [TPasLLMTensorDataType.Q80,
                                        TPasLLMTensorDataType.Q40,
                                        TPasLLMTensorDataType.Q40NL,
                                        TPasLLMTensorDataType.Q41NL,
                                        TPasLLMTensorDataType.Q42NL,
                                        TPasLLMTensorDataType.Q43NL,
                                        TPasLLMTensorDataType.BF16,
                                        TPasLLMTensorDataType.F16,
                                        TPasLLMTensorDataType.F32,
                                        TPasLLMTensorDataType.Q3F8,
                                        TPasLLMTensorDataType.Q6F16,
                                        TPasLLMTensorDataType.Q7F8,
                                        TPasLLMTensorDataType.F8_E5M2];
     end;
     TPasLLMTensorDataType.F8_E5M2:begin
      result:=WeightTensor.DataType in [TPasLLMTensorDataType.Q3F8,TPasLLMTensorDataType.F8_E5M2];
     end;
     else begin
      result:=false;
     end;
    end;
   end;
  end;
  TPasLLMGraphOperation.Attention:begin
   result:=(((aTensor.DataType=TPasLLMTensorDataType.F32) and
           (aTensor.IntegerParameters[PasLLMGraphAttentionHeadDim]<=256)) and
           (aTensor.IntegerParameters[PasLLMGraphAttentionCountKeyValueHeads]>0)) and
           ((aTensor.IntegerParameters[PasLLMGraphAttentionCountQueryHeads] mod aTensor.IntegerParameters[PasLLMGraphAttentionCountKeyValueHeads])=0);
  end;
  else begin
   result:=false;
  end;
 end;
end;

// The weight type code of the matrix multiplication kernel
function MatMulWeightType(const aDataType:TPasLLMTensorDataType):TPasLLMUInt32;
begin
 case aDataType of
  TPasLLMTensorDataType.Q80:begin
   result:=0;
  end;
  TPasLLMTensorDataType.Q40:begin
   result:=1;
  end;
  TPasLLMTensorDataType.Q40NL:begin
   result:=2;
  end;
  TPasLLMTensorDataType.Q41NL:begin
   result:=3;
  end;
  TPasLLMTensorDataType.Q42NL:begin
   result:=4;
  end;
  TPasLLMTensorDataType.Q43NL:begin
   result:=5;
  end;
  TPasLLMTensorDataType.BF16:begin
   result:=6;
  end;
  TPasLLMTensorDataType.F16:begin
   result:=7;
  end;
  TPasLLMTensorDataType.Q3F8:begin
   result:=9;
  end;
  TPasLLMTensorDataType.Q6F16:begin
   result:=10;
  end;
  TPasLLMTensorDataType.Q7F8:begin
   result:=11;
  end;
  TPasLLMTensorDataType.F8_E5M2:begin
   result:=12;
  end;
  else begin
   result:=8;
  end;
 end;
end;

// Limit scratch space per dispatch; eligibility is independent of the number of prompt columns
function TPasLLMBackendGPU.AttentionTileCount(const aTensor:TPasLLMGraphTensor;out aColumns:TPasLLMSizeInt):TPasLLMSizeInt;
// Byte budget for a batch of weight transfers.
const Budget=32*1024*1024;
var Positions,MaximumPositions,BytesPerTile:TPasLLMSizeInt;
begin

 result:=0;
 aColumns:=0;

 if ((not (TGUSLCapability.SubgroupShuffle in fContext.fCapabilities)) or
    (aTensor.IntegerParameters[PasLLMGraphAttentionCountQueryHeads]<1)) or
    (aTensor.IntegerParameters[PasLLMGraphAttentionCountQueryHeads]>MaximumGroups) then begin
  exit;
 end;

 // Determine how many key positions contribute to this attention call.
 MaximumPositions:=aTensor.IntegerParameters[PasLLMGraphAttentionMaximumSequenceLength];

 if aTensor.IntegerParameters[PasLLMGraphAttentionType]=ord(TPasLLMAttentionType.SlidingWindow) then begin
  case TPasLLMSWAType(aTensor.IntegerParameters[PasLLMGraphAttentionSWAType]) of
   TPasLLMSWAType.Standard:begin
    MaximumPositions:=Min(MaximumPositions,Max(1,aTensor.IntegerParameters[PasLLMGraphAttentionSlidingWindow]));
   end;
   TPasLLMSWAType.Chunked:begin
    if aTensor.IntegerParameters[PasLLMGraphAttentionChunkSize]>0 then begin
     MaximumPositions:=Min(MaximumPositions,aTensor.IntegerParameters[PasLLMGraphAttentionChunkSize]);
    end;
   end;
   TPasLLMSWAType.Symmetric:begin
    MaximumPositions:=Min(MaximumPositions,(Max(1,aTensor.IntegerParameters[PasLLMGraphAttentionSlidingWindow]) or 1));
   end;
   else begin
   end;
  end;
 end;

 BytesPerTile:=(aTensor.IntegerParameters[PasLLMGraphAttentionHeadDim]+2)*
               (aTensor.IntegerParameters[PasLLMGraphAttentionCountQueryHeads]*SizeOf(TPasLLMFloat));

 if ((MaximumPositions+31) div 32)>Min(MaximumGroups,Budget div BytesPerTile) then begin
  exit;
 end;

 Positions:=Min(MaximumPositions,aTensor.IntegerParameters[PasLLMGraphAttentionPosition]+aTensor.Counts[1]);
 result:=Max(1,(Positions+31) div 32);
 aColumns:=Min(Min(aTensor.Counts[1],MaximumGroups),Budget div (result*BytesPerTile));

end;

// Records the commands of one node and a barrier after them
procedure TPasLLMBackendGPU.RecordNode(const aTensor:TPasLLMGraphTensor);
var Kernel:TPasLLMGPUKernel;
    Data,MergeData:TPasLLMGPUPushConstantData;
    Merge:TPasLLMGPUKernel;
    Output,A,B,W:TPasLLMGPULocation;
    Source,SourceB,WeightTensor:TPasLLMGraphTensor;
    Column,Count,HeadDim,Heads,SlidingWindow,ChunkSize:TPasLLMSizeInt;
    Tiles,ColumnsPerDispatch:TPasLLMSizeInt;
    Row,RowBytes,RowsPerGroup:TPasLLMSizeInt;
    WeightType,BlockColumns,CacheWords:TPasLLMUInt32;
    Cooperative:Boolean;
begin

 FillChar(Data,SizeOf(Data),#0);

 case aTensor.Operation of

  TPasLLMGraphOperation.Fill:begin
   Output:=Locate(aTensor);
   Kernel:=fContext.GetKernel('fill',[],[]);
   Kernel.SetUInt32(Data,'yOffset',TPasLLMUInt32(Output.Offset div SizeOf(TPasLLMFloat)));
   Kernel.SetUInt32(Data,'count',TPasLLMUInt32(aTensor.CountElements));
   Kernel.SetFloat(Data,'value',aTensor.FloatParameters[0]);
   RecordDispatch(Kernel,[Output.Buffer],Data,GroupsFor(aTensor.CountElements,256),1,1);
  end;

  TPasLLMGraphOperation.GetRows:begin
   Output:=Locate(aTensor);

   for Column:=0 to aTensor.Counts[1]-1 do begin
    CopyBuffer(fArena,Output.Buffer,fArenaOffsets[aTensor.Index]+(Column*aTensor.RowSize),Output.Offset+(Column*aTensor.Strides[1]),aTensor.RowSize);
   end;
  end;

  TPasLLMGraphOperation.Quantize:begin
   Source:=aTensor.Sources[0];
   Output:=Locate(aTensor);
   A:=Locate(Source);
   Kernel:=fContext.GetKernel('quantize',['format'],[TPasLLMUInt32(ord(aTensor.DataType=TPasLLMTensorDataType.F8_E5M2))]);
   Kernel.SetUInt32(Data,'count',TPasLLMUInt32(aTensor.Counts[0]));
   Kernel.SetUInt32(Data,'rows',TPasLLMUInt32(aTensor.CountRows));
   SetRows(Kernel,Data,'x',Source,A,SizeOf(TPasLLMFloat));
   SetRows(Kernel,Data,'q',aTensor,Output,1);
   RecordDispatch(Kernel,[A.Buffer,Output.Buffer],Data,GroupsFor(aTensor.Counts[0] div 32,64),GroupsFor(aTensor.CountRows,1),1);
  end;

  TPasLLMGraphOperation.MatMul,
  TPasLLMGraphOperation.MatMulExpert:begin
   WeightTensor:=aTensor.Sources[0];
   Source:=aTensor.Sources[1];
   Output:=Locate(aTensor);
   W:=Locate(WeightTensor);
   A:=Locate(Source);
   B:=Output;
   WeightType:=MatMulWeightType(WeightTensor.DataType);
   Cooperative:=((((((aTensor.Operation=TPasLLMGraphOperation.MatMul) and (Source.DataType=TPasLLMTensorDataType.Q80)) and
                (WeightType<=3)) and (aTensor.Counts[1]>16)) and (aTensor.Counts[1]<=(MaximumGroups*16))) and
                ((((W.Offset or A.Offset) or Source.Strides[1]) and 1)=0)) and
                (([TGUSLCapability.CooperativeMatrix,TGUSLCapability.SIMDGroupMatrixHalf]*fContext.fCapabilities)<>[]);

   BlockColumns:=1;
   CacheWords:=1;
   Kernel:=nil;

   // Routed experts take one workgroup per column and group of rows. The columns of a block rarely share an expert, and
   // a shared tile would run the experts of an output row one after another in a single workgroup.
   if (((aTensor.Operation=TPasLLMGraphOperation.MatMul) and (aTensor.Counts[1]>=2)) and (aTensor.Counts[1]<=16)) and
      (WeightTensor.Counts[0]>=32) then begin
    BlockColumns:=aTensor.Counts[1];
    if ((WeightType>3) or
        ((((W.Offset or A.Offset) or Source.Strides[1]) and 1)<>0)) or
       (not (TGUSLCapability.SubgroupShuffle in fContext.fCapabilities)) then begin
     // Thirty-two groups of 32 FP32 weights plus one boundary word fit in this circular tile.
     CacheWords:=2048;
    end;
   end;
   if not Cooperative then begin
    Kernel:=fContext.GetKernel('matmul',['weightType','activationType','experts','groupSize','blockColumns','cacheWords'],
                               [WeightType,TPasLLMUInt32(ord(Source.DataType=TPasLLMTensorDataType.F8_E5M2)),
                                TPasLLMUInt32(ord(aTensor.Operation=TPasLLMGraphOperation.MatMulExpert)),fContext.fMatMulGroupSize,
                                BlockColumns,CacheWords]);
   end;

   if aTensor.Operation=TPasLLMGraphOperation.MatMulExpert then begin
    SourceB:=aTensor.Sources[2];
    B:=Locate(SourceB);
    Kernel.SetUInt32(Data,'expertSlot',TPasLLMUInt32(aTensor.IntegerParameters[0]));
    Kernel.SetUInt32(Data,'selectionOffset',TPasLLMUInt32(B.Offset div SizeOf(TPasLLMFloat)));
    Kernel.SetUInt32(Data,'selectionStride1',TPasLLMUInt32(SourceB.Strides[1] div SizeOf(TPasLLMFloat)));
    Kernel.SetUInt32(Data,'selectionStride2',TPasLLMUInt32(SourceB.Strides[2] div SizeOf(TPasLLMFloat)));
    Kernel.SetUInt32(Data,'expertBytes',TPasLLMUInt32(TPasLLMGraph.RowBytes(WeightTensor.DataType,WeightTensor.Counts[0])*WeightTensor.Counts[1]));
   end else if Cooperative then begin
    if TGUSLCapability.SIMDGroupMatrixHalf in fContext.fCapabilities then begin
     Kernel:=fContext.GetKernel('matmulhalf',['weightType'],[WeightType]);
    end else begin
     Kernel:=fContext.GetKernel('matmulcoop',['weightType'],[WeightType]);
    end;
   end;

   Kernel.SetUInt32(Data,'countInputs',TPasLLMUInt32(WeightTensor.Counts[0]));
   RowBytes:=TPasLLMGraph.RowBytes(WeightTensor.DataType,WeightTensor.Counts[0]);
   Kernel.SetUInt32(Data,'rowBytes',TPasLLMUInt32(RowBytes));
   Kernel.SetUInt32(Data,'xOffset',TPasLLMUInt32(A.Offset));
   Kernel.SetUInt32(Data,'xStride',TPasLLMUInt32(Source.Strides[1]));
   Kernel.SetUInt32(Data,'yStride',TPasLLMUInt32(aTensor.Strides[1] div SizeOf(TPasLLMFloat)));
   Kernel.SetUInt32(Data,'columns',TPasLLMUInt32(aTensor.Counts[1]));

   if Cooperative then begin
    RowsPerGroup:=16;
   end else if CacheWords>1 then begin
    RowsPerGroup:=1;
   end else begin
    RowsPerGroup:=fContext.fMatMulRowsPerGroup;
   end;

   // A large vocabulary can span several dispatches. Each writes a disjoint interval of every column.
   Row:=0;

   while Row<aTensor.Counts[0] do begin

    Count:=Min(aTensor.Counts[0]-Row,MaximumGroups*RowsPerGroup);
    Kernel.SetUInt32(Data,'countOutputs',TPasLLMUInt32(Count));
    Kernel.SetUInt32(Data,'wOffset',TPasLLMUInt32(W.Offset+(Row*RowBytes)));
    Kernel.SetUInt32(Data,'yOffset',TPasLLMUInt32((Output.Offset div SizeOf(TPasLLMFloat))+Row));

    if Cooperative then begin
     RecordDispatch(Kernel,[W.Buffer,A.Buffer,Output.Buffer,fContext.LookupTables],Data,
                           GroupsFor(Count,RowsPerGroup),GroupsFor(aTensor.Counts[1],16),1);
    end else begin
     RecordDispatch(Kernel,[W.Buffer,W.Buffer,W.Buffer,W.Buffer,W.Buffer,A.Buffer,Output.Buffer,fContext.LookupTables,B.Buffer,A.Buffer],Data,
                           GroupsFor(Count,RowsPerGroup),GroupsFor(aTensor.Counts[1],BlockColumns),1);
    end;

    inc(Row,Count);

   end;
  end;

  TPasLLMGraphOperation.ExpertGate:begin
   Source:=aTensor.Sources[0];
   Output:=Locate(aTensor);
   A:=Locate(Source);
   Kernel:=fContext.GetKernel('expertgate',[],[]);
   Kernel.SetUInt32(Data,'countExperts',TPasLLMUInt32(Source.Counts[0]));
   Kernel.SetUInt32(Data,'countActive',TPasLLMUInt32(aTensor.IntegerParameters[0]));
   Kernel.SetUInt32(Data,'columns',TPasLLMUInt32(aTensor.Counts[2]));
   Kernel.SetUInt32(Data,'logitsOffset',TPasLLMUInt32(A.Offset div SizeOf(TPasLLMFloat)));
   Kernel.SetUInt32(Data,'logitsStride',TPasLLMUInt32(Source.Strides[1] div SizeOf(TPasLLMFloat)));
   Kernel.SetUInt32(Data,'selectedOffset',TPasLLMUInt32(Output.Offset div SizeOf(TPasLLMFloat)));
   Kernel.SetUInt32(Data,'selectedStride1',TPasLLMUInt32(aTensor.Strides[1] div SizeOf(TPasLLMFloat)));
   Kernel.SetUInt32(Data,'selectedStride2',TPasLLMUInt32(aTensor.Strides[2] div SizeOf(TPasLLMFloat)));
   RecordDispatch(Kernel,[A.Buffer,Output.Buffer],Data,GroupsFor(aTensor.Counts[2],1),1,1);
  end;

  TPasLLMGraphOperation.Add,
  TPasLLMGraphOperation.AddExpertScaled,
  TPasLLMGraphOperation.GatedActivation:begin
   Source:=aTensor.Sources[0];
   SourceB:=aTensor.Sources[1];

   if not assigned(Source) then begin

    // XIELU reads its second operand alone
    Source:=SourceB;
   end;

   Output:=Locate(aTensor);
   A:=Locate(Source);
   B:=Locate(SourceB);
   W:=B;

   if aTensor.Operation=TPasLLMGraphOperation.AddExpertScaled then begin

    // The factor of each row is the weight of the expert of the slot in the selection
    W:=Locate(aTensor.Sources[2]);
    Kernel:=fContext.GetKernel('add',['scaled'],[1]);
    Kernel.SetUInt32(Data,'bRows',TPasLLMUInt32(SourceB.CountRows));
    Kernel.SetFloat(Data,'factor',1.0);
    Kernel.SetUInt32(Data,'expertSlot',TPasLLMUInt32(aTensor.IntegerParameters[0]));
    Kernel.SetUInt32(Data,'selectionOffset',TPasLLMUInt32(W.Offset div SizeOf(TPasLLMFloat)));
    Kernel.SetUInt32(Data,'selectionStride1',TPasLLMUInt32(aTensor.Sources[2].Strides[1] div SizeOf(TPasLLMFloat)));
    Kernel.SetUInt32(Data,'selectionStride2',TPasLLMUInt32(aTensor.Sources[2].Strides[2] div SizeOf(TPasLLMFloat)));
   end else if aTensor.Operation=TPasLLMGraphOperation.Add then begin

    Kernel:=fContext.GetKernel('add',['scaled'],[0]);
    Kernel.SetUInt32(Data,'bRows',TPasLLMUInt32(SourceB.CountRows));

    if aTensor.IntegerParameters[0]<>0 then begin
     Kernel.SetFloat(Data,'factor',aTensor.FloatParameters[0]);
    end else begin
     Kernel.SetFloat(Data,'factor',1.0);
    end;

   end else begin
    Kernel:=fContext.GetKernel('gated',['activation'],[TPasLLMUInt32(aTensor.IntegerParameters[0])]);
    Kernel.SetFloat(Data,'alphaP',aTensor.FloatParameters[0]);
    Kernel.SetFloat(Data,'alphaN',aTensor.FloatParameters[1]);
    Kernel.SetFloat(Data,'beta',aTensor.FloatParameters[2]);
    Kernel.SetFloat(Data,'epsilon',aTensor.FloatParameters[3]);
   end;

   Kernel.SetUInt32(Data,'count',TPasLLMUInt32(aTensor.Counts[0]));
   Kernel.SetUInt32(Data,'rows',TPasLLMUInt32(aTensor.CountRows));
   SetRows(Kernel,Data,'a',Source,A,SizeOf(TPasLLMFloat));
   SetRows(Kernel,Data,'b',SourceB,B,SizeOf(TPasLLMFloat));
   SetRows(Kernel,Data,'y',aTensor,Output,SizeOf(TPasLLMFloat));

   if aTensor.Operation=TPasLLMGraphOperation.GatedActivation then begin
    RecordDispatch(Kernel,[A.Buffer,B.Buffer,Output.Buffer],Data,GroupsFor(aTensor.Counts[0],256),GroupsFor(aTensor.CountRows,1),1);
   end else begin
    RecordDispatch(Kernel,[A.Buffer,B.Buffer,Output.Buffer,W.Buffer],Data,GroupsFor(aTensor.Counts[0],256),GroupsFor(aTensor.CountRows,1),1);
   end;
  end;

  TPasLLMGraphOperation.Scale,
  TPasLLMGraphOperation.Clip,
  TPasLLMGraphOperation.Softcap,
  TPasLLMGraphOperation.Copy:begin
   Source:=aTensor.Sources[0];
   Output:=Locate(aTensor);
   A:=Locate(Source);

   case aTensor.Operation of
    TPasLLMGraphOperation.Scale:begin
     Kernel:=fContext.GetKernel('unary',['operation'],[0]);
    end;
    TPasLLMGraphOperation.Clip:begin
     Kernel:=fContext.GetKernel('unary',['operation'],[1]);
    end;
    TPasLLMGraphOperation.Softcap:begin
     Kernel:=fContext.GetKernel('unary',['operation'],[2]);
    end;
    else begin
     Kernel:=fContext.GetKernel('copy',[],[]);
    end;
   end;

   if aTensor.Operation<>TPasLLMGraphOperation.Copy then begin
    Kernel.SetFloat(Data,'parameter',aTensor.FloatParameters[0]);
   end;

   Kernel.SetUInt32(Data,'count',TPasLLMUInt32(aTensor.Counts[0]));
   Kernel.SetUInt32(Data,'rows',TPasLLMUInt32(aTensor.CountRows));
   SetRows(Kernel,Data,'a',Source,A,SizeOf(TPasLLMFloat));
   SetRows(Kernel,Data,'y',aTensor,Output,SizeOf(TPasLLMFloat));
   RecordDispatch(Kernel,[A.Buffer,Output.Buffer],Data,GroupsFor(aTensor.Counts[0],256),GroupsFor(aTensor.CountRows,1),1);
  end;

  TPasLLMGraphOperation.RMSNorm:begin
   Source:=aTensor.Sources[0];
   Output:=Locate(aTensor);
   A:=Locate(Source);

   if assigned(aTensor.Sources[1]) then begin
    W:=Locate(aTensor.Sources[1]);
    Kernel:=fContext.GetKernel('rmsnorm',['hasWeights','groupSize'],[1,fContext.fNormGroupSize]);
   end else begin
    W:=A;
    Kernel:=fContext.GetKernel('rmsnorm',['hasWeights','groupSize'],[0,fContext.fNormGroupSize]);
   end;

   Kernel.SetUInt32(Data,'count',TPasLLMUInt32(aTensor.Counts[0]));
   Kernel.SetUInt32(Data,'rows',TPasLLMUInt32(aTensor.CountRows));
   SetRows(Kernel,Data,'x',Source,A,SizeOf(TPasLLMFloat));
   SetRows(Kernel,Data,'y',aTensor,Output,SizeOf(TPasLLMFloat));
   Kernel.SetUInt32(Data,'wOffset',TPasLLMUInt32(W.Offset div SizeOf(TPasLLMFloat)));
   Kernel.SetFloat(Data,'epsilon',aTensor.FloatParameters[0]);
   RecordDispatch(Kernel,[A.Buffer,W.Buffer,Output.Buffer],Data,GroupsFor(aTensor.CountRows,1),1,1);
  end;

  TPasLLMGraphOperation.RoPE:begin
   Source:=aTensor.Sources[0];
   Output:=Locate(aTensor);
   A:=Locate(Source);
   HeadDim:=aTensor.Counts[0];
   Kernel:=fContext.GetKernel('rope',[],[]);
   Kernel.SetUInt32(Data,'headDim',TPasLLMUInt32(HeadDim));
   Kernel.SetUInt32(Data,'heads',TPasLLMUInt32(aTensor.Counts[1]));
   Kernel.SetUInt32(Data,'columns',TPasLLMUInt32(aTensor.Counts[2]));
   Kernel.SetUInt32(Data,'nonInterleaved',TPasLLMUInt32(ord(aTensor.IntegerParameters[PasLLMGraphRoPENonInterleaved]<>0)));
   Kernel.SetUInt32(Data,'aOffset',TPasLLMUInt32(A.Offset div SizeOf(TPasLLMFloat)));
   Kernel.SetUInt32(Data,'aStride1',TPasLLMUInt32(Source.Strides[1] div SizeOf(TPasLLMFloat)));
   Kernel.SetUInt32(Data,'aStride2',TPasLLMUInt32(Source.Strides[2] div SizeOf(TPasLLMFloat)));
   Kernel.SetUInt32(Data,'yOffset',TPasLLMUInt32(Output.Offset div SizeOf(TPasLLMFloat)));
   Kernel.SetUInt32(Data,'yStride1',TPasLLMUInt32(aTensor.Strides[1] div SizeOf(TPasLLMFloat)));
   Kernel.SetUInt32(Data,'yStride2',TPasLLMUInt32(aTensor.Strides[2] div SizeOf(TPasLLMFloat)));
   Kernel.SetUInt32(Data,'tableOffset',TPasLLMUInt32(fArenaOffsets[aTensor.Index] div SizeOf(TPasLLMFloat)));
   RecordDispatch(Kernel,[A.Buffer,Output.Buffer,fArena],Data,GroupsFor(HeadDim shr 1,64),GroupsFor(aTensor.Counts[1],1),GroupsFor(aTensor.Counts[2],1));
  end;

  TPasLLMGraphOperation.RotateSinks:begin
   Source:=aTensor.Sources[0];
   A:=Locate(Source);
   HeadDim:=aTensor.IntegerParameters[PasLLMGraphRotateSinksHeadDim];
   Heads:=aTensor.IntegerParameters[PasLLMGraphRotateSinksCountHeads];
   Count:=aTensor.IntegerParameters[PasLLMGraphRotateSinksCount];
   Kernel:=fContext.GetKernel('rotatesinks',[],[]);
   Kernel.SetUInt32(Data,'count',TPasLLMUInt32(Count));
   Kernel.SetUInt32(Data,'heads',TPasLLMUInt32(Heads));
   Kernel.SetUInt32(Data,'headDim',TPasLLMUInt32(HeadDim));
   Kernel.SetUInt32(Data,'nonInterleaved',TPasLLMUInt32(ord(aTensor.IntegerParameters[PasLLMGraphRotateSinksNonInterleaved]<>0)));
   Kernel.SetUInt32(Data,'kOffset',TPasLLMUInt32(A.Offset div SizeOf(TPasLLMFloat)));
   Kernel.SetUInt32(Data,'kStride',TPasLLMUInt32(aTensor.Strides[1] div SizeOf(TPasLLMFloat)));
   Kernel.SetUInt32(Data,'tableOffset',TPasLLMUInt32(fArenaOffsets[aTensor.Index] div SizeOf(TPasLLMFloat)));
   RecordDispatch(Kernel,[A.Buffer,fArena],Data,GroupsFor(HeadDim shr 1,64),GroupsFor(Heads,1),GroupsFor(Count,1));
  end;

  TPasLLMGraphOperation.Attention:begin
   Source:=aTensor.Sources[0];
   Output:=Locate(aTensor);
   A:=Locate(Source);
   B:=Locate(aTensor.Sources[1]);
   W:=Locate(aTensor.Sources[2]);
   SlidingWindow:=Max(aTensor.IntegerParameters[PasLLMGraphAttentionSlidingWindow],1);
   ChunkSize:=aTensor.IntegerParameters[PasLLMGraphAttentionChunkSize];

   if ChunkSize<=0 then begin
    ChunkSize:=SlidingWindow;
   end;

   HeadDim:=aTensor.IntegerParameters[PasLLMGraphAttentionHeadDim];
   Tiles:=AttentionTileCount(aTensor,ColumnsPerDispatch);

   if Tiles>0 then begin
    Kernel:=fContext.GetKernel('attention',['groupSize','tiled'],[128,1]);
   end else begin
    Kernel:=fContext.GetKernel('attention',['groupSize','tiled'],[fContext.fAttentionGroupSize,0]);
   end;

   Kernel.SetUInt32(Data,'headDim',TPasLLMUInt32(HeadDim));
   Kernel.SetUInt32(Data,'queryHeads',TPasLLMUInt32(aTensor.IntegerParameters[PasLLMGraphAttentionCountQueryHeads]));
   Kernel.SetUInt32(Data,'keyValueHeads',TPasLLMUInt32(aTensor.IntegerParameters[PasLLMGraphAttentionCountKeyValueHeads]));
   Kernel.SetUInt32(Data,'position',TPasLLMUInt32(aTensor.IntegerParameters[PasLLMGraphAttentionPosition]));
   Kernel.SetUInt32(Data,'maximumSequenceLength',TPasLLMUInt32(aTensor.IntegerParameters[PasLLMGraphAttentionMaximumSequenceLength]));
   Kernel.SetUInt32(Data,'sliding',TPasLLMUInt32(ord(aTensor.IntegerParameters[PasLLMGraphAttentionType]=ord(TPasLLMAttentionType.SlidingWindow))));
   Kernel.SetUInt32(Data,'windowType',TPasLLMUInt32(aTensor.IntegerParameters[PasLLMGraphAttentionSWAType]));
   Kernel.SetUInt32(Data,'slidingWindow',TPasLLMUInt32(SlidingWindow));
   Kernel.SetUInt32(Data,'chunkSize',TPasLLMUInt32(ChunkSize));
   Kernel.SetUInt32(Data,'causal',TPasLLMUInt32(ord(aTensor.IntegerParameters[PasLLMGraphAttentionCausal]<>0)));
   Kernel.SetUInt32(Data,'columns',TPasLLMUInt32(aTensor.Counts[1]));
   Kernel.SetUInt32(Data,'qOffset',TPasLLMUInt32(A.Offset div SizeOf(TPasLLMFloat)));
   Kernel.SetUInt32(Data,'qStride',TPasLLMUInt32(Source.Strides[1] div SizeOf(TPasLLMFloat)));
   Kernel.SetUInt32(Data,'kOffset',TPasLLMUInt32(B.Offset div SizeOf(TPasLLMFloat)));
   Kernel.SetUInt32(Data,'kStride',TPasLLMUInt32(aTensor.Sources[1].Strides[1] div SizeOf(TPasLLMFloat)));
   Kernel.SetUInt32(Data,'vOffset',TPasLLMUInt32(W.Offset div SizeOf(TPasLLMFloat)));
   Kernel.SetUInt32(Data,'vStride',TPasLLMUInt32(aTensor.Sources[2].Strides[1] div SizeOf(TPasLLMFloat)));
   Kernel.SetUInt32(Data,'yOffset',TPasLLMUInt32(Output.Offset div SizeOf(TPasLLMFloat)));
   Kernel.SetUInt32(Data,'yStride',TPasLLMUInt32(aTensor.Strides[1] div SizeOf(TPasLLMFloat)));
   Kernel.SetFloat(Data,'softcap',aTensor.FloatParameters[0]);
   Heads:=aTensor.IntegerParameters[PasLLMGraphAttentionCountQueryHeads];

   if Tiles>0 then begin

    Merge:=fContext.GetKernel('attentionmerge',[],[]);
    FillChar(MergeData,SizeOf(MergeData),#0);
    Merge.SetUInt32(MergeData,'headDim',HeadDim);
    Merge.SetUInt32(MergeData,'heads',Heads);
    Merge.SetUInt32(MergeData,'count',Tiles);
    Merge.SetUInt32(MergeData,'yStride',aTensor.Strides[1] div SizeOf(TPasLLMFloat));
    Column:=0;

    while Column<aTensor.Counts[1] do begin

     Count:=Min(ColumnsPerDispatch,aTensor.Counts[1]-Column);
     Kernel.SetUInt32(Data,'firstColumn',Column);
     RecordDispatch(Kernel,[A.Buffer,B.Buffer,W.Buffer,fAttentionTiles],Data,Heads,Count,Tiles);
     Barrier;
     Merge.SetUInt32(MergeData,'yOffset',(Output.Offset+(Column*aTensor.Strides[1])) div SizeOf(TPasLLMFloat));
     RecordDispatch(Merge,[fAttentionTiles,Output.Buffer],MergeData,Heads,Count,1);
     inc(Column,Count);

     if Column<aTensor.Counts[1] then begin
      Barrier;
     end;

    end;

   end else begin
    RecordDispatch(Kernel,[A.Buffer,B.Buffer,W.Buffer,Output.Buffer],Data,
                          GroupsFor(Heads,1),GroupsFor(aTensor.Counts[1],1),GroupsFor(HeadDim,fContext.fAttentionGroupSize));
   end;
  end;

  else begin
   raise EPasLLMBackendGPU.Create(((((('Operation '+IntToStr(ord(aTensor.Operation)))+' of node "')+aTensor.Name)+'" is not supported by the ')+Name)+' backend');
  end;
 end;

 Barrier;

end;

// Copy a live host result to its planned device storage.
procedure TPasLLMBackendGPU.UploadNode(const aTensor:TPasLLMGraphTensor);
var Location:TPasLLMGPULocation;
    Row,Offset:TPasLLMSizeInt;
    Data:Pointer;
begin

 Location:=Locate(aTensor);

 if aTensor.IsContiguous then begin
  fContext.WriteBuffer(Location.Buffer,Location.Offset,aTensor.Data,aTensor.DataSize);
 end else begin
  for Row:=0 to aTensor.CountRows-1 do begin
   Data:=aTensor.RowPointerAt(Row);
   Offset:=TPasLLMSizeInt(TPasLLMPtrUInt(Data)-TPasLLMPtrUInt(aTensor.Data));
   fContext.WriteBuffer(Location.Buffer,Location.Offset+Offset,Data,aTensor.RowSize);
  end;
 end;

end;

// Keep an existing external mirror current after a host write without allocating a device copy.
procedure TPasLLMBackendGPU.UpdateMirror(const aTensor:TPasLLMGraphTensor);
var Index:TPasLLMInt32;
begin

 if fMirrorIndices.TryGet(aTensor.Storage.Data,Index) then begin

  if not fLocked then begin
   fContext.Lock.Acquire;
  end;

  try
   UploadNode(aTensor);
  finally
   if not fLocked then begin
    fContext.Lock.Release;
   end;
  end;

 end;

end;

// Reads the result of a node back into its host data, row by row where it is not contiguous
procedure TPasLLMBackendGPU.DownloadNode(const aTensor:TPasLLMGraphTensor);
var Location:TPasLLMGPULocation;
    Row:TPasLLMSizeInt;
begin

 if assigned(aTensor.Data) then begin

  Location:=Locate(aTensor);

  if aTensor.IsContiguous then begin
   fContext.ReadBuffer(Location.Buffer,Location.Offset,aTensor.Data,aTensor.DataSize);
  end else begin
   for Row:=0 to aTensor.CountRows-1 do begin
    fContext.ReadBuffer(Location.Buffer,
                      Location.Offset+TPasLLMSizeInt(TPasLLMPtrUInt(aTensor.RowPointerAt(Row))-TPasLLMPtrUInt(aTensor.Data)),
                      aTensor.RowPointerAt(Row),
                      aTensor.RowSize);
   end;
  end;

 end;

end;

procedure TPasLLMBackendGPU.BeginGraph(const aGraph:TPasLLMGraph;const aBufferSize:TPasLLMSizeInt);
begin
 fContext.Lock.Acquire;
 try
  PrepareGraph(aGraph,aBufferSize);
  fLocked:=true;
 except
  fContext.Lock.Release;
  raise;
 end;
end;

// Prepare tensor buffers and uploads for this graph execution.
procedure TPasLLMBackendGPU.PrepareGraph(const aGraph:TPasLLMGraph;const aBufferSize:TPasLLMSizeInt);
var Index,SourceIndex:TPasLLMInt32;
    ScratchSize,Tiles,Columns:TPasLLMSizeInt;
    Tensor:TPasLLMGraphTensor;
begin

 // Size temporary storage for operations assigned to the device.
 ScratchSize:=0;

 for Index:=0 to aGraph.Count-1 do begin

  Tensor:=aGraph[Index];

  if Tensor.BackendTag<>0 then begin
   continue;
  end;

  if not Supports(Tensor) then begin
   raise EPasLLMBackendGPU.Create(((((('Operation '+IntToStr(ord(Tensor.Operation)))+' of node "')+Tensor.Name)+'" is not supported by the ')+Name)+' backend');
  end;

  if Tensor.Operation=TPasLLMGraphOperation.Attention then begin
   Tiles:=AttentionTileCount(Tensor,Columns);
   ScratchSize:=Max(ScratchSize,((Tiles*Columns)*Tensor.IntegerParameters[PasLLMGraphAttentionCountQueryHeads])*
                                ((Tensor.IntegerParameters[PasLLMGraphAttentionHeadDim]+2)*SizeOf(TPasLLMFloat)));
  end;

 end;

 // Grow the attention scratch buffer to fit the largest device operation.
 if (ScratchSize>0) and ((not assigned(fAttentionTiles)) or (fAttentionTiles.Size<TPasLLMSizeUInt(ScratchSize))) then begin
  FreeAndNil(fAttentionTiles);
  fAttentionTiles:=fContext.AllocateBuffer(ScratchSize,TPasLLMGPUBufferUsage.DeviceLocal);
 end;

 // The buffer plan of the executor
 if (not assigned(fIntermediate)) or (fIntermediateSize<aBufferSize) then begin
  FreeAndNil(fIntermediate);
  fIntermediateSize:=Max(aBufferSize,fIntermediateSize+(fIntermediateSize shr 1));
  fIntermediate:=fContext.AllocateBuffer(fIntermediateSize,TPasLLMGPUBufferUsage.DeviceLocal);
 end;

 // The host data of this execution
 fArenaUsed:=0;
 fTableOffsets.Clear;
 fArenaOffsets:=nil;
 SetLength(fArenaOffsets,aGraph.Count);

 for Index:=0 to aGraph.Count-1 do begin
  fArenaOffsets[Index]:=-1;
 end;

 // Prepare staging data for this execution.
 for Index:=0 to aGraph.Count-1 do begin
  Tensor:=aGraph[Index];

  if (Tensor.BackendTag=0) or (Tensor.Role=TPasLLMGraphTensorRole.Input) then begin
   PrepareNode(Tensor);
  end;
 end;

 // Allocate the upload arena after computing all staging offsets.
 if (not assigned(fArena)) or (fArenaSize<fArenaUsed) then begin
  FreeAndNil(fArena);
  fArenaSize:=Max(fArenaUsed,fArenaSize*2)+4096;
  fArena:=fContext.AllocateBuffer(fArenaSize,TPasLLMGPUBufferUsage.Upload);
 end;

 if fArenaUsed>0 then begin
  fContext.WriteArena(fArena,@fArenaData[0],fArenaUsed);
 end;

 // Device copies of everything the nodes read, before any commands are recorded
 for Index:=0 to aGraph.Count-1 do begin

  Tensor:=aGraph[Index];

  if (Tensor.BackendTag=0) and (not (Tensor.Operation in [TPasLLMGraphOperation.None,TPasLLMGraphOperation.View,TPasLLMGraphOperation.GetRows])) then begin

   Locate(Tensor);

   for SourceIndex:=0 to Tensor.CountSources-1 do begin
    if assigned(Tensor.Sources[SourceIndex]) then begin
     Locate(Tensor.Sources[SourceIndex]);
    end;
   end;

  end;

 end;

end;

// Complete pending device work and make the requested graph outputs available.
procedure TPasLLMBackendGPU.EndGraph(const aGraph:TPasLLMGraph);
var Index:TPasLLMInt32;
    Tensor:TPasLLMGraphTensor;
begin

 try

  // Results bound to memory of the caller
  for Index:=0 to aGraph.Count-1 do begin

   Tensor:=aGraph[Index];

   if ((Tensor.BackendTag=0) and (Tensor.Role=TPasLLMGraphTensorRole.External)) and
      (not (Tensor.Operation in [TPasLLMGraphOperation.None,TPasLLMGraphOperation.View,TPasLLMGraphOperation.Copy,TPasLLMGraphOperation.RotateSinks])) then begin
    DownloadNode(Tensor);
   end;

  end;
 finally
  if fLocked then begin
   fLocked:=false;
   fContext.Lock.Release;
  end;
 end;

end;

function TPasLLMBackendGPU.CanExecuteGraph:Boolean;
begin
 result:=true;
end;

procedure TPasLLMBackendGPU.ReleaseCommands;
begin
end;

procedure TPasLLMBackendGPU.BeginKernelBatch;
begin
 try
  BeginCommands;
  Barrier;
 except
  ReleaseCommands;
  raise;
 end;
end;

// Record a kernel dispatch with its buffers and constants.
procedure TPasLLMBackendGPU.RecordKernel(const aKernel:TPasLLMGPUKernel;const aBuffers:array of TPasLLMGPUBuffer;
                                         const aNames:array of TPasLLMUTF8String;const aValues:array of TPasLLMUInt32;
                                         const aGroupsX,aGroupsY,aGroupsZ:TPasLLMUInt32;const aBarrier:boolean);
var Data:TPasLLMGPUPushConstantData;
    Index:TPasLLMSizeInt;
begin

 if length(aNames)<>length(aValues) then begin
  raise EPasLLMBackendGPU.Create('Mismatched push constants for '+aKernel.Name);
 end;

 // Unspecified parameters have the same zero defaults for every dispatch.
 FillChar(Data,SizeOf(Data),0);

 for Index:=0 to length(aNames)-1 do begin
  aKernel.SetUInt32(Data,aNames[Index],aValues[Index]);
 end;

 // Make this kernel's outputs visible to subsequent commands.
 RecordDispatch(aKernel,aBuffers,Data,aGroupsX,aGroupsY,aGroupsZ);
 if aBarrier then begin
  Barrier;
 end;

end;

// Each lane reads and replaces its own logit after all projection tiles have written their rows.
procedure TPasLLMBackendGPU.RecordSoftCap(const aBuffer:TPasLLMGPUBuffer;const aCount:TPasLLMInt32;const aCap:TPasLLMFloat);
var Kernel:TPasLLMGPUKernel;
begin
 Kernel:=fContext.GetKernel('unary',['operation'],[2]);
 RecordKernel(Kernel,[aBuffer,aBuffer],['count','rows','aCount1','aCount2','yCount1','yCount2','parameter'],
              [aCount,1,1,1,1,1,PPasLLMUInt32(@aCap)^],GroupsFor(aCount,256));
end;

procedure TPasLLMBackendGPU.RecordCopy(const aSource,aDestination:TPasLLMGPUBuffer;const aSourceOffset,aDestinationOffset,aSize:TPasLLMSizeInt;
                                       const aBarrier:boolean);
begin
 CopyBuffer(aSource,aDestination,aSourceOffset,aDestinationOffset,aSize);
 if aBarrier then begin
  Barrier;
 end;
end;

procedure TPasLLMBackendGPU.EndKernelBatch(const aSubmit:boolean);
begin
 try
  if aSubmit then begin
   Submit;
  end;
 finally
  ReleaseCommands;
 end;
end;

// Submit the kernel with the requested workgroup dimensions.
procedure TPasLLMBackendGPU.DispatchKernel(const aName:TPasLLMUTF8String;const aBuffers:array of TPasLLMGPUBuffer;
                                          const aNames:array of TPasLLMUTF8String;const aValues:array of TPasLLMUInt32;
                                          const aGroupsX,aGroupsY,aGroupsZ:TPasLLMUInt32);
var Kernel:TPasLLMGPUKernel;
begin

 Kernel:=fContext.GetKernel(aName,[],[]);
 BeginKernelBatch;

 try
  RecordKernel(Kernel,aBuffers,aNames,aValues,aGroupsX,aGroupsY,aGroupsZ);
 except
  EndKernelBatch(false);
  raise;
 end;

 // Synchronous callers may immediately consume the result.
 EndKernelBatch(true);

end;

procedure TPasLLMBackendGPU.ExecuteGraph(const aGraph:TPasLLMGraph);
begin
 ExecuteRange(aGraph,0,aGraph.Count-1);
end;

procedure TPasLLMBackendGPU.ExecuteRange(const aGraph:TPasLLMGraph;const aFirst,aLast:TPasLLMInt32);
var Index:TPasLLMInt32;
    Tensor:TPasLLMGraphTensor;
begin
 BeginCommands;
 for Index:=aFirst to aLast do begin
  Tensor:=aGraph[Index];
  if not (Tensor.Operation in [TPasLLMGraphOperation.None,TPasLLMGraphOperation.View]) then begin
   RecordNode(Tensor);
  end;
 end;
 Submit;
end;

// One node on its own, then its result in its host data, so that a reference backend sees what the device computed
procedure TPasLLMBackendGPU.Compute(const aTensor:TPasLLMGraphTensor);
begin
 BeginCommands;
 RecordNode(aTensor);
 Submit;
 DownloadNode(aTensor);
end;

// Forget the external buffer while its host address still identifies this allocation.
procedure TPasLLMBackendGPU.ReleaseHostMirror(const aData:Pointer;const aReadBack:boolean);
var Index:TPasLLMInt32;
    Mirror:PPasLLMGPUMirror;
begin

 fContext.Lock.Acquire;
 try
  if not fMirrorIndices.TryGet(aData,Index) then begin
   exit;
  end;

  // Preserve the device-owned rows before the host resizes its storage.
  Mirror:=@fMirrors[Index];
  if aReadBack then begin
   fContext.ReadBuffer(Mirror^.Buffer,0,aData,Mirror^.Size);
  end;

  // Keep the address index contiguous when removing a mirror from the middle.
  FreeAndNil(Mirror^.Buffer);
  fMirrorIndices.Delete(aData);
  dec(fCountMirrors);
  if Index<fCountMirrors then begin
   Mirror^:=fMirrors[fCountMirrors];
   fMirrorIndices[Mirror^.Data]:=Index;
  end;
  fMirrors[fCountMirrors]:=Default(TPasLLMGPUMirror);
 finally
  fContext.Lock.Release;
 end;

end;

// Download the tensor range required by the host.
procedure TPasLLMBackendGPU.ReadBackHostData(const aData:Pointer;const aSize:TPasLLMSizeInt);
var Index:TPasLLMInt32;
    Start,Stop,MirrorStart:TPasLLMPtrUInt;
begin

 fContext.Lock.Acquire;

 try
  for Index:=0 to fCountMirrors-1 do begin

   MirrorStart:=TPasLLMPtrUInt(fMirrors[Index].Data);
   Start:=Max(TPasLLMPtrUInt(aData),MirrorStart);
   Stop:=Min(TPasLLMPtrUInt(aData)+TPasLLMPtrUInt(aSize),MirrorStart+TPasLLMPtrUInt(fMirrors[Index].Size));

   if Start<Stop then begin
    fContext.ReadBuffer(fMirrors[Index].Buffer,TPasLLMSizeInt(Start-MirrorStart),Pointer(Start),TPasLLMSizeInt(Stop-Start));
   end;

  end;
 finally
  fContext.Lock.Release;
 end;

end;

// Update the mirrored data after a host-side write.
procedure TPasLLMBackendGPU.HostDataChanged(const aData:Pointer;const aSize:TPasLLMSizeInt);
var Index:TPasLLMInt32;
    Start,Stop,MirrorStart:TPasLLMPtrUInt;
begin

 fContext.Lock.Acquire;

 try
  for Index:=0 to fCountMirrors-1 do begin

   MirrorStart:=TPasLLMPtrUInt(fMirrors[Index].Data);
   Start:=Max(TPasLLMPtrUInt(aData),MirrorStart);
   Stop:=Min(TPasLLMPtrUInt(aData)+TPasLLMPtrUInt(aSize),MirrorStart+TPasLLMPtrUInt(fMirrors[Index].Size));

   if Start<Stop then begin
    fContext.WriteBuffer(fMirrors[Index].Buffer,TPasLLMSizeInt(Start-MirrorStart),Pointer(Start),TPasLLMSizeInt(Stop-Start));
   end;

  end;
 finally
  fContext.Lock.Release;
 end;

end;

end.
