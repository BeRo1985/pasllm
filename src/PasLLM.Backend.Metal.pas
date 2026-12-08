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
unit PasLLM.Backend.Metal;
{$i PasLLM.inc}

interface

{$if defined(darwin) or defined(macos)}
{$define PasLLMMetalAvailable}
{$ifend}

{$ifdef PasLLMMetalAvailable}
uses SysUtils,
     Math,
     PasLLM.Types,
     PasLLM.Graph,
     PasLLM.Backend.GPU,
     GUSL.ShaderLanguage.Types,
     GUSL.ShaderLanguage,
     PasLLM.Metal.API;

type EPasLLMBackendMetal=class(EPasLLMBackendGPU);

     // Owns the Metal device, command queue and resources used for inference.
     { TPasLLMMetalContext }
     TPasLLMMetalContext=class(TPasLLMGPUContext)
      private
       fDevice:Pointer;
       fQueue:Pointer;
       fDeviceName:TPasLLMUTF8String;
      protected
       function AllocateBuffer(const aSize:TPasLLMSizeInt;const aUsage:TPasLLMGPUBufferUsage):TPasLLMGPUBuffer; override;
       function TryAllocateBuffer(const aSize:TPasLLMSizeInt;const aUsage:TPasLLMGPUBufferUsage):TPasLLMGPUBuffer; override;
       function CreateWeightBuffer(const aData:Pointer;const aSize:TPasLLMSizeInt):TPasLLMGPUBuffer; override;
       procedure WriteBuffer(const aBuffer:TPasLLMGPUBuffer;const aOffset:TPasLLMSizeInt;const aData:Pointer;const aSize:TPasLLMSizeInt); override;
       procedure ReadBuffer(const aBuffer:TPasLLMGPUBuffer;const aOffset:TPasLLMSizeInt;const aData:Pointer;const aSize:TPasLLMSizeInt); override;
       procedure WriteArena(const aBuffer:TPasLLMGPUBuffer;const aData:Pointer;const aSize:TPasLLMSizeInt); override;
       function CreateKernel(const aName:TPasLLMUTF8String;const aSpecNames:array of TPasLLMUTF8String;const aSpecValues:array of TPasLLMUInt32):TPasLLMGPUKernel; override;
       procedure WaitIdle; override;
      public
       constructor Create; reintroduce;
       destructor Destroy; override;
       property DeviceName:TPasLLMUTF8String read fDeviceName;
     end;

     // Records graph operations into Metal compute command buffers.
     { TPasLLMBackendMetal }
     TPasLLMBackendMetal=class(TPasLLMBackendGPU)
      private
       fPool:Pointer;
       fCommand:Pointer;
       fCompute:Pointer;
       fBlit:Pointer;
       procedure EndEncoders;
      protected
       procedure ReleaseCommands; override;
       procedure BeginCommands; override;
       procedure Barrier; override;
       procedure Submit; override;
       procedure CopyBuffer(const aSource,aDestination:TPasLLMGPUBuffer;const aSourceOffset,aDestinationOffset,aSize:TPasLLMSizeInt); override;
       procedure RecordDispatch(const aKernel:TPasLLMGPUKernel;const aBuffers:array of TPasLLMGPUBuffer;const aData:TPasLLMGPUPushConstantData;const aGroupsX,aGroupsY,aGroupsZ:TPasLLMUInt32); override;
      public
       constructor Create(const aContext:TPasLLMMetalContext;const aOwner:TObject); reintroduce;
       destructor Destroy; override;
       procedure Compute(const aTensor:TPasLLMGraphTensor); override;
       procedure ExecuteGraph(const aGraph:TPasLLMGraph); override;
     end;
{$endif}

implementation

{$ifdef PasLLMMetalAvailable}
uses PasLLM.Kernels;

// Wraps a Metal buffer and its host-accessible address range.
type { TPasLLMMetalBuffer }
     TPasLLMMetalBuffer=class(TPasLLMGPUBuffer)
      private
       fHandle:Pointer;
       fContents:PPasLLMUInt8Array;
      public
       constructor Create(const aHandle:Pointer;const aSize:TPasLLMSizeUInt); reintroduce;
       destructor Destroy; override;
       function Address(const aOffset,aSize:TPasLLMSizeInt):Pointer;
     end;

     // Stores the compiled Metal function and its specialized compute pipeline.
     { TPasLLMMetalKernel }
     TPasLLMMetalKernel=class(TPasLLMGPUKernel)
      private
       fPipeline:Pointer;
       fSharedSizes:TPasLLMUInt32DynamicArray;
       procedure Specialize(const aReflection:TGUSLReflection;const aConstants:Pointer;const aNames:array of TPasLLMUTF8String;const aValues:array of TPasLLMUInt32);
      public
       constructor Create(const aContext:TPasLLMMetalContext;const aName:TPasLLMUTF8String;const aNames:array of TPasLLMUTF8String;const aValues:array of TPasLLMUInt32); reintroduce;
       destructor Destroy; override;
       procedure EncodeDispatch(const aEncoder:Pointer;const aBuffers:array of TPasLLMGPUBuffer;const aData:TPasLLMGPUPushConstantData;const aGroupsX,aGroupsY,aGroupsZ:TPasLLMUInt32);
     end;

type EPasLLMMetalBufferAllocation=class(EPasLLMBackendMetal);

{ TPasLLMMetalBuffer }

// Take ownership of the Metal buffer handle and validate its size.
constructor TPasLLMMetalBuffer.Create(const aHandle:Pointer;const aSize:TPasLLMSizeUInt);
begin
 inherited Create(nil,aSize);
 fHandle:=aHandle;
 if not assigned(fHandle) then begin
  raise EPasLLMMetalBufferAllocation.Create(('Metal failed to allocate '+IntToStr(aSize))+' bytes of shared storage');
 end;
 fContents:=PasLLMMetalContents(fHandle);
end;

destructor TPasLLMMetalBuffer.Destroy;
begin
 PasLLMMetalRelease(fHandle);
 inherited Destroy;
end;

// Resolve an offset in the mapped Metal buffer.
function TPasLLMMetalBuffer.Address(const aOffset,aSize:TPasLLMSizeInt):Pointer;
begin
 if (((aOffset<0) or (aSize<0)) or (TPasLLMSizeUInt(aOffset)>Size)) or (TPasLLMSizeUInt(aSize)>(Size-TPasLLMSizeUInt(aOffset))) then begin
  raise EPasLLMBackendMetal.Create('Metal buffer access exceeds shared storage');
 end;
 result:=@fContents^[aOffset];
end;

{ TPasLLMMetalKernel }

// Compile the named shader for the Metal device.
constructor TPasLLMMetalKernel.Create(const aContext:TPasLLMMetalContext;const aName:TPasLLMUTF8String;const aNames:array of TPasLLMUTF8String;const aValues:array of TPasLLMUInt32);
var Source:TPasLLMUTF8String;
    Options,Constants,LibraryObject,Entry,Error:Pointer;
    Reflection:TGUSLReflection;
    Compiler:TGUSLCompiler;
begin

 inherited Create(aName);

 if not PasLLMKernelSource(aName,Source) then begin
  raise EPasLLMBackendMetal.Create(('Unknown Metal kernel "'+aName)+'"');
 end;

 // Read the checked shader layout to construct the Metal pipeline.
 Compiler:=aContext.KernelCompiler(aName,Source,TGUSLTarget.Metal,EPasLLMBackendMetal);
 Reflection:=Compiler.Reflection;
 SetLayout(Reflection);

 // Keep only the specialized pipeline once the library and entry point have compiled.
 Options:=PasLLMMetalNewCompileOptions;
 Constants:=PasLLMMetalNewConstants;
 LibraryObject:=nil;
 Entry:=nil;

 try

  Specialize(Reflection,Constants,aNames,aValues);
  LibraryObject:=PasLLMMetalNewLibrary(aContext.fDevice,Compiler.MSL,Options,Error);

  if not assigned(LibraryObject) then begin
   raise EPasLLMBackendMetal.Create((aName+' library: ')+PasLLMMetalErrorText(Error));
  end;

  Entry:=PasLLMMetalNewFunction(LibraryObject,Reflection.EntryPoint,Constants,Error);

  if not assigned(Entry) then begin
   raise EPasLLMBackendMetal.Create((aName+' specialization: ')+PasLLMMetalErrorText(Error));
  end;

  fPipeline:=PasLLMMetalNewPipeline(aContext.fDevice,Entry,Error);

  if not assigned(fPipeline) then begin
   raise EPasLLMBackendMetal.Create((aName+' pipeline: ')+PasLLMMetalErrorText(Error));
  end;

  if ((TPasLLMUInt64(fWorkgroupSize[0])*fWorkgroupSize[1])*fWorkgroupSize[2])>PasLLMMetalMaxPipelineThreads(fPipeline) then begin
   raise EPasLLMBackendMetal.Create(aName+' exceeds the thread limit of its pipeline');
  end;

 finally
  PasLLMMetalRelease(Entry);
  PasLLMMetalRelease(LibraryObject);
  PasLLMMetalRelease(Constants);
  PasLLMMetalRelease(Options);
 end;

end;

destructor TPasLLMMetalKernel.Destroy;
begin
 PasLLMMetalRelease(fPipeline);
 inherited Destroy;
end;

// Compile a Metal pipeline with the requested function constants.
procedure TPasLLMMetalKernel.Specialize(const aReflection:TGUSLReflection;const aConstants:Pointer;const aNames:array of TPasLLMUTF8String;const aValues:array of TPasLLMUInt32);
var Index,Slot,Dimension:TPasLLMInt32;
    Values:TPasLLMUInt32DynamicArray;
    Info:PGUSLSpecConstantInfo;
    DataType:TPasLLMNativeUInt;
begin

 if length(aNames)<>length(aValues) then begin
  raise EPasLLMBackendMetal.Create(fName+' has an incomplete specialization');
 end;

 Values:=nil;
 SetLength(Values,length(aReflection.SpecConstants));

 for Index:=0 to length(Values)-1 do begin
  Values[Index]:=aReflection.SpecConstants[Index].DefaultBits;
 end;

 // Metal expects the scalar type of the function constant as well as its bits.
 for Index:=0 to length(aNames)-1 do begin

  Slot:=aReflection.IndexOfSpecConstant(aNames[Index]);

  if Slot<0 then begin
   raise EPasLLMBackendMetal.Create(((fName+' has no function constant "')+aNames[Index])+'"');
  end;

  Info:=@aReflection.SpecConstants[Slot];
  Values[Slot]:=aValues[Index];

  case Info^.Base of
   TGUSLBase.UInt:begin
    DataType:=PasLLMMetalDataTypeUInt;
   end;
   TGUSLBase.Int:begin
    DataType:=PasLLMMetalDataTypeInt;
   end;
   TGUSLBase.Float:begin
    DataType:=PasLLMMetalDataTypeFloat;
   end;
   TGUSLBase.Bool:begin
    DataType:=PasLLMMetalDataTypeBool;
    Values[Slot]:=ord(aValues[Index]<>0);
   end;
   else begin
    raise EPasLLMBackendMetal.Create(fName+' has an unsupported function constant type');
   end;
  end;

  PasLLMMetalSetFunctionConstant(aConstants,@Values[Slot],DataType,Info^.ID);

 end;

 // The dispatch and the dynamic threadgroup allocations use the same specialization as the pipeline.
 SetLength(fSharedSizes,length(aReflection.DynamicShared));

 for Slot:=0 to length(Values)-1 do begin

  Info:=@aReflection.SpecConstants[Slot];

  for Dimension:=0 to 2 do begin
   if aReflection.WorkgroupSize[Dimension].SpecID=Info^.ID then begin
    fWorkgroupSize[Dimension]:=Values[Slot];
   end;
  end;

  // Propagate the specialization value into dependent threadgroup allocations.
  for Index:=0 to length(fSharedSizes)-1 do begin
   if aReflection.DynamicShared[Index].SpecID=Info^.ID then begin
    fSharedSizes[Index]:=((Values[Slot]*TPasLLMUInt32(aReflection.DynamicShared[Index].ElementStride))+15) and (not TPasLLMUInt32(15));
   end;
  end;

 end;

end;

// Bind the Metal pipeline and its resources and encode the compute dispatch.
procedure TPasLLMMetalKernel.EncodeDispatch(const aEncoder:Pointer;const aBuffers:array of TPasLLMGPUBuffer;const aData:TPasLLMGPUPushConstantData;const aGroupsX,aGroupsY,aGroupsZ:TPasLLMUInt32);
var Index:TPasLLMInt32;
    Groups,Threads:TPasLLMMetalSize;
begin

 if length(aBuffers)<>fCountBindings then begin
  raise EPasLLMBackendMetal.Create(((fName+' needs ')+IntToStr(fCountBindings))+' buffers');
 end;

 PasLLMMetalSetPipeline(aEncoder,fPipeline);

 for Index:=0 to fCountBindings-1 do begin
  PasLLMMetalSetBuffer(aEncoder,TPasLLMMetalBuffer(aBuffers[Index]).fHandle,0,Index);
 end;

 if fPushConstantSize>0 then begin
  PasLLMMetalSetBytes(aEncoder,@aData[0],fPushConstantSize,fCountBindings);
 end;

 // Bind the specialized threadgroup memory lengths.
 for Index:=0 to length(fSharedSizes)-1 do begin
  PasLLMMetalSetSharedMemory(aEncoder,fSharedSizes[Index],Index);
 end;

 // Calculate the dispatch grid after binding all kernel arguments.
 Groups.Width:=aGroupsX;
 Groups.Height:=aGroupsY;
 Groups.Depth:=aGroupsZ;
 Threads.Width:=fWorkgroupSize[0];
 Threads.Height:=fWorkgroupSize[1];
 Threads.Depth:=fWorkgroupSize[2];
 PasLLMMetalDispatch(aEncoder,Groups,Threads);

end;

{ TPasLLMMetalContext }

// Select a supported Metal device and create its command queue.
constructor TPasLLMMetalContext.Create;
var Pool:Pointer;
begin

 inherited Create;
 Pool:=PasLLMMetalNewPool;

 try

  fDevice:=PasLLMMetalCreateDevice;

  if (not assigned(fDevice)) or (PasLLMMetalSupportsFamily(fDevice,PasLLMMetalFamilyApple7)=0) then begin
   raise EPasLLMBackendMetal.Create('Metal requires an Apple family 7 or newer GPU');
  end;

  fDeviceName:=PasLLMMetalDeviceName(fDevice);
  fDeviceMemoryBytes:=PasLLMMetalRecommendedWorkingSet(fDevice);

  // A buffer argument spans its whole buffer; the kernels address it with 32-bit indices as on Vulkan.
  fMaximumStorageBufferRange:=Min(TPasLLMUInt64(PasLLMMetalMaxBufferLength(fDevice)),TPasLLMUInt64(high(TPasLLMUInt32)));
  fQueue:=PasLLMMetalNewQueue(fDevice);

  if not assigned(fQueue) then begin
   raise EPasLLMBackendMetal.Create('Metal could not create the command queue');
  end;

  // Apple GPUs run a SIMD group of 32 threads per matrix row.
  fCapabilities:=[TGUSLCapability.Int8,TGUSLCapability.Int16,TGUSLCapability.Float16,
                  TGUSLCapability.StorageBuffer8Bit,TGUSLCapability.StorageBuffer16Bit,
                  TGUSLCapability.SubgroupBasic,TGUSLCapability.SubgroupArithmetic,
                  TGUSLCapability.SubgroupShuffle,TGUSLCapability.SubgroupBallot,TGUSLCapability.SIMDGroupMatrixHalf];
  fCompiler.Version:=TGUSLSPIRVVersion.SPIRV15;
  fMatMulRowsPerGroup:=4;
  fMatMulGroupSize:=32*fMatMulRowsPerGroup;
  fNormGroupSize:=128;
  fAttentionGroupSize:=128;

  // On Apple GPUs the short-block projection stays faster than the prompt kernel up to its 16 positions, and BF16 rows
  // of one position per workgroup stay faster up to 19 positions.
  fPromptMatrixPositions:=17;
  fPromptMatrixBF16Positions:=20;

  InitializeTables;

 finally
  PasLLMMetalRelease(Pool);
 end;

end;

destructor TPasLLMMetalContext.Destroy;
begin
 ClearResources;
 PasLLMMetalRelease(fQueue);
 PasLLMMetalRelease(fDevice);
 inherited Destroy;
end;

// Allocate a Metal buffer with the requested storage mode.
function TPasLLMMetalContext.AllocateBuffer(const aSize:TPasLLMSizeInt;const aUsage:TPasLLMGPUBufferUsage):TPasLLMGPUBuffer;
var Size:TPasLLMSizeInt;
begin
 Size:=((Max(aSize,4)+15) and (not TPasLLMSizeInt(15)))+16;
 result:=TPasLLMMetalBuffer.Create(PasLLMMetalNewBuffer(fDevice,Size,PasLLMMetalStorageShared),Size);
end;

function TPasLLMMetalContext.TryAllocateBuffer(const aSize:TPasLLMSizeInt;const aUsage:TPasLLMGPUBufferUsage):TPasLLMGPUBuffer;
begin
 try
  result:=inherited TryAllocateBuffer(aSize,aUsage);
 except
  on E:EPasLLMMetalBufferAllocation do begin
   result:=nil;
  end;
 end;
end;

// Create a Metal buffer for the supplied weight data.
function TPasLLMMetalContext.CreateWeightBuffer(const aData:Pointer;const aSize:TPasLLMSizeInt):TPasLLMGPUBuffer;
var Handle:Pointer;
begin

 // The model owns the pages until ReleaseWeights. Never extend the view past its last byte.
 if (aSize>0) and (((TPasLLMNativeUInt(aData) or TPasLLMNativeUInt(aSize)) and $3fff)=0) then begin

  Handle:=PasLLMMetalNewBufferNoCopy(fDevice,aData,aSize,PasLLMMetalStorageShared,nil);

  if assigned(Handle) then begin
   result:=TPasLLMMetalBuffer.Create(Handle,aSize);
   exit;
  end;

 end;

 result:=inherited CreateWeightBuffer(aData,aSize);

end;

procedure TPasLLMMetalContext.WriteBuffer(const aBuffer:TPasLLMGPUBuffer;const aOffset:TPasLLMSizeInt;const aData:Pointer;const aSize:TPasLLMSizeInt);
begin
 if aSize>0 then begin
  Move(aData^,TPasLLMMetalBuffer(aBuffer).Address(aOffset,aSize)^,aSize);
 end;
end;

procedure TPasLLMMetalContext.ReadBuffer(const aBuffer:TPasLLMGPUBuffer;const aOffset:TPasLLMSizeInt;const aData:Pointer;const aSize:TPasLLMSizeInt);
begin
 if aSize>0 then begin
  Move(TPasLLMMetalBuffer(aBuffer).Address(aOffset,aSize)^,aData^,aSize);
 end;
end;

procedure TPasLLMMetalContext.WriteArena(const aBuffer:TPasLLMGPUBuffer;const aData:Pointer;const aSize:TPasLLMSizeInt);
begin
 WriteBuffer(aBuffer,0,aData,aSize);
end;

function TPasLLMMetalContext.CreateKernel(const aName:TPasLLMUTF8String;const aSpecNames:array of TPasLLMUTF8String;const aSpecValues:array of TPasLLMUInt32):TPasLLMGPUKernel;
begin
 result:=TPasLLMMetalKernel.Create(self,aName,aSpecNames,aSpecValues);
end;

procedure TPasLLMMetalContext.WaitIdle;
begin
 // Submit waits for completion while the context lock is held.
end;

{ TPasLLMBackendMetal }

constructor TPasLLMBackendMetal.Create(const aContext:TPasLLMMetalContext;const aOwner:TObject);
begin
 inherited Create(aContext,aOwner);
 Name:='Metal';
end;

destructor TPasLLMBackendMetal.Destroy;
begin
 ReleaseCommands;
 inherited Destroy;
end;

procedure TPasLLMBackendMetal.EndEncoders;
begin
 if assigned(fCompute) then begin
  PasLLMMetalEndEncoding(fCompute);
  fCompute:=nil;
 end;
 if assigned(fBlit) then begin
  PasLLMMetalEndEncoding(fBlit);
  fBlit:=nil;
 end;
end;

procedure TPasLLMBackendMetal.ReleaseCommands;
begin
 EndEncoders;
 fCommand:=nil;
 PasLLMMetalRelease(fPool);
 fPool:=nil;
end;

procedure TPasLLMBackendMetal.BeginCommands;
begin
 fPool:=PasLLMMetalNewPool;
 fCommand:=PasLLMMetalCommandBuffer(TPasLLMMetalContext(GPUContext).fQueue);
 if not assigned(fCommand) then begin
  raise EPasLLMBackendMetal.Create('Metal could not create a command buffer');
 end;
end;

procedure TPasLLMBackendMetal.Barrier;
begin
 if assigned(fCompute) then begin
  PasLLMMetalBarrier(fCompute,PasLLMMetalScopeBuffers);
 end;
end;

procedure TPasLLMBackendMetal.Submit;
begin
 EndEncoders;
 PasLLMMetalCommit(fCommand);
 PasLLMMetalWait(fCommand);
 if PasLLMMetalStatus(fCommand)<>PasLLMMetalStatusCompleted then begin
  raise EPasLLMBackendMetal.Create('Metal command failed: '+PasLLMMetalErrorText(PasLLMMetalError(fCommand)));
 end;
end;

procedure TPasLLMBackendMetal.CopyBuffer(const aSource,aDestination:TPasLLMGPUBuffer;const aSourceOffset,aDestinationOffset,aSize:TPasLLMSizeInt);
begin
 if not assigned(fBlit) then begin
  EndEncoders;
  fBlit:=PasLLMMetalBlitEncoder(fCommand);
  if not assigned(fBlit) then begin
   raise EPasLLMBackendMetal.Create('Metal could not create a blit encoder');
  end;
 end;
 PasLLMMetalCopyBuffer(fBlit,TPasLLMMetalBuffer(aSource).fHandle,aSourceOffset,TPasLLMMetalBuffer(aDestination).fHandle,aDestinationOffset,aSize);
end;

procedure TPasLLMBackendMetal.RecordDispatch(const aKernel:TPasLLMGPUKernel;const aBuffers:array of TPasLLMGPUBuffer;const aData:TPasLLMGPUPushConstantData;const aGroupsX,aGroupsY,aGroupsZ:TPasLLMUInt32);
begin
 if not assigned(fCompute) then begin
  EndEncoders;
  fCompute:=PasLLMMetalComputeEncoder(fCommand);
  if not assigned(fCompute) then begin
   raise EPasLLMBackendMetal.Create('Metal could not create a compute encoder');
  end;
 end;
 TPasLLMMetalKernel(aKernel).EncodeDispatch(fCompute,aBuffers,aData,aGroupsX,aGroupsY,aGroupsZ);
end;

procedure TPasLLMBackendMetal.Compute(const aTensor:TPasLLMGraphTensor);
begin
 try
  inherited Compute(aTensor);
 finally
  ReleaseCommands;
 end;
end;

procedure TPasLLMBackendMetal.ExecuteGraph(const aGraph:TPasLLMGraph);
begin
 try
  inherited ExecuteGraph(aGraph);
 finally
  ReleaseCommands;
 end;
end;
{$endif}

end.
