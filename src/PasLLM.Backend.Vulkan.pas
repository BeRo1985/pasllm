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
unit PasLLM.Backend.Vulkan;
{$i PasLLM.inc}

interface

uses SysUtils,
     Classes,
     Math,
     PasLLM.Collections,
     PasMP,
     Vulkan,
     PasLLM.Types,
     PasLLM.Tensor,
     PasLLM.Graph,
     PasLLM.Backend,
     PasLLM.Backend.GPU,
     PasLLM.Vulkan.MemoryManager,
     PasLLM.Vulkan.Framework,
     GUSL.ShaderLanguage.Types,
     GUSL.ShaderLanguage;

// Vulkan dispatch uses the common GPU push constant limit.
const PasLLMVulkanMaximumPushConstantWords=PasLLMGPUMaximumPushConstantWords;

type EPasLLMBackendVulkan=EPasLLMBackendGPU;

     TPasLLMVulkanPushConstantData=TPasLLMGPUPushConstantData;

     TPasLLMVulkanBuffers=array of TPasLLMVulkanBuffer;

     TPasLLMVulkanContext=class;

     { TPasLLMVulkanKernel }

     // A kernel of PasLLM.Kernels compiled with one specialization: its pipeline and the layout of its push constants
     TPasLLMVulkanKernel=class(TPasLLMGPUKernel)
      private
       fContext:TPasLLMVulkanContext; // Context the kernel belongs to
       fShaderModule:TPasLLMVulkanShaderModule;
       fDescriptorSetLayout:TPasLLMVulkanDescriptorSetLayout;
       fPipelineLayout:TPasLLMVulkanPipelineLayout;
       fStage:TPasLLMVulkanPipelineShaderStage;
       fPipeline:TPasLLMVulkanComputePipeline;
      public
       constructor Create(const aContext:TPasLLMVulkanContext;const aName:TPasLLMUTF8String;const aSpecNames:array of TPasLLMUTF8String;const aSpecValues:array of TPasLLMUInt32); reintroduce;
       destructor Destroy; override;
       // Binds the pipeline and the buffers, pushes the constants and dispatches the groups
       procedure RecordDispatch(const aCommandBuffer:TPasLLMVulkanCommandBuffer;const aBuffers:array of TPasLLMVulkanBuffer;const aData:TPasLLMVulkanPushConstantData;const aGroupsX,aGroupsY,aGroupsZ:TPasLLMUInt32);
     end;

     TPasLLMVulkanPointers=array of Pointer;

     { TPasLLMVulkanContextWeight }

     // Device copy of model data the backends read but never write
     TPasLLMVulkanContextWeight=record
      Data:Pointer; // Host memory, for a list of experts that of the first one
      Size:TPasLLMSizeInt; // Bytes of the device copy
      Buffer:TPasLLMVulkanBuffer; // Device copy
      Owner:TObject; // Model the data belongs to
      Experts:TPasLLMVulkanPointers; // Host memory of each expert of a list, nil for plain data
     end;

     TPasLLMVulkanContextWeights=array of TPasLLMVulkanContextWeight;

     TPasLLMVulkanContextWeightIndices=TPasLLMHashMap<Pointer,TPasLLMInt32>;

     TPasLLMVulkanContextKernels=TPasLLMStringHashMap<TPasLLMVulkanKernel>;

     { TPasLLMVulkanContext }

     // The Vulkan device and queue shared by the inference instances of one PasLLM instance
     TPasLLMVulkanContext=class(TPasLLMGPUContext)
      private
       fInstance:TPasLLMVulkanInstance;
       fPhysicalDevice:TPasLLMVulkanPhysicalDevice;
       fDevice:TPasLLMVulkanDevice;
       fCommandPool:TPasLLMVulkanCommandPool;
       fTransferCommandBuffer:TPasLLMVulkanCommandBuffer; // Uploads and downloads
       fTransferFence:TPasLLMVulkanFence;
       fStaging:array[TPasLLMVulkanBufferMemoryUsage.Upload..TPasLLMVulkanBufferMemoryUsage.ReadBack] of TPasLLMVulkanBuffer;
       fPipelineCache:TPasLLMVulkanPipelineCache;
       function GetTables:TPasLLMVulkanBuffer;
       procedure OnValidationMessage(const aMessageSeverity:TVkDebugUtilsMessageSeverityFlagsEXT;
                                     const aMessageTypes:TVkDebugUtilsMessageTypeFlagsEXT;
                                     const aMessageIDName:TPasLLMRawByteString;
                                     const aMessage:TPasLLMRawByteString);
       function GetCountValidationMessages:TPasLLMInt32;
       function StagingBuffer(const aBuffer:TPasLLMVulkanBuffer;const aSize:TPasLLMSizeInt;const aUsage:TPasLLMVulkanBufferMemoryUsage):TPasLLMVulkanBuffer;
      protected
       function AvailableDeviceMemoryBytes:TPasLLMUInt64; override;
       function AllocateBuffer(const aSize:TPasLLMSizeInt;const aUsage:TPasLLMGPUBufferUsage):TPasLLMGPUBuffer; override;
       function TryAllocateBuffer(const aSize:TPasLLMSizeInt;const aUsage:TPasLLMGPUBufferUsage):TPasLLMGPUBuffer; override;
       procedure WriteBuffer(const aBuffer:TPasLLMGPUBuffer;const aOffset:TPasLLMSizeInt;const aData:Pointer;const aSize:TPasLLMSizeInt); override;
       procedure ReadBuffer(const aBuffer:TPasLLMGPUBuffer;const aOffset:TPasLLMSizeInt;const aData:Pointer;const aSize:TPasLLMSizeInt); override;
       procedure WriteArena(const aBuffer:TPasLLMGPUBuffer;const aData:Pointer;const aSize:TPasLLMSizeInt); override;
       function CreateKernel(const aName:TPasLLMUTF8String;const aSpecNames:array of TPasLLMUTF8String;const aSpecValues:array of TPasLLMUInt32):TPasLLMGPUKernel; override;
       procedure WaitIdle; override;
      public
       // aDevice selects the device by index or by a part of its name, empty for the best one
       constructor Create(const aDevice:TPasLLMUTF8String='';const aValidation:Boolean=false); reintroduce;
       destructor Destroy; override;
       function CreateBuffer(const aSize:TPasLLMSizeInt;const aMemoryUsage:TPasLLMVulkanBufferMemoryUsage):TPasLLMVulkanBuffer;
       procedure Upload(const aBuffer:TPasLLMVulkanBuffer;const aOffset:TPasLLMSizeInt;const aData:Pointer;const aSize:TPasLLMSizeInt);
       procedure Download(const aBuffer:TPasLLMVulkanBuffer;const aOffset:TPasLLMSizeInt;const aData:Pointer;const aSize:TPasLLMSizeInt);
       // The kernel of a name with spec constants set by name, compiled on first use
       function Kernel(const aName:TPasLLMUTF8String;const aSpecNames:array of TPasLLMUTF8String;const aSpecValues:array of TPasLLMUInt32):TPasLLMVulkanKernel;
       // The device copy of read-only model data, uploaded on first use
       function WeightBuffer(const aData:Pointer;const aSize:TPasLLMSizeInt;const aOwner:TObject):TPasLLMVulkanBuffer;
       // The experts of a list one after the other in one device buffer, aExpertSize bytes each, uploaded on first use
       function ExpertBuffer(const aExperts:TPasLLMTensors;const aExpertSize:TPasLLMSizeInt;const aOwner:TObject):TPasLLMVulkanBuffer;
      public
       property Instance:TPasLLMVulkanInstance read fInstance;
       property PhysicalDevice:TPasLLMVulkanPhysicalDevice read fPhysicalDevice;
       property Device:TPasLLMVulkanDevice read fDevice;
       property CommandPool:TPasLLMVulkanCommandPool read fCommandPool;
       property Tables:TPasLLMVulkanBuffer read GetTables;
       // Warnings and errors of the validation layer so far, written to the error output as they come
       property CountValidationMessages:TPasLLMInt32 read GetCountValidationMessages;
     end;

     { TPasLLMVulkanLocation }

     // Where the data of a tensor lies on the device
     TPasLLMVulkanLocation=record
      Buffer:TPasLLMVulkanBuffer;
      Offset:TPasLLMSizeInt; // Bytes from the start of the buffer
     end;

     { TPasLLMVulkanMirror }

     // Device copy of host memory of the caller: a key or value cache, a vector of a model, a bound result
     TPasLLMVulkanMirror=record
      Data:Pointer;
      Size:TPasLLMSizeInt;
      Buffer:TPasLLMVulkanBuffer;
     end;

     TPasLLMVulkanMirrors=array of TPasLLMVulkanMirror;

     TPasLLMVulkanMirrorIndices=TPasLLMHashMap<Pointer,TPasLLMInt32>;

     TPasLLMVulkanArenaOffsets=TPasLLMStringHashMap<TPasLLMSizeInt>;

     TPasLLMVulkanNodeArenaOffsets=array of TPasLLMSizeInt;

     // Records and submits Vulkan dispatches for the graph executor.
     { TPasLLMBackendVulkan }
     TPasLLMBackendVulkan=class(TPasLLMBackendGPU)
      private
       fVulkanContext:TPasLLMVulkanContext;
       fCommandBuffer:TPasLLMVulkanCommandBuffer; // Commands of an execution
       fFence:TPasLLMVulkanFence;
      protected
       procedure BeginCommands; override;
       procedure Barrier; override;
       procedure Submit; override;
       procedure CopyBuffer(const aSource,aDestination:TPasLLMGPUBuffer;const aSourceOffset,aDestinationOffset,aSize:TPasLLMSizeInt); override;
       procedure RecordDispatch(const aKernel:TPasLLMGPUKernel;const aBuffers:array of TPasLLMGPUBuffer;const aData:TPasLLMGPUPushConstantData;const aGroupsX,aGroupsY,aGroupsZ:TPasLLMUInt32); override;
      public
       constructor Create(const aContext:TPasLLMVulkanContext;const aOwner:TObject); reintroduce;
       destructor Destroy; override;
       property Context:TPasLLMVulkanContext read fVulkanContext;
     end;

implementation

uses PasLLM.Kernels;

// Buffer usage flags required for compute and transfers.
const StorageUsage=TVkBufferUsageFlags(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) or
                   TVkBufferUsageFlags(VK_BUFFER_USAGE_TRANSFER_SRC_BIT) or
                   TVkBufferUsageFlags(VK_BUFFER_USAGE_TRANSFER_DST_BIT);

function VulkanBuffer(const aBuffer:TPasLLMGPUBuffer):TPasLLMVulkanBuffer;
begin
 result:=TPasLLMVulkanBuffer(aBuffer.Resource);
end;

{ TPasLLMVulkanKernel }

// Compile the named shader and prepare its Vulkan compute pipeline.
constructor TPasLLMVulkanKernel.Create(const aContext:TPasLLMVulkanContext;const aName:TPasLLMUTF8String;const aSpecNames:array of TPasLLMUTF8String;const aSpecValues:array of TPasLLMUInt32);
var Source:TPasLLMUTF8String;
    Index,SpecIndex:TPasLLMInt32;
    Reflection:TGUSLReflection;
    Compiler:TGUSLCompiler;
    Cache:TPasLLMVulkanPipelineCache;
begin

 inherited Create(aName);
 fContext:=aContext;
 fShaderModule:=nil;
 fDescriptorSetLayout:=nil;
 fPipelineLayout:=nil;
 fStage:=nil;
 fPipeline:=nil;

 if not PasLLMKernelSource(aName,Source) then begin
  raise EPasLLMBackendVulkan.Create(('Unknown kernel "'+aName)+'"');
 end;

 Compiler:=fContext.KernelCompiler(aName,Source,TGUSLTarget.SPIRV,EPasLLMBackendVulkan);
 Reflection:=Compiler.Reflection;
 SetLayout(Reflection);

 fShaderModule:=TPasLLMVulkanShaderModule.Create(fContext.fDevice,Compiler.Words);
 fDescriptorSetLayout:=TPasLLMVulkanDescriptorSetLayout.Create(fContext.fDevice,TVkDescriptorSetLayoutCreateFlags(VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT));

 for Index:=0 to fCountBindings-1 do begin
  fDescriptorSetLayout.AddBinding(Reflection.Bindings[Index].Binding,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,TVkShaderStageFlags(VK_SHADER_STAGE_COMPUTE_BIT));
 end;

 fDescriptorSetLayout.Initialize;
 fPipelineLayout:=TPasLLMVulkanPipelineLayout.Create(fContext.fDevice);
 fPipelineLayout.AddDescriptorSetLayout(fDescriptorSetLayout);

 if fPushConstantSize>0 then begin
  fPipelineLayout.AddPushConstantRange(TVkShaderStageFlags(VK_SHADER_STAGE_COMPUTE_BIT),0,fPushConstantSize);
 end;

 fPipelineLayout.Initialize;
 fStage:=TPasLLMVulkanPipelineShaderStage.Create(VK_SHADER_STAGE_COMPUTE_BIT,fShaderModule,TPasLLMRawByteString(Reflection.EntryPoint));

 if aName='matmulcoop' then begin
  fStage.Flags:=TVkPipelineShaderStageCreateFlags(VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT);
 end;

 // Resolve caller-supplied specialization names against shader reflection.
 for Index:=0 to Min(length(aSpecNames),length(aSpecValues))-1 do begin

  SpecIndex:=Reflection.IndexOfSpecConstant(aSpecNames[Index]);

  if SpecIndex<0 then begin
   raise EPasLLMBackendVulkan.Create(((('Kernel "'+aName)+'" has no spec constant "')+aSpecNames[Index])+'"');
  end;

  fStage.AddSpecializationConstantUInt32(Reflection.SpecConstants[SpecIndex].ID,aSpecValues[Index]);

 end;

 // Short kernels may be built while the recording thread uses its externally synchronized Vulkan pipeline cache.
 Cache:=fContext.fPipelineCache;
 if (aName='ggufmatrix') or ((aName='ggufvector') and (length(aSpecNames)>0) and (aSpecNames[0]='shortPositions')) then begin
  Cache:=nil;
 end;
 fPipeline:=TPasLLMVulkanComputePipeline.Create(fContext.fDevice,Cache,0,fStage,fPipelineLayout);

end;

destructor TPasLLMVulkanKernel.Destroy;
begin
 FreeAndNil(fPipeline);
 FreeAndNil(fStage);
 FreeAndNil(fPipelineLayout);
 FreeAndNil(fDescriptorSetLayout);
 FreeAndNil(fShaderModule);
 inherited Destroy;
end;

// Bind the compute resources and record the dispatch.
procedure TPasLLMVulkanKernel.RecordDispatch(const aCommandBuffer:TPasLLMVulkanCommandBuffer;const aBuffers:array of TPasLLMVulkanBuffer;const aData:TPasLLMVulkanPushConstantData;const aGroupsX,aGroupsY,aGroupsZ:TPasLLMUInt32);
begin

 if length(aBuffers)<>fCountBindings then begin
  raise EPasLLMBackendVulkan.Create(((('Kernel "'+fName)+'" needs ')+IntToStr(fCountBindings))+' buffers');
 end;

 aCommandBuffer.CmdBindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE,fPipeline.Handle);
 aCommandBuffer.MetaCmdPushStorageBuffers(fPipelineLayout,0,aBuffers);

 if fPushConstantSize>0 then begin
  aCommandBuffer.CmdPushConstants(fPipelineLayout.Handle,TVkShaderStageFlags(VK_SHADER_STAGE_COMPUTE_BIT),0,fPushConstantSize,@aData[0]);
 end;

 aCommandBuffer.CmdDispatch(aGroupsX,aGroupsY,aGroupsZ);

end;

{ TPasLLMVulkanContext }

// Select the compute device and prepare transfers, pipelines and synchronization.
constructor TPasLLMVulkanContext.Create(const aDevice:TPasLLMUTF8String;const aValidation:Boolean);
var Index:TPasLLMInt32;
    Width,GroupLimit:TPasLLMUInt32;
    Matrix:PVkCooperativeMatrixPropertiesKHR;
begin

 inherited Create;
 fInstance:=nil;
 fPhysicalDevice:=nil;
 fDevice:=nil;
 fCommandPool:=nil;
 fTransferCommandBuffer:=nil;
 fTransferFence:=nil;
 fPipelineCache:=nil;

 if not LoadVulkanLibrary then begin
  raise EPasLLMBackendVulkan.Create('No Vulkan library');
 end;

 fInstance:=TPasLLMVulkanInstance.Create('PasLLM',1,'PasLLM',1,0,aValidation);

 if aValidation then begin
  fInstance.OnInstanceDebugUtilsMessengerCallback:=OnValidationMessage;
 end;

 fInstance.Initialize;

 if ((length(aDevice)>0) and (aDevice[1]>='0')) and (aDevice[1]<='9') then begin
  fPhysicalDevice:=fInstance.FindPhysicalDevice(StrToIntDef(String(aDevice),-1),'');
 end else begin
  fPhysicalDevice:=fInstance.FindPhysicalDevice(-1,TPasLLMRawByteString(aDevice));
 end;

 // Create the compute device after checking that selection succeeded.
 if not assigned(fPhysicalDevice) then begin
  raise EPasLLMBackendVulkan.Create('No usable Vulkan device');
 end;

 fDevice:=TPasLLMVulkanDevice.Create(fInstance,fPhysicalDevice);
 fDeviceMemoryBytes:=fPhysicalDevice.DeviceLocalMemorySize;
 fDevice.Initialize;

 if not ((TPasLLMVulkanFeature.StorageBuffer8BitAccess in fDevice.EnabledFeatures) and
         (TPasLLMVulkanFeature.StorageBuffer16BitAccess in fDevice.EnabledFeatures)) then begin
  raise EPasLLMBackendVulkan.Create('The Vulkan device has no 8-bit and 16-bit storage buffer access');
 end;

 if fDevice.PushDescriptorSupport=TPasLLMVulkanPushDescriptorSupport.None then begin
  raise EPasLLMBackendVulkan.Create('The Vulkan device has no push descriptors');
 end;

 fCapabilities:=[TGUSLCapability.StorageBuffer8Bit,TGUSLCapability.StorageBuffer16Bit];

 // Use one physical subgroup per output row when the compute stage supports arithmetic reductions
 Width:=32;
 fMaximumStorageBufferRange:=fPhysicalDevice.Properties.limits.maxStorageBufferRange;
 GroupLimit:=Min(fPhysicalDevice.Properties.limits.maxComputeWorkGroupInvocations,fPhysicalDevice.Properties.limits.maxComputeWorkGroupSize[0]);
 fNormGroupSize:=128;

 if GroupLimit>=256 then begin
  fNormGroupSize:=256;
 end;

 // Check the compute-stage subgroup capabilities.
 if (((((fPhysicalDevice.SubgroupSupportedStages and TVkShaderStageFlags(VK_SHADER_STAGE_COMPUTE_BIT))<>0) and
    ((fPhysicalDevice.SubgroupSupportedOperations and TVkSubgroupFeatureFlags(VK_SUBGROUP_FEATURE_BASIC_BIT))<>0)) and
    ((fPhysicalDevice.SubgroupSupportedOperations and TVkSubgroupFeatureFlags(VK_SUBGROUP_FEATURE_ARITHMETIC_BIT))<>0)) and
    (fPhysicalDevice.SubgroupSize>0)) and (fPhysicalDevice.SubgroupSize<=GroupLimit) then begin
  Include(fCapabilities,TGUSLCapability.SubgroupBasic);
  Include(fCapabilities,TGUSLCapability.SubgroupArithmetic);
  Width:=fPhysicalDevice.SubgroupSize;

  if (Width=32) and ((fPhysicalDevice.SubgroupSupportedOperations and TVkSubgroupFeatureFlags(VK_SUBGROUP_FEATURE_SHUFFLE_BIT))<>0) then begin
   Include(fCapabilities,TGUSLCapability.SubgroupShuffle);
  end;
 end;

 fMatMulRowsPerGroup:=Min(8,GroupLimit div Width);
 fMatMulGroupSize:=Width*fMatMulRowsPerGroup;
 fAttentionGroupSize:=128;

 if (GroupLimit>=256) and (Width>=32) then begin
  fAttentionGroupSize:=256;
 end;

 // Enable the integer dot product path when exposed by this device.
 if TPasLLMVulkanFeature.ShaderIntegerDotProduct in fDevice.EnabledFeatures then begin
  Include(fCapabilities,TGUSLCapability.IntegerDotProduct);
 end;

 // Match the exact nonsaturating signed tile used by the batched product
 if ((((TGUSLCapability.SubgroupShuffle in fCapabilities) and
    (TPasLLMVulkanFeature.ComputeFullSubgroups in fDevice.EnabledFeatures)) and
    (TPasLLMVulkanFeature.CooperativeMatrix in fDevice.EnabledFeatures)) and
    (TPasLLMVulkanFeature.VulkanMemoryModel in fDevice.EnabledFeatures)) and
    (TPasLLMVulkanFeature.ShaderInt8 in fDevice.EnabledFeatures) then begin
  for Index:=0 to length(fPhysicalDevice.CooperativeMatrixProperties)-1 do begin

   Matrix:=@fPhysicalDevice.CooperativeMatrixProperties[Index];

   if ((((((((Matrix^.scope=VK_SCOPE_SUBGROUP_KHR) and (Matrix^.MSize=16)) and (Matrix^.NSize=16)) and (Matrix^.KSize=32)) and
      (Matrix^.AType=VK_COMPONENT_TYPE_SINT8_KHR)) and (Matrix^.BType=VK_COMPONENT_TYPE_SINT8_KHR)) and
      (Matrix^.CType=VK_COMPONENT_TYPE_SINT32_KHR)) and (Matrix^.ResultType=VK_COMPONENT_TYPE_SINT32_KHR)) and
      (Matrix^.saturatingAccumulation=VK_FALSE) then begin
    Include(fCapabilities,TGUSLCapability.Int8);
    Include(fCapabilities,TGUSLCapability.CooperativeMatrix);
    break;
   end;

  end;
 end;

 fCommandPool:=TPasLLMVulkanCommandPool.Create(fDevice,fDevice.ComputeQueueFamilyIndex);
 fTransferCommandBuffer:=TPasLLMVulkanCommandBuffer.Create(fCommandPool);
 fTransferFence:=TPasLLMVulkanFence.Create(fDevice);
 fPipelineCache:=TPasLLMVulkanPipelineCache.Create(fDevice);
 InitializeTables;

end;

// Wait for outstanding device work before releasing the pipeline cache and transfer resources.
destructor TPasLLMVulkanContext.Destroy;
begin

 if assigned(fDevice) then begin
  fDevice.WaitIdle;
 end;

 ClearResources;
 FreeAndNil(fPipelineCache);
 FreeAndNil(fStaging[TPasLLMVulkanBufferMemoryUsage.Upload]);
 FreeAndNil(fStaging[TPasLLMVulkanBufferMemoryUsage.ReadBack]);
 FreeAndNil(fTransferFence);
 FreeAndNil(fTransferCommandBuffer);
 FreeAndNil(fCommandPool);
 FreeAndNil(fDevice);
 FreeAndNil(fInstance);
 inherited Destroy;

end;

procedure TPasLLMVulkanContext.OnValidationMessage(const aMessageSeverity:TVkDebugUtilsMessageSeverityFlagsEXT;
                                                   const aMessageTypes:TVkDebugUtilsMessageTypeFlagsEXT;
                                                   const aMessageIDName:TPasLLMRawByteString;
                                                   const aMessage:TPasLLMRawByteString);
begin
 if (aMessageSeverity and (TVkDebugUtilsMessageSeverityFlagsEXT(VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) or
                           TVkDebugUtilsMessageSeverityFlagsEXT(VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)))<>0 then begin
  writeln(ErrOutput,'Vulkan validation [',aMessageIDName,'] ',aMessage);
 end;
end;

function TPasLLMVulkanContext.GetCountValidationMessages:TPasLLMInt32;
begin
 result:=fInstance.CountDebugUtilsMessages;
end;

// A library module of the kernels: import rows finds lib/rows
function TPasLLMVulkanContext.GetTables:TPasLLMVulkanBuffer;
begin
 result:=VulkanBuffer(LookupTables);
end;

procedure TPasLLMVulkanContext.WaitIdle;
begin
 fDevice.WaitIdle;
end;

function TPasLLMVulkanContext.AllocateBuffer(const aSize:TPasLLMSizeInt;const aUsage:TPasLLMGPUBufferUsage):TPasLLMGPUBuffer;
var Buffer:TPasLLMVulkanBuffer;
begin
 case aUsage of
  TPasLLMGPUBufferUsage.Upload:begin
   Buffer:=CreateBuffer(aSize,TPasLLMVulkanBufferMemoryUsage.Upload);
  end;
  TPasLLMGPUBufferUsage.ReadBack:begin
   Buffer:=CreateBuffer(aSize,TPasLLMVulkanBufferMemoryUsage.ReadBack);
  end;
  else begin
   Buffer:=CreateBuffer(aSize,TPasLLMVulkanBufferMemoryUsage.DeviceLocal);
  end;
 end;
 result:=TPasLLMGPUBuffer.Create(Buffer,Buffer.Size);
end;

// Allocate device storage and report whether the requested buffer fits.
function TPasLLMVulkanContext.AvailableDeviceMemoryBytes:TPasLLMUInt64;
var Properties:TVkPhysicalDeviceMemoryProperties2;
    Budget:TVkPhysicalDeviceMemoryBudgetPropertiesEXT;
    Index:TPasLLMInt32;
begin

 if (fPhysicalDevice.APIVersion<VK_API_VERSION_1_1) or
    (not fPhysicalDevice.HasExtension(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) then begin
  result:=inherited AvailableDeviceMemoryBytes;
  exit;
 end;

 // Use the largest available device-local heap for a single weight allocation.
 Properties:=Default(TVkPhysicalDeviceMemoryProperties2);
 Budget:=Default(TVkPhysicalDeviceMemoryBudgetPropertiesEXT);
 Properties.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
 Budget.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
 Properties.pNext:=@Budget;
 fInstance.Commands.GetPhysicalDeviceMemoryProperties2(fPhysicalDevice.Handle,@Properties);

 result:=0;
 for Index:=0 to TPasLLMInt32(Properties.memoryProperties.memoryHeapCount)-1 do begin
  if ((Properties.memoryProperties.memoryHeaps[Index].flags and TVkMemoryHeapFlags(VK_MEMORY_HEAP_DEVICE_LOCAL_BIT))<>0) and
     (Budget.heapBudget[Index]>Budget.heapUsage[Index]) then begin
   result:=max(result,Budget.heapBudget[Index]-Budget.heapUsage[Index]);
  end;
 end;

end;

function TPasLLMVulkanContext.TryAllocateBuffer(const aSize:TPasLLMSizeInt;const aUsage:TPasLLMGPUBufferUsage):TPasLLMGPUBuffer;
begin

 try
  result:=inherited TryAllocateBuffer(aSize,aUsage);
 except
  on E:EPasLLMVulkanMemoryAllocation do begin
   result:=nil;
  end;

  on E:EPasLLMVulkanResult do begin
   case E.ResultCode of
    VK_ERROR_OUT_OF_HOST_MEMORY,VK_ERROR_OUT_OF_DEVICE_MEMORY,VK_ERROR_OUT_OF_POOL_MEMORY,VK_ERROR_FRAGMENTED_POOL:begin
     result:=nil;
    end;
    else begin
     raise;
    end;
   end;
  end;
 end;

end;

procedure TPasLLMVulkanContext.WriteBuffer(const aBuffer:TPasLLMGPUBuffer;const aOffset:TPasLLMSizeInt;const aData:Pointer;const aSize:TPasLLMSizeInt);
begin
 Upload(VulkanBuffer(aBuffer),aOffset,aData,aSize);
end;

procedure TPasLLMVulkanContext.ReadBuffer(const aBuffer:TPasLLMGPUBuffer;const aOffset:TPasLLMSizeInt;const aData:Pointer;const aSize:TPasLLMSizeInt);
begin
 Download(VulkanBuffer(aBuffer),aOffset,aData,aSize);
end;

procedure TPasLLMVulkanContext.WriteArena(const aBuffer:TPasLLMGPUBuffer;const aData:Pointer;const aSize:TPasLLMSizeInt);
begin
 VulkanBuffer(aBuffer).UpdateData(aData^,0,aSize,true);
end;

function TPasLLMVulkanContext.CreateKernel(const aName:TPasLLMUTF8String;const aSpecNames:array of TPasLLMUTF8String;const aSpecValues:array of TPasLLMUInt32):TPasLLMGPUKernel;
begin
 result:=TPasLLMVulkanKernel.Create(self,aName,aSpecNames,aSpecValues);
end;

// Create a Vulkan buffer with memory suitable for its intended use.
function TPasLLMVulkanContext.CreateBuffer(const aSize:TPasLLMSizeInt;const aMemoryUsage:TPasLLMVulkanBufferMemoryUsage):TPasLLMVulkanBuffer;
var Size:TPasLLMSizeInt;
begin
 // Whole words and some room, the kernels read 16-bit and 32-bit views of byte data
 Size:=((Max(aSize,4)+15) and (not TPasLLMSizeInt(15)))+16;
 if Size>=(TPasLLMSizeInt(256) shl 20) then begin
  result:=TPasLLMVulkanBuffer.Create(fDevice,Size,StorageUsage,aMemoryUsage,[TPasLLMVulkanBufferFlag.PreferDedicatedAllocation]);
 end else begin
  result:=TPasLLMVulkanBuffer.Create(fDevice,Size,StorageUsage,aMemoryUsage);
 end;
end;

// Transfers on this context share the command buffer, fence and bounded host-visible scratch space
function TPasLLMVulkanContext.StagingBuffer(const aBuffer:TPasLLMVulkanBuffer;const aSize:TPasLLMSizeInt;const aUsage:TPasLLMVulkanBufferMemoryUsage):TPasLLMVulkanBuffer;
var Size:TVkDeviceSize;
begin

 if (aBuffer.MemoryPropertyFlags and TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))<>0 then begin
  result:=nil;
  exit;
 end;

 // Size the reusable staging allocation for this transfer.
 Size:=Min(fDevice.StagingBufferSize,Max(TVkDeviceSize(65536),TVkDeviceSize(aSize)));
 result:=fStaging[aUsage];

 if (not assigned(result)) or (result.Size<Size) then begin
  FreeAndNil(fStaging[aUsage]);
  result:=TPasLLMVulkanBuffer.Create(fDevice,Size,TVkBufferUsageFlags(VK_BUFFER_USAGE_TRANSFER_SRC_BIT) or TVkBufferUsageFlags(VK_BUFFER_USAGE_TRANSFER_DST_BIT),
                                     aUsage,[TPasLLMVulkanBufferFlag.OwnSingleMemoryChunk]);
  fStaging[aUsage]:=result;
 end;

end;

procedure TPasLLMVulkanContext.Upload(const aBuffer:TPasLLMVulkanBuffer;const aOffset:TPasLLMSizeInt;const aData:Pointer;const aSize:TPasLLMSizeInt);
begin
 if aSize>0 then begin
  aBuffer.UploadData(fDevice.ComputeQueue,fTransferCommandBuffer,fTransferFence,aData^,aOffset,aSize,TPasLLMVulkanBufferUseTemporaryStagingBufferMode.Automatic,
                     StagingBuffer(aBuffer,aSize,TPasLLMVulkanBufferMemoryUsage.Upload));
 end;
end;

procedure TPasLLMVulkanContext.Download(const aBuffer:TPasLLMVulkanBuffer;const aOffset:TPasLLMSizeInt;const aData:Pointer;const aSize:TPasLLMSizeInt);
begin
 if aSize>0 then begin
  aBuffer.DownloadData(fDevice.ComputeQueue,fTransferCommandBuffer,fTransferFence,aData^,aOffset,aSize,TPasLLMVulkanBufferUseTemporaryStagingBufferMode.Automatic,
                       StagingBuffer(aBuffer,aSize,TPasLLMVulkanBufferMemoryUsage.ReadBack));
 end;
end;

function TPasLLMVulkanContext.Kernel(const aName:TPasLLMUTF8String;const aSpecNames:array of TPasLLMUTF8String;const aSpecValues:array of TPasLLMUInt32):TPasLLMVulkanKernel;
begin
 result:=TPasLLMVulkanKernel(GetKernel(aName,aSpecNames,aSpecValues));
end;

function TPasLLMVulkanContext.WeightBuffer(const aData:Pointer;const aSize:TPasLLMSizeInt;const aOwner:TObject):TPasLLMVulkanBuffer;
begin
 result:=VulkanBuffer(GetWeight(aData,aSize,aOwner));
end;

function TPasLLMVulkanContext.ExpertBuffer(const aExperts:TPasLLMTensors;const aExpertSize:TPasLLMSizeInt;const aOwner:TObject):TPasLLMVulkanBuffer;
begin
 result:=VulkanBuffer(GetExperts(aExperts,aExpertSize,aOwner));
end;

{ TPasLLMBackendVulkan }

constructor TPasLLMBackendVulkan.Create(const aContext:TPasLLMVulkanContext;const aOwner:TObject);
begin
 inherited Create(aContext,aOwner);
 Name:='Vulkan';
 fVulkanContext:=aContext;
 fCommandBuffer:=TPasLLMVulkanCommandBuffer.Create(aContext.CommandPool);
 fFence:=TPasLLMVulkanFence.Create(aContext.Device);
end;

destructor TPasLLMBackendVulkan.Destroy;
begin
 if assigned(fVulkanContext) then begin
  fVulkanContext.WaitIdle;
 end;
 FreeAndNil(fFence);
 FreeAndNil(fCommandBuffer);
 inherited Destroy;
end;

procedure TPasLLMBackendVulkan.BeginCommands;
begin
 fCommandBuffer.Reset;
 fCommandBuffer.BeginRecording(TVkCommandBufferUsageFlags(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT));
end;

procedure TPasLLMBackendVulkan.CopyBuffer(const aSource,aDestination:TPasLLMGPUBuffer;const aSourceOffset,aDestinationOffset,aSize:TPasLLMSizeInt);
var Region:TVkBufferCopy;
begin
 Region.srcOffset:=aSourceOffset;
 Region.dstOffset:=aDestinationOffset;
 Region.size:=aSize;
 fCommandBuffer.CmdCopyBuffer(VulkanBuffer(aSource).Handle,VulkanBuffer(aDestination).Handle,1,@Region);
end;

// Bind the compute resources and record the dispatch.
procedure TPasLLMBackendVulkan.RecordDispatch(const aKernel:TPasLLMGPUKernel;const aBuffers:array of TPasLLMGPUBuffer;const aData:TPasLLMGPUPushConstantData;const aGroupsX,aGroupsY,aGroupsZ:TPasLLMUInt32);
// Maximum number of storage buffers bound by one dispatch.
const MaximumBufferBindings=32;
var Buffers:array[0..MaximumBufferBindings-1] of TPasLLMVulkanBuffer;
    Index:TPasLLMInt32;
begin

 if length(aBuffers)>length(Buffers) then begin
  raise EPasLLMBackendVulkan.Create('Too many Vulkan storage buffer bindings');
 end;

 // Translate the graph buffers into Vulkan bindings.
 Buffers[0]:=nil;

 for Index:=0 to length(aBuffers)-1 do begin
  Buffers[Index]:=VulkanBuffer(aBuffers[Index]);
 end;

 TPasLLMVulkanKernel(aKernel).RecordDispatch(fCommandBuffer,Slice(Buffers,length(aBuffers)),aData,aGroupsX,aGroupsY,aGroupsZ);

end;

// Order compute shader and transfer accesses in the command buffer.
procedure TPasLLMBackendVulkan.Barrier;
begin
 fCommandBuffer.MetaCmdMemoryBarrier(TVkPipelineStageFlags(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) or TVkPipelineStageFlags(VK_PIPELINE_STAGE_TRANSFER_BIT),
                                     TVkPipelineStageFlags(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) or TVkPipelineStageFlags(VK_PIPELINE_STAGE_TRANSFER_BIT),
                                     TVkAccessFlags(VK_ACCESS_SHADER_WRITE_BIT) or TVkAccessFlags(VK_ACCESS_TRANSFER_WRITE_BIT),
                                     ((TVkAccessFlags(VK_ACCESS_SHADER_READ_BIT) or TVkAccessFlags(VK_ACCESS_SHADER_WRITE_BIT)) or
                                     TVkAccessFlags(VK_ACCESS_TRANSFER_READ_BIT)) or TVkAccessFlags(VK_ACCESS_TRANSFER_WRITE_BIT));
end;

procedure TPasLLMBackendVulkan.Submit;
begin
 // Make writes to mapped readback buffers visible to the host after the fence signals.
 fCommandBuffer.MetaCmdMemoryBarrier(TVkPipelineStageFlags(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) or TVkPipelineStageFlags(VK_PIPELINE_STAGE_TRANSFER_BIT),
                                     TVkPipelineStageFlags(VK_PIPELINE_STAGE_HOST_BIT),
                                     TVkAccessFlags(VK_ACCESS_SHADER_WRITE_BIT) or TVkAccessFlags(VK_ACCESS_TRANSFER_WRITE_BIT),
                                     TVkAccessFlags(VK_ACCESS_HOST_READ_BIT));
 fCommandBuffer.EndRecording;
 fCommandBuffer.Execute(fVulkanContext.Device.ComputeQueue,TVkPipelineStageFlags(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT),nil,nil,fFence,true);
end;

end.
