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
unit PasLLM.Vulkan.Framework;
{$i PasLLM.inc}

// The Vulkan framework of the compute backend: instance, physical devices, device with its compute and
// transfer queue, command pools and buffers, fences and semaphores, buffers on the device memory
// manager, shader modules, descriptors, pipeline layouts, compute pipelines, the pipeline cache and
// timestamp queries. No window, no surface, no swapchain, no images.
//
// The classes keep the structure of PasVulkan's framework, reduced to what compute needs, so that fixes
// can be carried over in both directions:
//
//   PasVulkan                                      PasLLM
//   EpvVulkanException                             EPasLLMVulkan (declared in PasLLM.Vulkan.MemoryManager)
//   EpvVulkanResultException                       EPasLLMVulkanResult (likewise)
//   EpvVulkanPipelineCacheException                EPasLLMVulkanPipelineCache
//   TpvVulkanUUID                                  TPasLLMVulkanUUID
//   TpvVulkanAvailableLayer                        TPasLLMVulkanAvailableLayer
//   TpvVulkanAvailableExtension                    TPasLLMVulkanAvailableExtension
//   TpvVulkanInstanceDebugUtilsMessengerCallback   TPasLLMVulkanInstanceDebugUtilsMessengerCallback
//   TpvVulkanInstance                              TPasLLMVulkanInstance
//   TpvVulkanPhysicalDevice                        TPasLLMVulkanPhysicalDevice
//   TpvVulkanPhysicalDeviceList                    TPasLLMVulkanPhysicalDeviceList
//   TpvVulkanDeviceQueueCreateInfo                 TPasLLMVulkanDeviceQueueCreateInfo
//   TpvVulkanDevice                                TPasLLMVulkanDevice
//   TpvVulkanQueue                                 TPasLLMVulkanQueue
//   TpvVulkanCommandPool                           TPasLLMVulkanCommandPool
//   TpvVulkanCommandBuffer                         TPasLLMVulkanCommandBuffer
//   TpvVulkanFence                                 TPasLLMVulkanFence
//   TpvVulkanSemaphore                             TPasLLMVulkanSemaphore
//   TpvVulkanTimelineSemaphore                     TPasLLMVulkanTimelineSemaphore
//   TpvVulkanBufferFlag, TpvVulkanBufferFlags      TPasLLMVulkanBufferFlag, TPasLLMVulkanBufferFlags
//   TpvVulkanBufferUseTemporaryStagingBufferMode   TPasLLMVulkanBufferUseTemporaryStagingBufferMode
//   TpvVulkanBuffer                                TPasLLMVulkanBuffer
//   TpvVulkanShaderModule                          TPasLLMVulkanShaderModule
//   TpvVulkanDescriptorPool                        TPasLLMVulkanDescriptorPool
//   TpvVulkanDescriptorSetLayout                   TPasLLMVulkanDescriptorSetLayout
//   TpvVulkanDescriptorSet                         TPasLLMVulkanDescriptorSet
//   TpvVulkanPipelineLayout                        TPasLLMVulkanPipelineLayout
//   TpvVulkanPipelineShaderStage                   TPasLLMVulkanPipelineShaderStage
//   TpvVulkanPipelineCache                         TPasLLMVulkanPipelineCache
//   TpvVulkanPipeline                              TPasLLMVulkanPipeline
//   TpvVulkanComputePipeline                       TPasLLMVulkanComputePipeline
//   (none)                                         TPasLLMVulkanQueryPool
//
// Left out: surfaces, swapchains, images, samplers, render passes, frame buffers, graphics pipelines,
// textures, the staging queue, the debug marker, the breadcrumbs, the timeline semaphore emulation, the
// allocation manager, the reference counting of the objects and the debug report callback. The
// descriptor set layout keeps its bindings as records, because the binding class only added immutable
// samplers, and descriptor writes take buffer infos only.
//
// Added for compute: the feature chain (TPasLLMVulkanFeature), the choice of the physical device by
// type, memory, index or name, push descriptors, the required subgroup size of a shader stage,
// specialization constants by value, chunked uploads and downloads through staging buffers with the
// barriers around them, and the query pool.

interface

uses SysUtils,
     Classes,
     Math,
     Generics.Collections,
     PasMP,
     Vulkan,
     PasLLM.Types,
     PasLLM.Vulkan.MemoryManager;

// Name of the Vulkan layer used for API validation.
const PasLLMVulkanValidationLayerName='VK_LAYER_KHRONOS_validation';

      // The size of the staging buffer of an upload or a download; larger transfers go in pieces of it
      PasLLMVulkanDefaultStagingBufferSize=TVkDeviceSize(64) shl 20;

type EPasLLMVulkan=PasLLM.Vulkan.MemoryManager.EPasLLMVulkan;

     EPasLLMVulkanResult=PasLLM.Vulkan.MemoryManager.EPasLLMVulkanResult;

     EPasLLMVulkanPipelineCache=class(EPasLLMVulkan);

     TPasLLMVulkanUUID=array[0..VK_UUID_SIZE-1] of TPasLLMUInt8;
     PPasLLMVulkanUUID=^TPasLLMVulkanUUID;

     // The optional device features of the compute backend; each one is enabled where the device has it
     // and the caller asked for it
     TPasLLMVulkanFeature=
      (
       StorageBuffer8BitAccess,
       StorageBuffer16BitAccess,
       ShaderFloat16,
       ShaderInt8,
       ShaderInt16,
       ShaderInt64,
       SubgroupSizeControl,
       ComputeFullSubgroups,
       TimelineSemaphore,
       Maintenance4,
       ShaderIntegerDotProduct,
       VulkanMemoryModel,
       CooperativeMatrix,
       ShaderBFloat16Type,
       ShaderBFloat16DotProduct,
       ShaderBFloat16CooperativeMatrix,
       PushDescriptor
      );

     TPasLLMVulkanFeatures=set of TPasLLMVulkanFeature;

     // How push descriptors are recorded: not at all, through VK_KHR_push_descriptor, or through the
     // core command of Vulkan 1.4
     TPasLLMVulkanPushDescriptorSupport=
      (
       None,
       KHR,
       Core
      );

     TPasLLMVulkanRawByteStrings=array of TPasLLMRawByteString;

     TPasLLMVulkanPVkCharArray=array of PVkChar;

     TPasLLMVulkanLayerPropertiesArray=array of TVkLayerProperties;

     TPasLLMVulkanExtensionPropertiesArray=array of TVkExtensionProperties;

     TPasLLMVulkanPhysicalDeviceHandleArray=array of TVkPhysicalDevice;

     TPasLLMVulkanQueueFamilyPropertiesArray=array of TVkQueueFamilyProperties;

     TPasLLMVulkanCooperativeMatrixPropertiesArray=array of TVkCooperativeMatrixPropertiesKHR;

     TPasLLMVulkanDeviceQueueCreateInfoArray=array of TVkDeviceQueueCreateInfo;

     TPasLLMVulkanDescriptorSetLayoutBindingArray=array of TVkDescriptorSetLayoutBinding;

     TPasLLMVulkanDescriptorSetLayoutArray=array of TVkDescriptorSetLayout;

     TPasLLMVulkanPushConstantRangeArray=array of TVkPushConstantRange;

     TPasLLMVulkanDescriptorPoolSizeArray=array of TVkDescriptorPoolSize;

     TPasLLMVulkanWriteDescriptorSetArray=array of TVkWriteDescriptorSet;

     TPasLLMVulkanDescriptorBufferInfoArray=array of TVkDescriptorBufferInfo;
     PPasLLMVulkanDescriptorBufferInfoArray=^TPasLLMVulkanDescriptorBufferInfoArray;

     TPasLLMVulkanDescriptorBufferInfoArrays=array of TPasLLMVulkanDescriptorBufferInfoArray;

     TPasLLMVulkanSpecializationMapEntryArray=array of TVkSpecializationMapEntry;

     TPasLLMVulkanFenceHandleArray=array of TVkFence;

     TPasLLMVulkanPipelineCacheHandleArray=array of TVkPipelineCache;

     TPasLLMVulkanAvailableLayer=record
      LayerName:TPasLLMRawByteString;
      SpecVersion:TPasLLMUInt32;
      ImplementationVersion:TPasLLMUInt32;
      Description:TPasLLMRawByteString;
     end;
     PPasLLMVulkanAvailableLayer=^TPasLLMVulkanAvailableLayer;

     TPasLLMVulkanAvailableLayers=array of TPasLLMVulkanAvailableLayer;

     TPasLLMVulkanAvailableExtension=record
      LayerIndex:TPasLLMInt32;
      ExtensionName:TPasLLMRawByteString;
      SpecVersion:TPasLLMUInt32;
     end;
     PPasLLMVulkanAvailableExtension=^TPasLLMVulkanAvailableExtension;

     TPasLLMVulkanAvailableExtensions=array of TPasLLMVulkanAvailableExtension;

     TPasLLMVulkanInstance=class;

     TPasLLMVulkanPhysicalDevice=class;

     TPasLLMVulkanPhysicalDeviceList=TObjectList<TPasLLMVulkanPhysicalDevice>;

     TPasLLMVulkanDevice=class;

     TPasLLMVulkanDeviceQueueCreateInfo=class;

     TPasLLMVulkanDeviceQueueCreateInfoList=TObjectList<TPasLLMVulkanDeviceQueueCreateInfo>;

     TPasLLMVulkanQueue=class;

     TPasLLMVulkanQueues=array of TPasLLMVulkanQueue;
     PPasLLMVulkanQueues=^TPasLLMVulkanQueues;

     TPasLLMVulkanQueueFamilyQueues=array of TPasLLMVulkanQueues;

     TPasLLMVulkanCommandPool=class;

     TPasLLMVulkanCommandBuffer=class;

     TPasLLMVulkanFence=class;

     TPasLLMVulkanSemaphore=class;

     TPasLLMVulkanTimelineSemaphore=class;

     TPasLLMVulkanBuffer=class;

     TPasLLMVulkanPipelineLayout=class;

     // A message of the debug utils messenger: the validation layer and the driver report through it
     TPasLLMVulkanInstanceDebugUtilsMessengerCallback=procedure(const aMessageSeverity:TVkDebugUtilsMessageSeverityFlagsEXT;
                                                                const aMessageTypes:TVkDebugUtilsMessageTypeFlagsEXT;
                                                                const aMessageIDName:TPasLLMRawByteString;
                                                                const aMessage:TPasLLMRawByteString) of object;

     // Owns instance entry points, physical devices and optional validation callbacks.
     { TPasLLMVulkanInstance }

     TPasLLMVulkanInstance=class
      private
       fVulkan:TVulkan;
       fApplicationInfo:TVkApplicationInfo;
       fApplicationName:TPasLLMRawByteString;
       fEngineName:TPasLLMRawByteString;
       fLoaderAPIVersion:TPasLLMUInt32;
       fValidation:boolean;
       fSynchronizationValidation:boolean;
       fAllocationCallbacks:PVkAllocationCallbacks;
       fAvailableLayers:TPasLLMVulkanAvailableLayers;
       fAvailableExtensions:TPasLLMVulkanAvailableExtensions;
       fAvailableLayerNames:TStringList;
       fAvailableExtensionNames:TStringList;
       fEnabledLayerNames:TStringList;
       fEnabledExtensionNames:TStringList;
       fEnabledLayerNameStrings:TPasLLMVulkanRawByteStrings;
       fEnabledExtensionNameStrings:TPasLLMVulkanRawByteStrings;
       fRawEnabledLayerNameStrings:TPasLLMVulkanPVkCharArray;
       fRawEnabledExtensionNameStrings:TPasLLMVulkanPVkCharArray;
       fPortabilityEnumeration:boolean;
       fInstanceHandle:TVkInstance;
       fInstanceVulkan:TVulkan;
       fPhysicalDevices:TPasLLMVulkanPhysicalDeviceList;
       fDebugUtilsMessengerCreateInfoEXT:TVkDebugUtilsMessengerCreateInfoEXT;
       fDebugUtilsMessengerEXT:TVkDebugUtilsMessengerEXT;
       fDebugUtilsMessageSeverities:TVkDebugUtilsMessageSeverityFlagsEXT;
       fOnInstanceDebugUtilsMessengerCallback:TPasLLMVulkanInstanceDebugUtilsMessengerCallback;
       fExtDebugUtilsEnabled:boolean;
       fCountDebugUtilsMessages:TPasLLMInt32;
       function GetAPIVersion:TPasLLMUInt32;
       procedure InitializeDebugUtilsMessengerCreateInfo;
       procedure EnumeratePhysicalDevices;
      protected
       function DebugUtilsMessengerCallback(const aMessageSeverity:TVkDebugUtilsMessageSeverityFlagsEXT;
                                            const aMessageTypes:TVkDebugUtilsMessageTypeFlagsEXT;
                                            const aCallbackData:PVkDebugUtilsMessengerCallbackDataEXT):TVkBool32;
      public
       // Loads the Vulkan library and lists the layers and extensions. aAPIVersion 0 takes the highest
       // version the loader offers, at least Vulkan 1.1 and at most Vulkan 1.4. aValidation switches on
       // VK_LAYER_KHRONOS_validation and the debug utils messenger, where they are installed.
       constructor Create(const aApplicationName:TPasLLMRawByteString='PasLLM';
                          const aApplicationVersion:TPasLLMUInt32=1;
                          const aEngineName:TPasLLMRawByteString='PasLLM';
                          const aEngineVersion:TPasLLMUInt32=1;
                          const aAPIVersion:TPasLLMUInt32=0;
                          const aValidation:boolean=false);
       destructor Destroy; override;
       // Creates the instance with the enabled layers and extensions and lists the physical devices
       procedure Initialize;
       procedure InstallDebugUtilsMessengerCallback;
       function GetAPIVersionString:TPasLLMRawByteString;
       // The physical device of the given index or with the given part of its name (case insensitive), or,
       // with aIndex<0 and an empty aName, the best one: discrete before integrated before others, then the
       // one with the most device-local memory. Only devices with Vulkan 1.1 and a compute queue count;
       // nil where none fits.
       function FindPhysicalDevice(const aIndex:TPasLLMInt32=-1;const aName:TPasLLMRawByteString=''):TPasLLMVulkanPhysicalDevice;
       property AllocationCallbacks:PVkAllocationCallbacks read fAllocationCallbacks;
       property ApplicationInfo:TVkApplicationInfo read fApplicationInfo;
       property APIVersion:TPasLLMUInt32 read GetAPIVersion;
       property LoaderAPIVersion:TPasLLMUInt32 read fLoaderAPIVersion;
       property Validation:boolean read fValidation;
       // Synchronization validation of the validation layer, to be set before Initialize
       property SynchronizationValidation:boolean read fSynchronizationValidation write fSynchronizationValidation;
       property AvailableLayers:TPasLLMVulkanAvailableLayers read fAvailableLayers;
       property AvailableExtensions:TPasLLMVulkanAvailableExtensions read fAvailableExtensions;
       property AvailableLayerNames:TStringList read fAvailableLayerNames;
       property AvailableExtensionNames:TStringList read fAvailableExtensionNames;
       property EnabledLayerNames:TStringList read fEnabledLayerNames;
       property EnabledExtensionNames:TStringList read fEnabledExtensionNames;
       property Handle:TVkInstance read fInstanceHandle;
       property Commands:TVulkan read fInstanceVulkan;
       property PhysicalDevices:TPasLLMVulkanPhysicalDeviceList read fPhysicalDevices;
       // The severities the messenger reports, to be set before Initialize; warnings and errors by default
       property DebugUtilsMessageSeverities:TVkDebugUtilsMessageSeverityFlagsEXT read fDebugUtilsMessageSeverities write fDebugUtilsMessageSeverities;
       property OnInstanceDebugUtilsMessengerCallback:TPasLLMVulkanInstanceDebugUtilsMessengerCallback read fOnInstanceDebugUtilsMessengerCallback write fOnInstanceDebugUtilsMessengerCallback;
       property ExtDebugUtilsEnabled:boolean read fExtDebugUtilsEnabled;
       // How many warnings and errors the messenger has reported so far
       property CountDebugUtilsMessages:TPasLLMInt32 read fCountDebugUtilsMessages;
     end;

     // Caches the advertised memory, queue and compute features of one adapter.
     { TPasLLMVulkanPhysicalDevice }

     TPasLLMVulkanPhysicalDevice=class
      private
       fInstance:TPasLLMVulkanInstance;
       fPhysicalDeviceHandle:TVkPhysicalDevice;
       fIndex:TPasLLMInt32;
       fDeviceName:TPasLLMRawByteString;
       fAPIVersion:TPasLLMUInt32;
       fProperties:TVkPhysicalDeviceProperties;
       fMemoryProperties:TVkPhysicalDeviceMemoryProperties;
       fFeatures:TVkPhysicalDeviceFeatures;
       fFeatures2:TVkPhysicalDeviceFeatures2;
       fProperties2:TVkPhysicalDeviceProperties2;
       fVulkan11Features:TVkPhysicalDeviceVulkan11Features;
       fVulkan11Properties:TVkPhysicalDeviceVulkan11Properties;
       fVulkan12Features:TVkPhysicalDeviceVulkan12Features;
       fVulkan12Properties:TVkPhysicalDeviceVulkan12Properties;
       fVulkan13Features:TVkPhysicalDeviceVulkan13Features;
       fVulkan13Properties:TVkPhysicalDeviceVulkan13Properties;
       fVulkan14Features:TVkPhysicalDeviceVulkan14Features;
       fVulkan14Properties:TVkPhysicalDeviceVulkan14Properties;
       fShader16BitStorageFeaturesKHR:TVkPhysicalDevice16BitStorageFeatures;
       fShader8BitStorageFeaturesKHR:TVkPhysicalDevice8BitStorageFeatures;
       fShaderFloat16Int8FeaturesKHR:TVkPhysicalDeviceShaderFloat16Int8Features;
       fTimelineSemaphoreFeaturesKHR:TVkPhysicalDeviceTimelineSemaphoreFeatures;
       fVulkanMemoryModelFeaturesKHR:TVkPhysicalDeviceVulkanMemoryModelFeatures;
       fSubgroupSizeControlFeaturesEXT:TVkPhysicalDeviceSubgroupSizeControlFeatures;
       fMaintenance4FeaturesKHR:TVkPhysicalDeviceMaintenance4Features;
       fShaderIntegerDotProductFeaturesKHR:TVkPhysicalDeviceShaderIntegerDotProductFeatures;
       fCooperativeMatrixFeaturesKHR:TVkPhysicalDeviceCooperativeMatrixFeaturesKHR;
       fShaderBFloat16FeaturesKHR:TVkPhysicalDeviceShaderBfloat16FeaturesKHR;
       fSubgroupProperties:TVkPhysicalDeviceSubgroupProperties;
       fMaintenance3Properties:TVkPhysicalDeviceMaintenance3Properties;
       fDriverPropertiesKHR:TVkPhysicalDeviceDriverProperties;
       fSubgroupSizeControlPropertiesEXT:TVkPhysicalDeviceSubgroupSizeControlProperties;
       fMaintenance4PropertiesKHR:TVkPhysicalDeviceMaintenance4Properties;
       fPushDescriptorPropertiesKHR:TVkPhysicalDevicePushDescriptorProperties;
       fCooperativeMatrixPropertiesKHR:TVkPhysicalDeviceCooperativeMatrixPropertiesKHR;
       fCooperativeMatrixProperties:TPasLLMVulkanCooperativeMatrixPropertiesArray;
       fQueueFamilyProperties:TPasLLMVulkanQueueFamilyPropertiesArray;
       fAvailableLayers:TPasLLMVulkanAvailableLayers;
       fAvailableExtensions:TPasLLMVulkanAvailableExtensions;
       fAvailableLayerNames:TStringList;
       fAvailableExtensionNames:TStringList;
       fSupportedFeatures:TPasLLMVulkanFeatures;
       fDriverName:TPasLLMRawByteString;
       fDriverInfo:TPasLLMRawByteString;
       fSubgroupSize:TPasLLMUInt32;
       fSubgroupSupportedStages:TVkShaderStageFlags;
       fSubgroupSupportedOperations:TVkSubgroupFeatureFlags;
       fMinSubgroupSize:TPasLLMUInt32;
       fMaxSubgroupSize:TPasLLMUInt32;
       fMaxComputeWorkgroupSubgroups:TPasLLMUInt32;
       fRequiredSubgroupSizeStages:TVkShaderStageFlags;
       fMaxMemoryAllocationSize:TVkDeviceSize;
       fMaxBufferSize:TVkDeviceSize;
       fMaxPushDescriptors:TPasLLMUInt32;
       fDeviceLocalMemorySize:TVkDeviceSize;
       fComputeQueueFamilyCount:TPasLLMInt32;
       fUsable:boolean;
       procedure QueryFeaturesAndProperties;
       procedure QueryCooperativeMatrixProperties;
      public
       constructor Create(const aInstance:TPasLLMVulkanInstance;const aPhysicalDevice:TVkPhysicalDevice;const aIndex:TPasLLMInt32);
       destructor Destroy; override;
       function GetAPIVersionString:TPasLLMRawByteString;
       function GetDriverVersionString:TPasLLMRawByteString;
       function GetDeviceTypeName:TPasLLMRawByteString;
       function GetVendorName:TPasLLMRawByteString;
       function HasExtension(const aExtensionName:TPasLLMRawByteString):boolean;
       function GetMemoryType(const aTypeBits:TPasLLMUInt32;const aProperties:TVkMemoryPropertyFlags):TPasLLMUInt32;
       property Instance:TPasLLMVulkanInstance read fInstance;
       property Handle:TVkPhysicalDevice read fPhysicalDeviceHandle;
       property Index:TPasLLMInt32 read fIndex;
       property DeviceName:TPasLLMRawByteString read fDeviceName;
       // The version the device is used with: the lower one of the instance and the device
       property APIVersion:TPasLLMUInt32 read fAPIVersion;
       property Properties:TVkPhysicalDeviceProperties read fProperties;
       property MemoryProperties:TVkPhysicalDeviceMemoryProperties read fMemoryProperties;
       property Features:TVkPhysicalDeviceFeatures read fFeatures;
       property Vulkan11Features:TVkPhysicalDeviceVulkan11Features read fVulkan11Features;
       property Vulkan11Properties:TVkPhysicalDeviceVulkan11Properties read fVulkan11Properties;
       property Vulkan12Features:TVkPhysicalDeviceVulkan12Features read fVulkan12Features;
       property Vulkan12Properties:TVkPhysicalDeviceVulkan12Properties read fVulkan12Properties;
       property Vulkan13Features:TVkPhysicalDeviceVulkan13Features read fVulkan13Features;
       property Vulkan13Properties:TVkPhysicalDeviceVulkan13Properties read fVulkan13Properties;
       property Vulkan14Features:TVkPhysicalDeviceVulkan14Features read fVulkan14Features;
       property Vulkan14Properties:TVkPhysicalDeviceVulkan14Properties read fVulkan14Properties;
       property CooperativeMatrixFeaturesKHR:TVkPhysicalDeviceCooperativeMatrixFeaturesKHR read fCooperativeMatrixFeaturesKHR;
       property ShaderBFloat16FeaturesKHR:TVkPhysicalDeviceShaderBfloat16FeaturesKHR read fShaderBFloat16FeaturesKHR;
       // The cooperative matrix shapes and types of VK_KHR_cooperative_matrix, empty without it
       property CooperativeMatrixProperties:TPasLLMVulkanCooperativeMatrixPropertiesArray read fCooperativeMatrixProperties;
       property QueueFamilyProperties:TPasLLMVulkanQueueFamilyPropertiesArray read fQueueFamilyProperties;
       property AvailableLayers:TPasLLMVulkanAvailableLayers read fAvailableLayers;
       property AvailableExtensions:TPasLLMVulkanAvailableExtensions read fAvailableExtensions;
       property AvailableLayerNames:TStringList read fAvailableLayerNames;
       property AvailableExtensionNames:TStringList read fAvailableExtensionNames;
       property SupportedFeatures:TPasLLMVulkanFeatures read fSupportedFeatures;
       property DriverID:TVkDriverId read fDriverPropertiesKHR.driverID;
       property DriverName:TPasLLMRawByteString read fDriverName;
       property DriverInfo:TPasLLMRawByteString read fDriverInfo;
       property SubgroupSize:TPasLLMUInt32 read fSubgroupSize;
       property SubgroupSupportedStages:TVkShaderStageFlags read fSubgroupSupportedStages;
       property SubgroupSupportedOperations:TVkSubgroupFeatureFlags read fSubgroupSupportedOperations;
       property MinSubgroupSize:TPasLLMUInt32 read fMinSubgroupSize;
       property MaxSubgroupSize:TPasLLMUInt32 read fMaxSubgroupSize;
       property MaxComputeWorkgroupSubgroups:TPasLLMUInt32 read fMaxComputeWorkgroupSubgroups;
       property RequiredSubgroupSizeStages:TVkShaderStageFlags read fRequiredSubgroupSizeStages;
       property MaxMemoryAllocationSize:TVkDeviceSize read fMaxMemoryAllocationSize;
       // maxBufferSize of VK_KHR_maintenance4, zero where unknown
       property MaxBufferSize:TVkDeviceSize read fMaxBufferSize;
       property MaxPushDescriptors:TPasLLMUInt32 read fMaxPushDescriptors;
       property DeviceLocalMemorySize:TVkDeviceSize read fDeviceLocalMemorySize;
       // Vulkan 1.1 or newer and a queue family with compute
       property Usable:boolean read fUsable;
     end;

     // Queue counts and priorities requested from a queue family.
     { TPasLLMVulkanDeviceQueueCreateInfo }

     TPasLLMVulkanDeviceQueueCreateInfo=class
      private
       fQueueFamilyIndex:TPasLLMUInt32;
       fQueuePriorities:TPasLLMFloatDynamicArray;
      public
       constructor Create(const aQueueFamilyIndex:TPasLLMUInt32;const aQueuePriorities:array of TPasLLMFloat);
       destructor Destroy; override;
       property QueueFamilyIndex:TPasLLMUInt32 read fQueueFamilyIndex;
       property QueuePriorities:TPasLLMFloatDynamicArray read fQueuePriorities;
     end;

     // Owns the logical device, its queues and enabled device features.
     { TPasLLMVulkanDevice }

     TPasLLMVulkanDevice=class
      private
       fInstance:TPasLLMVulkanInstance;
       fPhysicalDevice:TPasLLMVulkanPhysicalDevice;
       fDeviceQueueCreateInfoList:TPasLLMVulkanDeviceQueueCreateInfoList;
       fDeviceQueueCreateInfos:TPasLLMVulkanDeviceQueueCreateInfoArray;
       fEnabledLayerNames:TStringList;
       fEnabledExtensionNames:TStringList;
       fEnabledLayerNameStrings:TPasLLMVulkanRawByteStrings;
       fEnabledExtensionNameStrings:TPasLLMVulkanRawByteStrings;
       fRawEnabledLayerNameStrings:TPasLLMVulkanPVkCharArray;
       fRawEnabledExtensionNameStrings:TPasLLMVulkanPVkCharArray;
       fRequestedFeatures:TPasLLMVulkanFeatures;
       fEnabledFeatures:TPasLLMVulkanFeatures;
       fFeatures2:TVkPhysicalDeviceFeatures2;
       fVulkan11Features:TVkPhysicalDeviceVulkan11Features;
       fVulkan12Features:TVkPhysicalDeviceVulkan12Features;
       fVulkan13Features:TVkPhysicalDeviceVulkan13Features;
       fVulkan14Features:TVkPhysicalDeviceVulkan14Features;
       fShader16BitStorageFeaturesKHR:TVkPhysicalDevice16BitStorageFeatures;
       fShader8BitStorageFeaturesKHR:TVkPhysicalDevice8BitStorageFeatures;
       fShaderFloat16Int8FeaturesKHR:TVkPhysicalDeviceShaderFloat16Int8Features;
       fTimelineSemaphoreFeaturesKHR:TVkPhysicalDeviceTimelineSemaphoreFeatures;
       fVulkanMemoryModelFeaturesKHR:TVkPhysicalDeviceVulkanMemoryModelFeatures;
       fSubgroupSizeControlFeaturesEXT:TVkPhysicalDeviceSubgroupSizeControlFeatures;
       fMaintenance4FeaturesKHR:TVkPhysicalDeviceMaintenance4Features;
       fShaderIntegerDotProductFeaturesKHR:TVkPhysicalDeviceShaderIntegerDotProductFeatures;
       fCooperativeMatrixFeaturesKHR:TVkPhysicalDeviceCooperativeMatrixFeaturesKHR;
       fShaderBFloat16FeaturesKHR:TVkPhysicalDeviceShaderBfloat16FeaturesKHR;
       fAllocationCallbacks:PVkAllocationCallbacks;
       fDeviceHandle:TVkDevice;
       fDeviceVulkan:TVulkan;
       fComputeQueueFamilyIndex:TPasLLMInt32;
       fTransferQueueFamilyIndex:TPasLLMInt32;
       fAllQueueFamilyIndices:TPasLLMUInt32DynamicArray;
       fQueueFamilyQueues:TPasLLMVulkanQueueFamilyQueues;
       fComputeQueue:TPasLLMVulkanQueue;
       fTransferQueue:TPasLLMVulkanQueue;
       fMemoryManager:TPasLLMVulkanDeviceMemoryManager;
       fPushDescriptorSupport:TPasLLMVulkanPushDescriptorSupport;
       fStagingBufferSize:TVkDeviceSize;
       procedure AddEnabledExtension(const aExtensionName:TPasLLMRawByteString);
       procedure ChooseFeaturesAndExtensions;
       function GetMaximumBufferSize:TVkDeviceSize;
      public
       // A device on aPhysicalDevice, or on the best physical device of the instance where it is nil.
       // Queues, features and extensions are chosen by Initialize.
       constructor Create(const aInstance:TPasLLMVulkanInstance;const aPhysicalDevice:TPasLLMVulkanPhysicalDevice=nil);
       destructor Destroy; override;
       procedure AddQueue(const aQueueFamilyIndex:TPasLLMUInt32;const aQueuePriorities:array of TPasLLMFloat);
       // The compute queue, from a compute family without graphics where there is one, and a transfer queue
       // from a family of its own where there is one, otherwise the compute queue does the transfers
       procedure AddQueues;
       procedure Initialize;
       procedure WaitIdle;
       property AllocationCallbacks:PVkAllocationCallbacks read fAllocationCallbacks;
       property Instance:TPasLLMVulkanInstance read fInstance;
       property PhysicalDevice:TPasLLMVulkanPhysicalDevice read fPhysicalDevice;
       property EnabledLayerNames:TStringList read fEnabledLayerNames;
       property EnabledExtensionNames:TStringList read fEnabledExtensionNames;
       // The optional features asked for, all by default; to be set before Initialize
       property RequestedFeatures:TPasLLMVulkanFeatures read fRequestedFeatures write fRequestedFeatures;
       // The optional features switched on by Initialize
       property EnabledFeatures:TPasLLMVulkanFeatures read fEnabledFeatures;
       property Handle:TVkDevice read fDeviceHandle;
       property Commands:TVulkan read fDeviceVulkan;
       property ComputeQueueFamilyIndex:TPasLLMInt32 read fComputeQueueFamilyIndex;
       property TransferQueueFamilyIndex:TPasLLMInt32 read fTransferQueueFamilyIndex;
       // The distinct queue families of the device, for buffers shared between them
       property AllQueueFamilyIndices:TPasLLMUInt32DynamicArray read fAllQueueFamilyIndices;
       property QueueFamilyQueues:TPasLLMVulkanQueueFamilyQueues read fQueueFamilyQueues;
       property ComputeQueue:TPasLLMVulkanQueue read fComputeQueue;
       property TransferQueue:TPasLLMVulkanQueue read fTransferQueue;
       property MemoryManager:TPasLLMVulkanDeviceMemoryManager read fMemoryManager;
       property PushDescriptorSupport:TPasLLMVulkanPushDescriptorSupport read fPushDescriptorSupport;
       // The largest buffer the device takes, from maxMemoryAllocationSize and maxBufferSize; larger
       // tensors have to be split
       property MaximumBufferSize:TVkDeviceSize read GetMaximumBufferSize;
       property StagingBufferSize:TVkDeviceSize read fStagingBufferSize write fStagingBufferSize;
     end;

     // A device queue used to submit command buffers.
     { TPasLLMVulkanQueue }

     TPasLLMVulkanQueue=class
      private
       fDevice:TPasLLMVulkanDevice;
       fQueueHandle:TVkQueue;
       fQueueFamilyIndex:TPasLLMUInt32;
       fQueueFlags:TVkQueueFlags;
       fTimestampValidBits:TPasLLMUInt32;
       fLock:TPasMPCriticalSection;
       function GetSupportsCompute:boolean;
      public
       constructor Create(const aDevice:TPasLLMVulkanDevice;const aQueue:TVkQueue;const aQueueFamilyIndex:TPasLLMUInt32);
       destructor Destroy; override;
       procedure Submit(const aSubmitCount:TPasLLMUInt32;const aSubmits:PVkSubmitInfo;const aFence:TPasLLMVulkanFence=nil);
       procedure WaitIdle;
       property Device:TPasLLMVulkanDevice read fDevice;
       property Handle:TVkQueue read fQueueHandle;
       property QueueFamilyIndex:TPasLLMUInt32 read fQueueFamilyIndex;
       property QueueFlags:TVkQueueFlags read fQueueFlags;
       property SupportsCompute:boolean read GetSupportsCompute;
       property TimestampValidBits:TPasLLMUInt32 read fTimestampValidBits;
       // A queue must be externally synchronized; this is the lock Submit and WaitIdle take
       property Lock:TPasMPCriticalSection read fLock;
     end;

     // Allocates command buffers for a particular queue family.
     { TPasLLMVulkanCommandPool }

     TPasLLMVulkanCommandPool=class
      private
       fDevice:TPasLLMVulkanDevice;
       fQueueFamilyIndex:TPasLLMUInt32;
       fFlags:TVkCommandPoolCreateFlags;
       fCommandPoolHandle:TVkCommandPool;
      public
       constructor Create(const aDevice:TPasLLMVulkanDevice;
                          const aQueueFamilyIndex:TPasLLMUInt32;
                          const aFlags:TVkCommandPoolCreateFlags=TVkCommandPoolCreateFlags(VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT));
       destructor Destroy; override;
       property Device:TPasLLMVulkanDevice read fDevice;
       property QueueFamilyIndex:TPasLLMUInt32 read fQueueFamilyIndex;
       property Handle:TVkCommandPool read fCommandPoolHandle;
     end;

     // Records commands and submits them with fence or semaphore synchronization.
     { TPasLLMVulkanCommandBuffer }

     TPasLLMVulkanCommandBuffer=class
      private
       fDevice:TPasLLMVulkanDevice;
       fCommandPool:TPasLLMVulkanCommandPool;
       fLevel:TVkCommandBufferLevel;
       fCommandBufferHandle:TVkCommandBuffer;
      public
       constructor Create(const aCommandPool:TPasLLMVulkanCommandPool;const aLevel:TVkCommandBufferLevel=VK_COMMAND_BUFFER_LEVEL_PRIMARY);
       destructor Destroy; override;
       procedure BeginRecording(const aFlags:TVkCommandBufferUsageFlags=0);
       procedure EndRecording;
       procedure Reset(const aFlags:TVkCommandBufferResetFlags=TVkCommandBufferResetFlags(VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT));
       procedure CmdBindPipeline(const aPipelineBindPoint:TVkPipelineBindPoint;const aPipeline:TVkPipeline);
       procedure CmdBindDescriptorSets(const aPipelineBindPoint:TVkPipelineBindPoint;
                                       const aLayout:TVkPipelineLayout;
                                       const aFirstSet:TPasLLMUInt32;
                                       const aDescriptorSetCount:TPasLLMUInt32;
                                       const aDescriptorSets:PVkDescriptorSet;
                                       const aDynamicOffsetCount:TPasLLMUInt32;
                                       const aDynamicOffsets:PVkUInt32);
       procedure CmdPushDescriptorSet(const aPipelineBindPoint:TVkPipelineBindPoint;
                                      const aLayout:TVkPipelineLayout;
                                      const aSet:TPasLLMUInt32;
                                      const aDescriptorWriteCount:TPasLLMUInt32;
                                      const aDescriptorWrites:PVkWriteDescriptorSet);
       procedure CmdPushConstants(const aLayout:TVkPipelineLayout;
                                  const aStageFlags:TVkShaderStageFlags;
                                  const aOffset:TPasLLMUInt32;
                                  const aSize:TPasLLMUInt32;
                                  const aValues:PVkVoid);
       procedure CmdDispatch(const aX:TPasLLMUInt32;const aY:TPasLLMUInt32;const aZ:TPasLLMUInt32);
       procedure CmdDispatchIndirect(const aBuffer:TVkBuffer;const aOffset:TVkDeviceSize);
       procedure CmdCopyBuffer(const aSourceBuffer:TVkBuffer;const aDestinationBuffer:TVkBuffer;const aRegionCount:TPasLLMUInt32;const aRegions:PVkBufferCopy);
       procedure CmdUpdateBuffer(const aDestinationBuffer:TVkBuffer;const aDestinationOffset:TVkDeviceSize;const aDataSize:TVkDeviceSize;const aData:PVkVoid);
       procedure CmdFillBuffer(const aDestinationBuffer:TVkBuffer;const aDestinationOffset:TVkDeviceSize;const aSize:TVkDeviceSize;const aData:TPasLLMUInt32);
       procedure CmdPipelineBarrier(const aSourceStageMask:TVkPipelineStageFlags;
                                    const aDestinationStageMask:TVkPipelineStageFlags;
                                    const aDependencyFlags:TVkDependencyFlags;
                                    const aMemoryBarrierCount:TPasLLMUInt32;
                                    const aMemoryBarriers:PVkMemoryBarrier;
                                    const aBufferMemoryBarrierCount:TPasLLMUInt32;
                                    const aBufferMemoryBarriers:PVkBufferMemoryBarrier);
       procedure CmdResetQueryPool(const aQueryPool:TVkQueryPool;const aFirstQuery:TPasLLMUInt32;const aQueryCount:TPasLLMUInt32);
       procedure CmdWriteTimestamp(const aPipelineStage:TVkPipelineStageFlagBits;const aQueryPool:TVkQueryPool;const aQuery:TPasLLMUInt32);
       procedure MetaCmdMemoryBarrier(const aSourceStageMask:TVkPipelineStageFlags;
                                      const aDestinationStageMask:TVkPipelineStageFlags;
                                      const aSourceAccessMask:TVkAccessFlags;
                                      const aDestinationAccessMask:TVkAccessFlags);
       procedure MetaCmdBufferMemoryBarrier(const aBuffer:TPasLLMVulkanBuffer;
                                            const aSourceStageMask:TVkPipelineStageFlags;
                                            const aDestinationStageMask:TVkPipelineStageFlags;
                                            const aSourceAccessMask:TVkAccessFlags;
                                            const aDestinationAccessMask:TVkAccessFlags;
                                            const aOffset:TVkDeviceSize=0;
                                            const aSize:TVkDeviceSize=TVkDeviceSize(VK_WHOLE_SIZE));
       // Push descriptors for storage buffers at the bindings 0, 1, 2, ... of aSet, each one whole
       procedure MetaCmdPushStorageBuffers(const aPipelineLayout:TPasLLMVulkanPipelineLayout;
                                           const aSet:TPasLLMUInt32;
                                           const aBuffers:array of TPasLLMVulkanBuffer);
       // Likewise with ranges of buffers
       procedure MetaCmdPushStorageBufferInfos(const aPipelineLayout:TPasLLMVulkanPipelineLayout;
                                               const aSet:TPasLLMUInt32;
                                               const aBufferInfos:array of TVkDescriptorBufferInfo);
       procedure Execute(const aQueue:TPasLLMVulkanQueue;
                         const aWaitDestinationStageFlags:TVkPipelineStageFlags;
                         const aWaitSemaphore:TPasLLMVulkanSemaphore=nil;
                         const aSignalSemaphore:TPasLLMVulkanSemaphore=nil;
                         const aFence:TPasLLMVulkanFence=nil;
                         const aDoWaitAndResetFence:boolean=true);
       // Submits with a timeline semaphore to wait for and one to signal, each optional
       procedure ExecuteTimeline(const aQueue:TPasLLMVulkanQueue;
                                 const aWaitSemaphore:TPasLLMVulkanTimelineSemaphore;
                                 const aWaitValue:TPasLLMUInt64;
                                 const aWaitDestinationStageFlags:TVkPipelineStageFlags;
                                 const aSignalSemaphore:TPasLLMVulkanTimelineSemaphore;
                                 const aSignalValue:TPasLLMUInt64;
                                 const aFence:TPasLLMVulkanFence=nil);
       property Device:TPasLLMVulkanDevice read fDevice;
       property CommandPool:TPasLLMVulkanCommandPool read fCommandPool;
       property Level:TVkCommandBufferLevel read fLevel;
       property Handle:TVkCommandBuffer read fCommandBufferHandle;
     end;

     // Tracks completion of device submissions for host-side waits.
     { TPasLLMVulkanFence }

     TPasLLMVulkanFence=class
      private
       fDevice:TPasLLMVulkanDevice;
       fFenceHandle:TVkFence;
      public
       constructor Create(const aDevice:TPasLLMVulkanDevice;const aFlags:TVkFenceCreateFlags=TVkFenceCreateFlags(0));
       destructor Destroy; override;
       function GetStatus:TVkResult;
       function Reset:TVkResult; overload;
       class function Reset(const aFences:array of TPasLLMVulkanFence):TVkResult; overload;
       function WaitFor(const aTimeOut:TPasLLMUInt64=TPasLLMUInt64($ffffffffffffffff)):TVkResult; overload;
       class function WaitFor(const aFences:array of TPasLLMVulkanFence;const aWaitAll:boolean=true;const aTimeOut:TPasLLMUInt64=TPasLLMUInt64($ffffffffffffffff)):TVkResult; overload;
       property Device:TPasLLMVulkanDevice read fDevice;
       property Handle:TVkFence read fFenceHandle;
     end;

     // A Vulkan semaphore used to order device operations.
     { TPasLLMVulkanSemaphore }

     TPasLLMVulkanSemaphore=class
      private
       fDevice:TPasLLMVulkanDevice;
       fSemaphoreHandle:TVkSemaphore;
      public
       constructor Create(const aDevice:TPasLLMVulkanDevice;const aFlags:TVkSemaphoreCreateFlags=TVkSemaphoreCreateFlags(0));
       destructor Destroy; override;
       property Device:TPasLLMVulkanDevice read fDevice;
       property Handle:TVkSemaphore read fSemaphoreHandle;
     end;

     { TPasLLMVulkanTimelineSemaphore }

     // A timeline semaphore of Vulkan 1.2 or VK_KHR_timeline_semaphore; it needs the TimelineSemaphore
     // feature
     TPasLLMVulkanTimelineSemaphore=class
      private
       fDevice:TPasLLMVulkanDevice;
       fSemaphoreHandle:TVkSemaphore;
      public
       constructor Create(const aDevice:TPasLLMVulkanDevice;const aInitialValue:TPasLLMUInt64=0);
       destructor Destroy; override;
       function GetCounterValue:TPasLLMUInt64;
       procedure Signal(const aValue:TPasLLMUInt64);
       function WaitFor(const aValue:TPasLLMUInt64;const aTimeOut:TPasLLMUInt64=TPasLLMUInt64($ffffffffffffffff)):TVkResult;
       property Device:TPasLLMVulkanDevice read fDevice;
       property Handle:TVkSemaphore read fSemaphoreHandle;
     end;

     TPasLLMVulkanBufferFlag=
      (
       PersistentMapped,
       PersistentMappedIfPossible,
       OwnSingleMemoryChunk,
       PreferDedicatedAllocation,
       DedicatedAllocation
      );

     TPasLLMVulkanBufferFlags=set of TPasLLMVulkanBufferFlag;

     TPasLLMVulkanBufferUseTemporaryStagingBufferMode=
      (
       Automatic,
       Yes,
       No
      );

     // Where the memory of a buffer lives: on the device, host-visible for uploads (write-combined where
     // the device has it), or host-visible and host-cached for reading back
     TPasLLMVulkanBufferMemoryUsage=
      (
       DeviceLocal,
       Upload,
       ReadBack
      );

     // Device buffer with its allocation and host transfer operations.
     { TPasLLMVulkanBuffer }

     TPasLLMVulkanBuffer=class
      private
       fDevice:TPasLLMVulkanDevice;
       fSize:TVkDeviceSize;
       fUsage:TVkBufferUsageFlags;
       fMemoryPropertyFlags:TVkMemoryPropertyFlags;
       fBufferFlags:TPasLLMVulkanBufferFlags;
       fBufferHandle:TVkBuffer;
       fMemoryRequirements:TVkMemoryRequirements;
       fMemoryBlock:TPasLLMVulkanDeviceMemoryBlock;
       fQueueFamilyIndices:TPasLLMUInt32DynamicArray;
       fCountQueueFamilyIndices:TPasLLMInt32;
       fDescriptorBufferInfo:TVkDescriptorBufferInfo;
       procedure Bind;
       procedure CheckRange(const aDataOffset:TVkDeviceSize;const aDataSize:TVkDeviceSize);
       function TransferBuffer(const aReusable:TPasLLMVulkanBuffer;const aUsage:TVkBufferUsageFlags;const aMemoryUsage:TPasLLMVulkanBufferMemoryUsage;
                               const aDataSize:TVkDeviceSize;out aChunkSize:TVkDeviceSize):TPasLLMVulkanBuffer;
      public
       constructor Create(const aDevice:TPasLLMVulkanDevice;
                          const aSize:TVkDeviceSize;
                          const aUsage:TVkBufferUsageFlags;
                          const aSharingMode:TVkSharingMode;
                          const aQueueFamilyIndices:array of TVkUInt32;
                          const aMemoryRequiredPropertyFlags:TVkMemoryPropertyFlags;
                          const aMemoryPreferredPropertyFlags:TVkMemoryPropertyFlags=0;
                          const aMemoryAvoidPropertyFlags:TVkMemoryPropertyFlags=0;
                          const aMemoryPreferredNotPropertyFlags:TVkMemoryPropertyFlags=0;
                          const aMemoryRequiredHeapFlags:TVkMemoryHeapFlags=0;
                          const aMemoryPreferredHeapFlags:TVkMemoryHeapFlags=0;
                          const aMemoryAvoidHeapFlags:TVkMemoryHeapFlags=0;
                          const aMemoryPreferredNotHeapFlags:TVkMemoryHeapFlags=0;
                          const aBufferFlags:TPasLLMVulkanBufferFlags=[];
                          const aAlignment:TVkDeviceSize=0;
                          const aName:TPasLLMRawByteString=''); reintroduce; overload;
       // A buffer by memory usage, exclusive to one queue family; host-visible ones are mapped for good
       constructor Create(const aDevice:TPasLLMVulkanDevice;
                          const aSize:TVkDeviceSize;
                          const aUsage:TVkBufferUsageFlags;
                          const aMemoryUsage:TPasLLMVulkanBufferMemoryUsage;
                          const aBufferFlags:TPasLLMVulkanBufferFlags=[];
                          const aName:TPasLLMRawByteString=''); reintroduce; overload;
       destructor Destroy; override;
       procedure Flush(const aMappedMemory:pointer;const aDataOffset,aDataSize:TVkDeviceSize;const aForceFlush:boolean=false);
       procedure Invalidate(const aMappedMemory:pointer;const aDataOffset,aDataSize:TVkDeviceSize;const aForceInvalidate:boolean=false);
       // Copies host data into the buffer: straight into host-visible memory, otherwise through a staging
       // buffer in pieces of the device's StagingBufferSize, each one submitted to aQueue and waited for.
       // The recorded barriers make the data visible to compute shaders and transfers which aQueue runs
       // later. A caller may supply its own host-visible transfer source on this device, for reuse after the fence.
       procedure UploadData(const aQueue:TPasLLMVulkanQueue;
                            const aCommandBuffer:TPasLLMVulkanCommandBuffer;
                            const aFence:TPasLLMVulkanFence;
                            const aData;
                            const aDataOffset:TVkDeviceSize;
                            const aDataSize:TVkDeviceSize;
                            const aUseTemporaryStagingBufferMode:TPasLLMVulkanBufferUseTemporaryStagingBufferMode=TPasLLMVulkanBufferUseTemporaryStagingBufferMode.Automatic;
                            const aStagingBuffer:TPasLLMVulkanBuffer=nil);
       // The way back, optionally through a host-visible transfer destination supplied by the caller
       procedure DownloadData(const aQueue:TPasLLMVulkanQueue;
                              const aCommandBuffer:TPasLLMVulkanCommandBuffer;
                              const aFence:TPasLLMVulkanFence;
                              out aData;
                              const aDataOffset:TVkDeviceSize;
                              const aDataSize:TVkDeviceSize;
                              const aUseTemporaryStagingBufferMode:TPasLLMVulkanBufferUseTemporaryStagingBufferMode=TPasLLMVulkanBufferUseTemporaryStagingBufferMode.Automatic;
                              const aStagingBuffer:TPasLLMVulkanBuffer=nil);
       // Host-visible buffers only
       procedure UpdateData(const aData;
                            const aDataOffset:TVkDeviceSize;
                            const aDataSize:TVkDeviceSize;
                            const aForceFlush:boolean=false);
       procedure FetchData(out aData;
                           const aDataOffset:TVkDeviceSize;
                           const aDataSize:TVkDeviceSize);
       // Fills a range with a 32-bit value; offset and size are multiples of four, or size is VK_WHOLE_SIZE
       procedure FillData(const aQueue:TPasLLMVulkanQueue;
                          const aCommandBuffer:TPasLLMVulkanCommandBuffer;
                          const aFence:TPasLLMVulkanFence;
                          const aDataOffset:TVkDeviceSize;
                          const aDataSize:TVkDeviceSize;
                          const aValue:TPasLLMUInt32);
       procedure CopyFrom(const aQueue:TPasLLMVulkanQueue;
                          const aCommandBuffer:TPasLLMVulkanCommandBuffer;
                          const aFence:TPasLLMVulkanFence;
                          const aSourceBuffer:TPasLLMVulkanBuffer;
                          const aSourceOffset:TVkDeviceSize;
                          const aDestinationOffset:TVkDeviceSize;
                          const aDataSize:TVkDeviceSize);
       property DescriptorBufferInfo:TVkDescriptorBufferInfo read fDescriptorBufferInfo;
       property Device:TPasLLMVulkanDevice read fDevice;
       property Handle:TVkBuffer read fBufferHandle;
       property Size:TVkDeviceSize read fSize;
       property Flags:TPasLLMVulkanBufferFlags read fBufferFlags;
       property Memory:TPasLLMVulkanDeviceMemoryBlock read fMemoryBlock;
       property MemoryPropertyFlags:TVkMemoryPropertyFlags read fMemoryPropertyFlags;
       property MemoryRequirements:TVkMemoryRequirements read fMemoryRequirements;
     end;

     // Owns the SPIR-V words and their Vulkan shader module.
     { TPasLLMVulkanShaderModule }

     TPasLLMVulkanShaderModule=class
      private
       fDevice:TPasLLMVulkanDevice;
       fShaderModuleHandle:TVkShaderModule;
       fData:TPasLLMUInt32DynamicArray;
       procedure Load;
      public
       constructor Create(const aDevice:TPasLLMVulkanDevice;const aData;const aDataSize:TVkSize); overload;
       // The SPIR-V words, as a shader compiler hands them out
       constructor Create(const aDevice:TPasLLMVulkanDevice;const aWords:array of TPasLLMUInt32); overload;
       constructor Create(const aDevice:TPasLLMVulkanDevice;const aStream:TStream); overload;
       constructor Create(const aDevice:TPasLLMVulkanDevice;const aFileName:string); overload;
       destructor Destroy; override;
       property Device:TPasLLMVulkanDevice read fDevice;
       property Handle:TVkShaderModule read fShaderModuleHandle;
     end;

     // Allocates sets from the configured descriptor counts.
     { TPasLLMVulkanDescriptorPool }

     TPasLLMVulkanDescriptorPool=class
      private
       fDevice:TPasLLMVulkanDevice;
       fDescriptorPoolHandle:TVkDescriptorPool;
       fDescriptorPoolSizes:TPasLLMVulkanDescriptorPoolSizeArray;
       fCountDescriptorPoolSizes:TPasLLMInt32;
       fFlags:TVkDescriptorPoolCreateFlags;
       fMaxSets:TPasLLMUInt32;
      public
       constructor Create(const aDevice:TPasLLMVulkanDevice;const aFlags:TVkDescriptorPoolCreateFlags;const aMaxSets:TPasLLMUInt32);
       destructor Destroy; override;
       function AddDescriptorPoolSize(const aType:TVkDescriptorType;const aDescriptorCount:TPasLLMUInt32):TPasLLMInt32;
       procedure Initialize;
       // Gives all sets of the pool back at once
       procedure Reset;
       property Device:TPasLLMVulkanDevice read fDevice;
       property Handle:TVkDescriptorPool read fDescriptorPoolHandle;
       property Flags:TVkDescriptorPoolCreateFlags read fFlags;
     end;

     // Describes the bindings and types of descriptors in a set.
     { TPasLLMVulkanDescriptorSetLayout }

     TPasLLMVulkanDescriptorSetLayout=class
      private
       fDevice:TPasLLMVulkanDevice;
       fDescriptorSetLayoutHandle:TVkDescriptorSetLayout;
       fFlags:TVkDescriptorSetLayoutCreateFlags;
       fDescriptorSetLayoutBindings:TPasLLMVulkanDescriptorSetLayoutBindingArray;
       fCountDescriptorSetLayoutBindings:TPasLLMInt32;
      public
       // With VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT in aFlags the set is filled by push
       // descriptors instead of descriptor sets
       constructor Create(const aDevice:TPasLLMVulkanDevice;const aFlags:TVkDescriptorSetLayoutCreateFlags=0);
       destructor Destroy; override;
       procedure AddBinding(const aBinding:TPasLLMUInt32;
                            const aDescriptorType:TVkDescriptorType;
                            const aDescriptorCount:TPasLLMUInt32;
                            const aStageFlags:TVkShaderStageFlags);
       procedure Initialize;
       property Device:TPasLLMVulkanDevice read fDevice;
       property Handle:TVkDescriptorSetLayout read fDescriptorSetLayoutHandle;
       property Flags:TVkDescriptorSetLayoutCreateFlags read fFlags;
     end;

     // Holds the resources bound through a Vulkan descriptor set.
     { TPasLLMVulkanDescriptorSet }

     TPasLLMVulkanDescriptorSet=class
      private
       fDevice:TPasLLMVulkanDevice;
       fDescriptorPool:TPasLLMVulkanDescriptorPool;
       fDescriptorSetLayout:TPasLLMVulkanDescriptorSetLayout;
       fDescriptorSetHandle:TVkDescriptorSet;
       fWriteDescriptorSetQueue:TPasLLMVulkanWriteDescriptorSetArray;
       fWriteDescriptorSetQueueBufferInfos:TPasLLMVulkanDescriptorBufferInfoArrays;
       fWriteDescriptorSetQueueSize:TPasLLMInt32;
      public
       constructor Create(const aDescriptorPool:TPasLLMVulkanDescriptorPool;const aDescriptorSetLayout:TPasLLMVulkanDescriptorSetLayout);
       destructor Destroy; override;
       procedure WriteToDescriptorSet(const aDestinationBinding:TPasLLMUInt32;
                                      const aDestinationArrayElement:TPasLLMUInt32;
                                      const aDescriptorCount:TPasLLMUInt32;
                                      const aDescriptorType:TVkDescriptorType;
                                      const aBufferInfo:array of TVkDescriptorBufferInfo;
                                      const aDoInstant:boolean=false);
       procedure Flush;
       property Device:TPasLLMVulkanDevice read fDevice;
       property Handle:TVkDescriptorSet read fDescriptorSetHandle;
       property DescriptorPool:TPasLLMVulkanDescriptorPool read fDescriptorPool;
       property DescriptorSetLayout:TPasLLMVulkanDescriptorSetLayout read fDescriptorSetLayout;
     end;

     // Combines descriptor set layouts with push constant ranges.
     { TPasLLMVulkanPipelineLayout }

     TPasLLMVulkanPipelineLayout=class
      private
       fDevice:TPasLLMVulkanDevice;
       fPipelineLayoutHandle:TVkPipelineLayout;
       fDescriptorSetLayouts:TPasLLMVulkanDescriptorSetLayoutArray;
       fCountDescriptorSetLayouts:TPasLLMInt32;
       fPushConstantRanges:TPasLLMVulkanPushConstantRangeArray;
       fCountPushConstantRanges:TPasLLMInt32;
      public
       constructor Create(const aDevice:TPasLLMVulkanDevice);
       destructor Destroy; override;
       function AddDescriptorSetLayout(const aDescriptorSetLayout:TVkDescriptorSetLayout):TPasLLMInt32; overload;
       function AddDescriptorSetLayout(const aDescriptorSetLayout:TPasLLMVulkanDescriptorSetLayout):TPasLLMInt32; overload;
       function AddPushConstantRange(const aPushConstantRange:TVkPushConstantRange):TPasLLMInt32; overload;
       function AddPushConstantRange(const aStageFlags:TVkShaderStageFlags;const aOffset,aSize:TPasLLMUInt32):TPasLLMInt32; overload;
       procedure Initialize;
       property Device:TPasLLMVulkanDevice read fDevice;
       property Handle:TVkPipelineLayout read fPipelineLayoutHandle;
     end;

     // Connects a shader entry point and specialization data to a pipeline.
     { TPasLLMVulkanPipelineShaderStage }

     TPasLLMVulkanPipelineShaderStage=class
      private
       fPipelineShaderStageCreateInfo:TVkPipelineShaderStageCreateInfo;
       fPointerToPipelineShaderStageCreateInfo:PVkPipelineShaderStageCreateInfo;
       fName:TPasLLMRawByteString;
       fSpecializationInfo:TVkSpecializationInfo;
       fSpecializationData:TPasLLMUInt8DynamicArray;
       fSpecializationMapEntries:TPasLLMVulkanSpecializationMapEntryArray;
       fCountSpecializationMapEntries:TPasLLMInt32;
       fRequiredSubgroupSizeCreateInfo:TVkPipelineShaderStageRequiredSubgroupSizeCreateInfo;
       fRequiredSubgroupSize:TPasLLMUInt32;
       fInitialized:boolean;
       function GetFlags:TVkPipelineShaderStageCreateFlags;
       procedure SetFlags(const aFlags:TVkPipelineShaderStageCreateFlags);
      public
       constructor Create(const aStage:TVkShaderStageFlagBits;const aModule:TPasLLMVulkanShaderModule;const aName:TPasLLMRawByteString);
       destructor Destroy; override;
       // The data of all specialization constants at once, referred to by the map entries
       procedure AddSpecializationDataFromMemory(const aData:TPasLLMPointer;const aDataSize:TVkSize);
       function AddSpecializationMapEntry(const aSpecializationMapEntry:TVkSpecializationMapEntry):TPasLLMInt32; overload;
       function AddSpecializationMapEntry(const aConstantID,aOffset:TPasLLMUInt32;const aSize:TVkSize):TPasLLMInt32; overload;
       // One specialization constant by value: its data is appended and its map entry added
       procedure AddSpecializationConstant(const aConstantID:TPasLLMUInt32;const aData;const aSize:TVkSize);
       procedure AddSpecializationConstantUInt32(const aConstantID:TPasLLMUInt32;const aValue:TPasLLMUInt32);
       procedure Initialize;
       property PipelineShaderStageCreateInfo:PVkPipelineShaderStageCreateInfo read fPointerToPipelineShaderStageCreateInfo;
       // VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT and its kin, to be set before Initialize
       property Flags:TVkPipelineShaderStageCreateFlags read GetFlags write SetFlags;
       // The subgroup size the stage has to run with, zero for the device's choice; it needs the
       // SubgroupSizeControl feature, to be set before Initialize
       property RequiredSubgroupSize:TPasLLMUInt32 read fRequiredSubgroupSize write fRequiredSubgroupSize;
     end;

     { TPasLLMVulkanPipelineCache }

     // A pipeline cache, on disk as the pipelineCacheUUID of the physical device followed by the data of
     // the driver
     TPasLLMVulkanPipelineCache=class
      private
       fDevice:TPasLLMVulkanDevice;
       fPipelineCacheHandle:TVkPipelineCache;
       fLoadedFromFile:boolean;
       procedure CreateHandle(const aInitialData:TPasLLMPointer;const aInitialDataSize:TVkSize);
      public
       constructor Create(const aDevice:TPasLLMVulkanDevice;const aInitialData:TPasLLMPointer=nil;const aInitialDataSize:TVkSize=0);
       destructor Destroy; override;
       constructor CreateFromMemory(const aDevice:TPasLLMVulkanDevice;const aInitialData:TPasLLMPointer;const aInitialDataSize:TVkSize);
       constructor CreateFromStream(const aDevice:TPasLLMVulkanDevice;const aStream:TStream);
       constructor CreateFromFile(const aDevice:TPasLLMVulkanDevice;const aFileName:string);
       // The cache of the file where it exists and fits the physical device, otherwise an empty one
       constructor CreateFromFileOrEmpty(const aDevice:TPasLLMVulkanDevice;const aFileName:string);
       function GetDataSize:TVkSize;
       procedure SaveToStream(const aStream:TStream);
       procedure SaveToFile(const aFileName:string);
       procedure Merge(const aSourcePipelineCache:TPasLLMVulkanPipelineCache); overload;
       procedure Merge(const aSourcePipelineCaches:array of TPasLLMVulkanPipelineCache); overload;
       property Device:TPasLLMVulkanDevice read fDevice;
       property Handle:TVkPipelineCache read fPipelineCacheHandle;
       property LoadedFromFile:boolean read fLoadedFromFile;
     end;

     // Owns the device pipeline handle.
     { TPasLLMVulkanPipeline }

     TPasLLMVulkanPipeline=class
      private
       fDevice:TPasLLMVulkanDevice;
       fPipelineHandle:TVkPipeline;
      public
       constructor Create(const aDevice:TPasLLMVulkanDevice);
       destructor Destroy; override;
       property Device:TPasLLMVulkanDevice read fDevice;
       property Handle:TVkPipeline read fPipelineHandle;
     end;

     // Creates a compute pipeline from its shader stage and layout.
     { TPasLLMVulkanComputePipeline }

     TPasLLMVulkanComputePipeline=class(TPasLLMVulkanPipeline)
      public
       constructor Create(const aDevice:TPasLLMVulkanDevice;
                          const aCache:TPasLLMVulkanPipelineCache;
                          const aFlags:TVkPipelineCreateFlags;
                          const aStage:TPasLLMVulkanPipelineShaderStage;
                          const aLayout:TPasLLMVulkanPipelineLayout;
                          const aBasePipelineHandle:TPasLLMVulkanPipeline=nil;
                          const aBasePipelineIndex:TPasLLMInt32=-1); reintroduce;
       destructor Destroy; override;
     end;

     // Reserves queries and retrieves their results from the device.
     { TPasLLMVulkanQueryPool }

     TPasLLMVulkanQueryPool=class
      private
       fDevice:TPasLLMVulkanDevice;
       fQueryPoolHandle:TVkQueryPool;
       fQueryType:TVkQueryType;
       fQueryCount:TPasLLMUInt32;
      public
       constructor Create(const aDevice:TPasLLMVulkanDevice;
                          const aQueryType:TVkQueryType;
                          const aQueryCount:TPasLLMUInt32;
                          const aPipelineStatistics:TVkQueryPipelineStatisticFlags=0);
       destructor Destroy; override;
       // 64-bit results of aQueryCount queries from aFirstQuery on into aResults; false while one of them is
       // not available yet, unless aWait waits for them
       function GetResults(const aFirstQuery:TPasLLMUInt32;
                           const aQueryCount:TPasLLMUInt32;
                           const aResults:PPasLLMUInt64;
                           const aWait:boolean=true):boolean;
       property Device:TPasLLMVulkanDevice read fDevice;
       property Handle:TVkQueryPool read fQueryPoolHandle;
       property QueryType:TVkQueryType read fQueryType;
       property QueryCount:TPasLLMUInt32 read fQueryCount;
     end;

// All optional features represented by the Vulkan device feature set.
const PasLLMVulkanAllFeatures=[low(TPasLLMVulkanFeature)..high(TPasLLMVulkanFeature)];

// Loads the Vulkan loader library, under the names of the platform
function PasLLMVulkanLoadLibrary:boolean;

function PasLLMVulkanFeatureName(const aFeature:TPasLLMVulkanFeature):TPasLLMRawByteString;

function PasLLMVulkanVersionToString(const aVersion:TPasLLMUInt32):TPasLLMRawByteString;

implementation

// Load the Vulkan library and resolve the required entry points.
function PasLLMVulkanLoadLibrary:boolean;
begin

{$if defined(Darwin) or defined(MacOS)}
 result:=LoadVulkanLibrary('libvulkan.1.dylib');

 if not result then begin
  result:=LoadVulkanLibrary('libvulkan.dylib');
 end;

 if not result then begin
  result:=LoadVulkanLibrary('libMoltenVK.dylib');
 end;
{$else}
 result:=LoadVulkanLibrary;
{$ifend}

end;

function PasLLMVulkanFeatureName(const aFeature:TPasLLMVulkanFeature):TPasLLMRawByteString;
begin
 case aFeature of
  TPasLLMVulkanFeature.StorageBuffer8BitAccess:begin
   result:='storageBuffer8BitAccess';
  end;
  TPasLLMVulkanFeature.StorageBuffer16BitAccess:begin
   result:='storageBuffer16BitAccess';
  end;
  TPasLLMVulkanFeature.ShaderFloat16:begin
   result:='shaderFloat16';
  end;
  TPasLLMVulkanFeature.ShaderInt8:begin
   result:='shaderInt8';
  end;
  TPasLLMVulkanFeature.ShaderInt16:begin
   result:='shaderInt16';
  end;
  TPasLLMVulkanFeature.ShaderInt64:begin
   result:='shaderInt64';
  end;
  TPasLLMVulkanFeature.SubgroupSizeControl:begin
   result:='subgroupSizeControl';
  end;
  TPasLLMVulkanFeature.ComputeFullSubgroups:begin
   result:='computeFullSubgroups';
  end;
  TPasLLMVulkanFeature.TimelineSemaphore:begin
   result:='timelineSemaphore';
  end;
  TPasLLMVulkanFeature.Maintenance4:begin
   result:='maintenance4';
  end;
  TPasLLMVulkanFeature.ShaderIntegerDotProduct:begin
   result:='shaderIntegerDotProduct';
  end;
  TPasLLMVulkanFeature.VulkanMemoryModel:begin
   result:='vulkanMemoryModel';
  end;
  TPasLLMVulkanFeature.CooperativeMatrix:begin
   result:='cooperativeMatrix';
  end;
  TPasLLMVulkanFeature.ShaderBFloat16Type:begin
   result:='shaderBFloat16Type';
  end;
  TPasLLMVulkanFeature.ShaderBFloat16DotProduct:begin
   result:='shaderBFloat16DotProduct';
  end;
  TPasLLMVulkanFeature.ShaderBFloat16CooperativeMatrix:begin
   result:='shaderBFloat16CooperativeMatrix';
  end;
  TPasLLMVulkanFeature.PushDescriptor:begin
   result:='pushDescriptor';
  end;
  else begin
   result:='';
  end;
 end;
end;

// Format the Vulkan API version from its packed fields.
function PasLLMVulkanVersionToString(const aVersion:TPasLLMUInt32):TPasLLMRawByteString;
begin
 result:=TPasLLMRawByteString((((IntToStr((aVersion shr 22) and $7f)+'.')+
                              IntToStr((aVersion shr 12) and $3ff))+'.')+
                              IntToStr(aVersion and $fff));
end;

// The lower one of two API versions, without the patch number
function MinimumAPIVersion(const aA,aB:TPasLLMUInt32):TPasLLMUInt32;
begin
 if (aA and VK_API_VERSION_WITHOUT_PATCH_MASK)<(aB and VK_API_VERSION_WITHOUT_PATCH_MASK) then begin
  result:=aA and VK_API_VERSION_WITHOUT_PATCH_MASK;
 end else begin
  result:=aB and VK_API_VERSION_WITHOUT_PATCH_MASK;
 end;
end;

function VulkanBool(const aValue:boolean):TVkBool32;
begin
 if aValue then begin
  result:=VK_TRUE;
 end else begin
  result:=VK_FALSE;
 end;
end;

function VulkanIsNonCoherent(const aMemoryPropertyFlags:TVkMemoryPropertyFlags):boolean;
begin
 result:=(aMemoryPropertyFlags and TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))=0;
end;

// The debug utils messenger hands its messages to the instance it belongs to
function PasLLMVulkanInstanceDebugUtilsMessengerCallbackFunction(aMessageSeverity:TVkDebugUtilsMessageSeverityFlagBitsEXT;
                                                                 aMessageTypes:TVkDebugUtilsMessageTypeFlagsEXT;
                                                                 const aCallbackData:PVkDebugUtilsMessengerCallbackDataEXT;
                                                                 aUserData:PVkVoid):TVkBool32; {$ifdef Windows}stdcall;{$else}{$ifdef Android}{$if defined(fpc) and defined(cpuarm)}hardfloat;{$else}cdecl;{$ifend}{$else}cdecl;{$endif}{$endif}
begin
 result:=TPasLLMVulkanInstance(aUserData).DebugUtilsMessengerCallback(TVkDebugUtilsMessageSeverityFlagsEXT(aMessageSeverity),aMessageTypes,aCallbackData);
end;

{ TPasLLMVulkanInstance }

// Load the Vulkan entry points and enumerate available instance configuration.
constructor TPasLLMVulkanInstance.Create(const aApplicationName:TPasLLMRawByteString;
                                         const aApplicationVersion:TPasLLMUInt32;
                                         const aEngineName:TPasLLMRawByteString;
                                         const aEngineVersion:TPasLLMUInt32;
                                         const aAPIVersion:TPasLLMUInt32;
                                         const aValidation:boolean);
var Index,SubIndex:TPasLLMInt32;
    Count,SubCount:TPasLLMUInt32;
    LayerName:PVkChar;
    LayerProperties:TPasLLMVulkanLayerPropertiesArray;
    LayerProperty:PPasLLMVulkanAvailableLayer;
    SourceLayerProperty:PVkLayerProperties;
    ExtensionProperties:TPasLLMVulkanExtensionPropertiesArray;
    ExtensionProperty:PPasLLMVulkanAvailableExtension;
    SourceExtensionProperty:PVkExtensionProperties;
begin

 inherited Create;

 // The library and its global commands
 if not PasLLMVulkanLoadLibrary then begin
  raise EPasLLMVulkan.Create('The Vulkan library could not be loaded');
 end;

 // Resolve the global entry points from the Vulkan loader.
 if not LoadVulkanGlobalCommands then begin
  raise EPasLLMVulkan.Create('The global Vulkan commands could not be loaded');
 end;

 fVulkan:=vk;

 // Nothing created yet
 fApplicationName:=aApplicationName;
 fEngineName:=aEngineName;
 fAllocationCallbacks:=nil;
 fEnabledLayerNameStrings:=nil;
 fEnabledExtensionNameStrings:=nil;
 fRawEnabledLayerNameStrings:=nil;
 fRawEnabledExtensionNameStrings:=nil;
 fInstanceHandle:=VK_NULL_INSTANCE;
 fInstanceVulkan:=nil;
 fDebugUtilsMessengerEXT:=VK_NULL_HANDLE;
 fDebugUtilsMessageSeverities:=TVkDebugUtilsMessageSeverityFlagsEXT(VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) or
                               TVkDebugUtilsMessageSeverityFlagsEXT(VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT);
 fOnInstanceDebugUtilsMessengerCallback:=nil;
 fExtDebugUtilsEnabled:=false;
 fPortabilityEnumeration:=false;
 fSynchronizationValidation:=false;
 fCountDebugUtilsMessages:=0;
 fPhysicalDevices:=TPasLLMVulkanPhysicalDeviceList.Create(true);
 fAvailableLayerNames:=TStringList.Create;
 fAvailableExtensionNames:=TStringList.Create;
 fEnabledLayerNames:=TStringList.Create;
 fEnabledExtensionNames:=TStringList.Create;

 // The highest version of the loader, at least 1.1
 fLoaderAPIVersion:=VK_API_VERSION_1_0;

 if assigned(fVulkan.Commands.EnumerateInstanceVersion) then begin
  if fVulkan.EnumerateInstanceVersion(@fLoaderAPIVersion)<>VK_SUCCESS then begin
   fLoaderAPIVersion:=VK_API_VERSION_1_0;
  end;
 end;

 if (fLoaderAPIVersion and VK_API_VERSION_WITHOUT_PATCH_MASK)<VK_API_VERSION_1_1 then begin
  raise EPasLLMVulkan.Create('Vulkan 1.1 or newer is required, the loader offers '+string(PasLLMVulkanVersionToString(fLoaderAPIVersion)));
 end;

 // The application info, with the version asked for or the loader's, within 1.1 and 1.4
 FillChar(fApplicationInfo,SizeOf(TVkApplicationInfo),#0);
 fApplicationInfo.sType:=VK_STRUCTURE_TYPE_APPLICATION_INFO;
 fApplicationInfo.pNext:=nil;
 fApplicationInfo.pApplicationName:=PVkChar(fApplicationName);
 fApplicationInfo.applicationVersion:=aApplicationVersion;
 fApplicationInfo.pEngineName:=PVkChar(fEngineName);
 fApplicationInfo.engineVersion:=aEngineVersion;

 if aAPIVersion=0 then begin
  fApplicationInfo.apiVersion:=MinimumAPIVersion(fLoaderAPIVersion,VK_API_VERSION_1_4);
 end else begin
  fApplicationInfo.apiVersion:=MinimumAPIVersion(aAPIVersion,VK_API_VERSION_1_4);
 end;

 if fApplicationInfo.apiVersion<VK_API_VERSION_1_1 then begin
  fApplicationInfo.apiVersion:=VK_API_VERSION_1_1;
 end;

 // The layers
 LayerProperties:=nil;

 try

  fAvailableLayers:=nil;
  Count:=0;
  PasLLMVulkanCheckResult(fVulkan.EnumerateInstanceLayerProperties(@Count,nil),'vkEnumerateInstanceLayerProperties');

  if Count>0 then begin

   SetLength(LayerProperties,Count);
   SetLength(fAvailableLayers,Count);
   PasLLMVulkanCheckResult(fVulkan.EnumerateInstanceLayerProperties(@Count,@LayerProperties[0]),'vkEnumerateInstanceLayerProperties');
   SetLength(fAvailableLayers,Count);

   for Index:=0 to TPasLLMInt32(Count)-1 do begin
    LayerProperty:=@fAvailableLayers[Index];
    SourceLayerProperty:=@LayerProperties[Index];
    LayerProperty^.LayerName:=PVkChar(@SourceLayerProperty^.layerName[0]);
    LayerProperty^.SpecVersion:=SourceLayerProperty^.specVersion;
    LayerProperty^.ImplementationVersion:=SourceLayerProperty^.implementationVersion;
    LayerProperty^.Description:=PVkChar(@SourceLayerProperty^.description[0]);
    fAvailableLayerNames.Add(string(LayerProperty^.LayerName));
   end;

  end;

 finally
  LayerProperties:=nil;
 end;

 // The extensions of the implementation and of every layer
 ExtensionProperties:=nil;

 try

  fAvailableExtensions:=nil;
  Count:=0;

  for Index:=-1 to length(fAvailableLayers)-1 do begin

   if Index<0 then begin
    LayerName:=nil;
   end else begin
    LayerName:=PVkChar(fAvailableLayers[Index].LayerName);
   end;

   SubCount:=0;
   PasLLMVulkanCheckResult(fVulkan.EnumerateInstanceExtensionProperties(LayerName,@SubCount,nil),'vkEnumerateInstanceExtensionProperties');

   if SubCount>0 then begin

    if SubCount>TPasLLMUInt32(length(ExtensionProperties)) then begin
     SetLength(ExtensionProperties,SubCount);
    end;

    PasLLMVulkanCheckResult(fVulkan.EnumerateInstanceExtensionProperties(LayerName,@SubCount,@ExtensionProperties[0]),'vkEnumerateInstanceExtensionProperties');
    SetLength(fAvailableExtensions,Count+SubCount);

    for SubIndex:=0 to TPasLLMInt32(SubCount)-1 do begin

     ExtensionProperty:=@fAvailableExtensions[Count+TPasLLMUInt32(SubIndex)];
     ExtensionProperty^.LayerIndex:=Index;
     SourceExtensionProperty:=@ExtensionProperties[SubIndex];
     ExtensionProperty^.ExtensionName:=PVkChar(@SourceExtensionProperty^.extensionName[0]);
     ExtensionProperty^.SpecVersion:=SourceExtensionProperty^.specVersion;

     if fAvailableExtensionNames.IndexOf(string(ExtensionProperty^.ExtensionName))<0 then begin
      fAvailableExtensionNames.Add(string(ExtensionProperty^.ExtensionName));
     end;

    end;

    inc(Count,SubCount);

   end;

  end;

 finally
  ExtensionProperties:=nil;
 end;

 // Validation where the layer is installed, with the messenger to report through
 fValidation:=aValidation and (fAvailableLayerNames.IndexOf(PasLLMVulkanValidationLayerName)>=0);

 if fValidation then begin
  fEnabledLayerNames.Add(PasLLMVulkanValidationLayerName);

  if fAvailableExtensionNames.IndexOf(VK_EXT_DEBUG_UTILS_EXTENSION_NAME)>=0 then begin
   fEnabledExtensionNames.Add(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
  end;
 end;

 // Devices behind a portability layer, such as MoltenVK, are only listed when asked for
 if fAvailableExtensionNames.IndexOf(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)>=0 then begin
  fEnabledExtensionNames.Add(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
  fPortabilityEnumeration:=true;
 end;

end;

// Remove the debug messenger before destroying the Vulkan instance.
destructor TPasLLMVulkanInstance.Destroy;
begin

 if fDebugUtilsMessengerEXT<>VK_NULL_HANDLE then begin
  fInstanceVulkan.DestroyDebugUtilsMessengerEXT(fInstanceHandle,fDebugUtilsMessengerEXT,fAllocationCallbacks);
  fDebugUtilsMessengerEXT:=VK_NULL_HANDLE;
 end;

 FreeAndNil(fPhysicalDevices);

 if fInstanceHandle<>VK_NULL_INSTANCE then begin
  fVulkan.DestroyInstance(fInstanceHandle,fAllocationCallbacks);
  fInstanceHandle:=VK_NULL_INSTANCE;
 end;

 FreeAndNil(fInstanceVulkan);
 fApplicationName:='';
 fEngineName:='';
 FreeAndNil(fAvailableLayerNames);
 FreeAndNil(fAvailableExtensionNames);
 FreeAndNil(fEnabledLayerNames);
 FreeAndNil(fEnabledExtensionNames);
 fAvailableLayers:=nil;
 fAvailableExtensions:=nil;
 fEnabledLayerNameStrings:=nil;
 fRawEnabledLayerNameStrings:=nil;
 fEnabledExtensionNameStrings:=nil;
 fRawEnabledExtensionNameStrings:=nil;
 inherited Destroy;

end;

function TPasLLMVulkanInstance.GetAPIVersion:TPasLLMUInt32;
begin
 result:=fApplicationInfo.apiVersion;
end;

function TPasLLMVulkanInstance.GetAPIVersionString:TPasLLMRawByteString;
begin
 result:=PasLLMVulkanVersionToString(fApplicationInfo.apiVersion);
end;

procedure TPasLLMVulkanInstance.InitializeDebugUtilsMessengerCreateInfo;
begin
 FillChar(fDebugUtilsMessengerCreateInfoEXT,SizeOf(TVkDebugUtilsMessengerCreateInfoEXT),#0);
 fDebugUtilsMessengerCreateInfoEXT.sType:=VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
 fDebugUtilsMessengerCreateInfoEXT.messageSeverity:=fDebugUtilsMessageSeverities;
 fDebugUtilsMessengerCreateInfoEXT.messageType:=(TVkDebugUtilsMessageTypeFlagsEXT(VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT) or
                                                 TVkDebugUtilsMessageTypeFlagsEXT(VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT)) or
                                                TVkDebugUtilsMessageTypeFlagsEXT(VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT);
 fDebugUtilsMessengerCreateInfoEXT.pfnUserCallback:=PasLLMVulkanInstanceDebugUtilsMessengerCallbackFunction;
 fDebugUtilsMessengerCreateInfoEXT.pUserData:=self;
end;

// Create the Vulkan instance with its requested layers and extensions.
procedure TPasLLMVulkanInstance.Initialize;
var Index:TPasLLMInt32;
    InstanceCommands:PVulkanCommands;
    InstanceCreateInfo:TVkInstanceCreateInfo;
    ValidationFeatures:TVkValidationFeaturesEXT;
    ValidationFeatureEnable:TVkValidationFeatureEnableEXT;
    DebugUtilsMessengerCreateInfoEXT:TVkDebugUtilsMessengerCreateInfoEXT;
begin

 if fInstanceHandle=VK_NULL_INSTANCE then begin

  fExtDebugUtilsEnabled:=fEnabledExtensionNames.IndexOf(VK_EXT_DEBUG_UTILS_EXTENSION_NAME)>=0;

  // The names as C strings which live as long as the instance
  SetLength(fEnabledLayerNameStrings,fEnabledLayerNames.Count);
  SetLength(fRawEnabledLayerNameStrings,fEnabledLayerNames.Count);

  for Index:=0 to fEnabledLayerNames.Count-1 do begin
   fEnabledLayerNameStrings[Index]:=TPasLLMRawByteString(fEnabledLayerNames.Strings[Index]);
   fRawEnabledLayerNameStrings[Index]:=PVkChar(fEnabledLayerNameStrings[Index]);
  end;

  SetLength(fEnabledExtensionNameStrings,fEnabledExtensionNames.Count);
  SetLength(fRawEnabledExtensionNameStrings,fEnabledExtensionNames.Count);

  for Index:=0 to fEnabledExtensionNames.Count-1 do begin
   fEnabledExtensionNameStrings[Index]:=TPasLLMRawByteString(fEnabledExtensionNames.Strings[Index]);
   fRawEnabledExtensionNameStrings[Index]:=PVkChar(fEnabledExtensionNameStrings[Index]);
  end;

  // The create info
  FillChar(InstanceCreateInfo,SizeOf(TVkInstanceCreateInfo),#0);
  InstanceCreateInfo.sType:=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;

  if fPortabilityEnumeration then begin
   InstanceCreateInfo.flags:=TVkInstanceCreateFlags(VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR);
  end;

  if length(fEnabledLayerNameStrings)>0 then begin
   InstanceCreateInfo.enabledLayerCount:=length(fEnabledLayerNameStrings);
   InstanceCreateInfo.ppEnabledLayerNames:=@fRawEnabledLayerNameStrings[0];
  end;

  if length(fEnabledExtensionNameStrings)>0 then begin
   InstanceCreateInfo.enabledExtensionCount:=length(fEnabledExtensionNameStrings);
   InstanceCreateInfo.ppEnabledExtensionNames:=@fRawEnabledExtensionNameStrings[0];
  end;

  InstanceCreateInfo.pApplicationInfo:=@fApplicationInfo;

  // Synchronization validation, where asked for
  if fValidation and fSynchronizationValidation then begin
   FillChar(ValidationFeatures,SizeOf(TVkValidationFeaturesEXT),#0);
   ValidationFeatures.sType:=VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT;
   ValidationFeatureEnable:=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT;
   ValidationFeatures.enabledValidationFeatureCount:=1;
   ValidationFeatures.pEnabledValidationFeatures:=@ValidationFeatureEnable;
   ValidationFeatures.pNext:=InstanceCreateInfo.pNext;
   InstanceCreateInfo.pNext:=@ValidationFeatures;
  end;

  // The messenger rides along, so that the creation and the destruction of the instance report too
  if fExtDebugUtilsEnabled then begin
   InitializeDebugUtilsMessengerCreateInfo;
   DebugUtilsMessengerCreateInfoEXT:=fDebugUtilsMessengerCreateInfoEXT;
   DebugUtilsMessengerCreateInfoEXT.pNext:=InstanceCreateInfo.pNext;
   InstanceCreateInfo.pNext:=@DebugUtilsMessengerCreateInfoEXT;
  end;

  PasLLMVulkanCheckResult(fVulkan.CreateInstance(@InstanceCreateInfo,fAllocationCallbacks,@fInstanceHandle),'vkCreateInstance');

  // The commands of the instance
  GetMem(InstanceCommands,SizeOf(TVulkanCommands));

  try

   FillChar(InstanceCommands^,SizeOf(TVulkanCommands),#0);

   if LoadVulkanInstanceCommands(fVulkan.Commands.GetInstanceProcAddr,fInstanceHandle,InstanceCommands^) then begin
    fInstanceVulkan:=TVulkan.Create(InstanceCommands^);
   end else begin
    raise EPasLLMVulkan.Create('The Vulkan instance commands could not be loaded');
   end;

  finally
   FreeMem(InstanceCommands);
  end;

  if fExtDebugUtilsEnabled then begin
   InstallDebugUtilsMessengerCallback;
  end;

  EnumeratePhysicalDevices;

 end;

end;

// Enumerate physical devices and retain their queried properties.
procedure TPasLLMVulkanInstance.EnumeratePhysicalDevices;
var Index:TPasLLMInt32;
    Count:TPasLLMUInt32;
    PhysicalDevices:TPasLLMVulkanPhysicalDeviceHandleArray;
begin

 PhysicalDevices:=nil;

 try

  fPhysicalDevices.Clear;
  Count:=0;
  PasLLMVulkanCheckResult(fInstanceVulkan.EnumeratePhysicalDevices(fInstanceHandle,@Count,nil),'vkEnumeratePhysicalDevices');

  if Count>0 then begin

   SetLength(PhysicalDevices,Count);
   PasLLMVulkanCheckResult(fInstanceVulkan.EnumeratePhysicalDevices(fInstanceHandle,@Count,@PhysicalDevices[0]),'vkEnumeratePhysicalDevices');

   for Index:=0 to TPasLLMInt32(Count)-1 do begin
    fPhysicalDevices.Add(TPasLLMVulkanPhysicalDevice.Create(self,PhysicalDevices[Index],Index));
   end;

  end;

 finally
  PhysicalDevices:=nil;
 end;

end;

// Forward a Vulkan debug message to the application's message handler.
function TPasLLMVulkanInstance.DebugUtilsMessengerCallback(const aMessageSeverity:TVkDebugUtilsMessageSeverityFlagsEXT;
                                                           const aMessageTypes:TVkDebugUtilsMessageTypeFlagsEXT;
                                                           const aCallbackData:PVkDebugUtilsMessengerCallbackDataEXT):TVkBool32;
var MessageIDName,Message:TPasLLMRawByteString;
begin

 result:=VK_FALSE;

 try

  // Warnings and errors are counted
  if (aMessageSeverity and (TVkDebugUtilsMessageSeverityFlagsEXT(VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) or
                            TVkDebugUtilsMessageSeverityFlagsEXT(VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)))<>0 then begin
   TPasMPInterlocked.Increment(fCountDebugUtilsMessages);
  end;

  // The message as text to the callback
  if assigned(fOnInstanceDebugUtilsMessengerCallback) then begin

   MessageIDName:='';
   Message:='';

   if assigned(aCallbackData) then begin

    if assigned(aCallbackData^.pMessageIdName) then begin
     MessageIDName:=aCallbackData^.pMessageIdName;
    end;

    if assigned(aCallbackData^.pMessage) then begin
     Message:=aCallbackData^.pMessage;
    end;

   end;

   fOnInstanceDebugUtilsMessengerCallback(aMessageSeverity,aMessageTypes,MessageIDName,Message);

  end;

 except

  // Nothing may leave the callback into the driver
  result:=VK_FALSE;
 end;

end;

// Install the Vulkan callback for validation diagnostics.
procedure TPasLLMVulkanInstance.InstallDebugUtilsMessengerCallback;
begin
 if ((fDebugUtilsMessengerEXT=VK_NULL_HANDLE) and
    assigned(fInstanceVulkan)) and
    assigned(fInstanceVulkan.Commands.CreateDebugUtilsMessengerEXT) then begin
  InitializeDebugUtilsMessengerCreateInfo;
  PasLLMVulkanCheckResult(fInstanceVulkan.CreateDebugUtilsMessengerEXT(fInstanceHandle,@fDebugUtilsMessengerCreateInfoEXT,fAllocationCallbacks,@fDebugUtilsMessengerEXT),'vkCreateDebugUtilsMessengerEXT');
 end;
end;

// Select a physical device that meets the requested constraints.
function TPasLLMVulkanInstance.FindPhysicalDevice(const aIndex:TPasLLMInt32;const aName:TPasLLMRawByteString):TPasLLMVulkanPhysicalDevice;
var Index:TPasLLMInt32;
    PhysicalDevice:TPasLLMVulkanPhysicalDevice;
    Score,BestScore:TPasLLMUInt64;
begin

 result:=nil;

 if aIndex>=0 then begin

  // By index
  if aIndex<fPhysicalDevices.Count then begin
   PhysicalDevice:=fPhysicalDevices[aIndex];

   if PhysicalDevice.fUsable then begin
    result:=PhysicalDevice;
   end;
  end;

 end else if length(aName)>0 then begin

  // By a part of the name
  for Index:=0 to fPhysicalDevices.Count-1 do begin

   PhysicalDevice:=fPhysicalDevices[Index];

   if PhysicalDevice.fUsable and
      (Pos(UpperCase(string(aName)),UpperCase(string(PhysicalDevice.fDeviceName)))>0) then begin
    result:=PhysicalDevice;
    break;
   end;

  end;

 end else begin

  // The best one: the kind of device first, then its device-local memory
  BestScore:=0;

  for Index:=0 to fPhysicalDevices.Count-1 do begin

   PhysicalDevice:=fPhysicalDevices[Index];

   if PhysicalDevice.fUsable then begin

    case PhysicalDevice.fProperties.deviceType of
     VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:begin
      Score:=TPasLLMUInt64(4) shl 56;
     end;
     VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:begin
      Score:=TPasLLMUInt64(3) shl 56;
     end;
     VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:begin
      Score:=TPasLLMUInt64(2) shl 56;
     end;
     VK_PHYSICAL_DEVICE_TYPE_OTHER:begin
      Score:=TPasLLMUInt64(1) shl 56;
     end;
     else begin
      Score:=0;
     end;
    end;

    Score:=Score or (TPasLLMUInt64(PhysicalDevice.fDeviceLocalMemorySize shr 16) and TPasLLMUInt64($00ffffffffffffff));

    if (not assigned(result)) or (BestScore<Score) then begin
     result:=PhysicalDevice;
     BestScore:=Score;
    end;

   end;

  end;

 end;

end;

{ TPasLLMVulkanPhysicalDevice }

// Query the properties and queues of the selected physical device.
constructor TPasLLMVulkanPhysicalDevice.Create(const aInstance:TPasLLMVulkanInstance;const aPhysicalDevice:TVkPhysicalDevice;const aIndex:TPasLLMInt32);
var MemoryHeap:PVkMemoryHeap;
    QueueFamilyProperties:PVkQueueFamilyProperties;
    Index,SubIndex:TPasLLMInt32;
    Count,SubCount:TPasLLMUInt32;
    LayerName:PVkChar;
    LayerProperties:TPasLLMVulkanLayerPropertiesArray;
    LayerProperty:PPasLLMVulkanAvailableLayer;
    SourceLayerProperty:PVkLayerProperties;
    ExtensionProperties:TPasLLMVulkanExtensionPropertiesArray;
    ExtensionProperty:PPasLLMVulkanAvailableExtension;
    SourceExtensionProperty:PVkExtensionProperties;
begin

 inherited Create;

 fInstance:=aInstance;
 fPhysicalDeviceHandle:=aPhysicalDevice;
 fIndex:=aIndex;

 // The plain properties and the queue families
 fInstance.fInstanceVulkan.GetPhysicalDeviceProperties(fPhysicalDeviceHandle,@fProperties);
 fDeviceName:=PVkChar(@fProperties.deviceName[0]);
 fAPIVersion:=MinimumAPIVersion(fInstance.fApplicationInfo.apiVersion,fProperties.apiVersion);
 fInstance.fInstanceVulkan.GetPhysicalDeviceMemoryProperties(fPhysicalDeviceHandle,@fMemoryProperties);
 fQueueFamilyProperties:=nil;
 Count:=0;
 fInstance.fInstanceVulkan.GetPhysicalDeviceQueueFamilyProperties(fPhysicalDeviceHandle,@Count,nil);

 if Count>0 then begin
  SetLength(fQueueFamilyProperties,Count);
  fInstance.fInstanceVulkan.GetPhysicalDeviceQueueFamilyProperties(fPhysicalDeviceHandle,@Count,@fQueueFamilyProperties[0]);
  SetLength(fQueueFamilyProperties,Count);
 end;

 fAvailableLayerNames:=TStringList.Create;
 fAvailableExtensionNames:=TStringList.Create;

 // The device layers
 LayerProperties:=nil;

 try

  fAvailableLayers:=nil;
  Count:=0;
  PasLLMVulkanCheckResult(fInstance.fInstanceVulkan.EnumerateDeviceLayerProperties(fPhysicalDeviceHandle,@Count,nil),'vkEnumerateDeviceLayerProperties');

  if Count>0 then begin

   SetLength(LayerProperties,Count);
   PasLLMVulkanCheckResult(fInstance.fInstanceVulkan.EnumerateDeviceLayerProperties(fPhysicalDeviceHandle,@Count,@LayerProperties[0]),'vkEnumerateDeviceLayerProperties');
   SetLength(fAvailableLayers,Count);

   for Index:=0 to TPasLLMInt32(Count)-1 do begin
    LayerProperty:=@fAvailableLayers[Index];
    SourceLayerProperty:=@LayerProperties[Index];
    LayerProperty^.LayerName:=PVkChar(@SourceLayerProperty^.layerName[0]);
    LayerProperty^.SpecVersion:=SourceLayerProperty^.specVersion;
    LayerProperty^.ImplementationVersion:=SourceLayerProperty^.implementationVersion;
    LayerProperty^.Description:=PVkChar(@SourceLayerProperty^.description[0]);
    fAvailableLayerNames.Add(string(LayerProperty^.LayerName));
   end;

  end;

 finally
  LayerProperties:=nil;
 end;

 // The device extensions of the implementation and of every layer
 ExtensionProperties:=nil;

 try

  fAvailableExtensions:=nil;
  Count:=0;

  for Index:=-1 to length(fAvailableLayers)-1 do begin

   if Index<0 then begin
    LayerName:=nil;
   end else begin
    LayerName:=PVkChar(fAvailableLayers[Index].LayerName);
   end;

   SubCount:=0;
   PasLLMVulkanCheckResult(fInstance.fInstanceVulkan.EnumerateDeviceExtensionProperties(fPhysicalDeviceHandle,LayerName,@SubCount,nil),'vkEnumerateDeviceExtensionProperties');

   if SubCount>0 then begin

    if SubCount>TPasLLMUInt32(length(ExtensionProperties)) then begin
     SetLength(ExtensionProperties,SubCount);
    end;

    PasLLMVulkanCheckResult(fInstance.fInstanceVulkan.EnumerateDeviceExtensionProperties(fPhysicalDeviceHandle,LayerName,@SubCount,@ExtensionProperties[0]),'vkEnumerateDeviceExtensionProperties');
    SetLength(fAvailableExtensions,Count+SubCount);

    for SubIndex:=0 to TPasLLMInt32(SubCount)-1 do begin

     ExtensionProperty:=@fAvailableExtensions[Count+TPasLLMUInt32(SubIndex)];
     ExtensionProperty^.LayerIndex:=Index;
     SourceExtensionProperty:=@ExtensionProperties[SubIndex];
     ExtensionProperty^.ExtensionName:=PVkChar(@SourceExtensionProperty^.extensionName[0]);
     ExtensionProperty^.SpecVersion:=SourceExtensionProperty^.specVersion;

     if fAvailableExtensionNames.IndexOf(string(ExtensionProperty^.ExtensionName))<0 then begin
      fAvailableExtensionNames.Add(string(ExtensionProperty^.ExtensionName));
     end;

    end;

    inc(Count,SubCount);

   end;

  end;

 finally
  ExtensionProperties:=nil;
 end;

 // The feature chain, the properties around it and the cooperative matrix shapes
 QueryFeaturesAndProperties;
 QueryCooperativeMatrixProperties;

 // The device-local memory and whether the device is fit for compute at all
 fDeviceLocalMemorySize:=0;

 for Index:=0 to TPasLLMInt32(fMemoryProperties.memoryHeapCount)-1 do begin
  MemoryHeap:=@fMemoryProperties.memoryHeaps[Index];

  if (MemoryHeap^.flags and TVkMemoryHeapFlags(VK_MEMORY_HEAP_DEVICE_LOCAL_BIT))<>0 then begin
   inc(fDeviceLocalMemorySize,MemoryHeap^.size);
  end;
 end;

 fComputeQueueFamilyCount:=0;

 for Index:=0 to length(fQueueFamilyProperties)-1 do begin

  QueueFamilyProperties:=@fQueueFamilyProperties[Index];

  if ((QueueFamilyProperties^.queueFlags and TVkQueueFlags(VK_QUEUE_COMPUTE_BIT))<>0) and
     (QueueFamilyProperties^.queueCount>0) then begin
   inc(fComputeQueueFamilyCount);
  end;

 end;

 fUsable:=(fAPIVersion>=VK_API_VERSION_1_1) and (fComputeQueueFamilyCount>0);

end;

destructor TPasLLMVulkanPhysicalDevice.Destroy;
begin
 FreeAndNil(fAvailableLayerNames);
 FreeAndNil(fAvailableExtensionNames);
 fAvailableLayers:=nil;
 fAvailableExtensions:=nil;
 fQueueFamilyProperties:=nil;
 fCooperativeMatrixProperties:=nil;
 inherited Destroy;
end;

// Query the supported feature and property structures for the physical device.
procedure TPasLLMVulkanPhysicalDevice.QueryFeaturesAndProperties;
begin

 // Every structure cleared and typed, so that the ones not chained read as unsupported
 FillChar(fFeatures2,SizeOf(TVkPhysicalDeviceFeatures2),#0);
 fFeatures2.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
 FillChar(fProperties2,SizeOf(TVkPhysicalDeviceProperties2),#0);
 fProperties2.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
 FillChar(fVulkan11Features,SizeOf(TVkPhysicalDeviceVulkan11Features),#0);
 fVulkan11Features.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
 FillChar(fVulkan11Properties,SizeOf(TVkPhysicalDeviceVulkan11Properties),#0);
 fVulkan11Properties.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
 FillChar(fVulkan12Features,SizeOf(TVkPhysicalDeviceVulkan12Features),#0);
 fVulkan12Features.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
 FillChar(fVulkan12Properties,SizeOf(TVkPhysicalDeviceVulkan12Properties),#0);
 fVulkan12Properties.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;
 FillChar(fVulkan13Features,SizeOf(TVkPhysicalDeviceVulkan13Features),#0);
 fVulkan13Features.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
 FillChar(fVulkan13Properties,SizeOf(TVkPhysicalDeviceVulkan13Properties),#0);
 fVulkan13Properties.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
 FillChar(fVulkan14Features,SizeOf(TVkPhysicalDeviceVulkan14Features),#0);
 fVulkan14Features.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES;
 FillChar(fVulkan14Properties,SizeOf(TVkPhysicalDeviceVulkan14Properties),#0);
 fVulkan14Properties.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_PROPERTIES;
 FillChar(fShader16BitStorageFeaturesKHR,SizeOf(TVkPhysicalDevice16BitStorageFeatures),#0);
 fShader16BitStorageFeaturesKHR.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
 FillChar(fShader8BitStorageFeaturesKHR,SizeOf(TVkPhysicalDevice8BitStorageFeatures),#0);
 fShader8BitStorageFeaturesKHR.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
 FillChar(fShaderFloat16Int8FeaturesKHR,SizeOf(TVkPhysicalDeviceShaderFloat16Int8Features),#0);
 fShaderFloat16Int8FeaturesKHR.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
 FillChar(fTimelineSemaphoreFeaturesKHR,SizeOf(TVkPhysicalDeviceTimelineSemaphoreFeatures),#0);
 fTimelineSemaphoreFeaturesKHR.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
 FillChar(fVulkanMemoryModelFeaturesKHR,SizeOf(TVkPhysicalDeviceVulkanMemoryModelFeatures),#0);
 fVulkanMemoryModelFeaturesKHR.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
 FillChar(fSubgroupSizeControlFeaturesEXT,SizeOf(TVkPhysicalDeviceSubgroupSizeControlFeatures),#0);
 fSubgroupSizeControlFeaturesEXT.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
 FillChar(fMaintenance4FeaturesKHR,SizeOf(TVkPhysicalDeviceMaintenance4Features),#0);
 fMaintenance4FeaturesKHR.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES;
 FillChar(fShaderIntegerDotProductFeaturesKHR,SizeOf(TVkPhysicalDeviceShaderIntegerDotProductFeatures),#0);
 fShaderIntegerDotProductFeaturesKHR.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
 FillChar(fCooperativeMatrixFeaturesKHR,SizeOf(TVkPhysicalDeviceCooperativeMatrixFeaturesKHR),#0);
 fCooperativeMatrixFeaturesKHR.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
 FillChar(fShaderBFloat16FeaturesKHR,SizeOf(TVkPhysicalDeviceShaderBfloat16FeaturesKHR),#0);
 fShaderBFloat16FeaturesKHR.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR;
 FillChar(fSubgroupProperties,SizeOf(TVkPhysicalDeviceSubgroupProperties),#0);
 fSubgroupProperties.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
 FillChar(fMaintenance3Properties,SizeOf(TVkPhysicalDeviceMaintenance3Properties),#0);
 fMaintenance3Properties.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
 FillChar(fDriverPropertiesKHR,SizeOf(TVkPhysicalDeviceDriverProperties),#0);
 fDriverPropertiesKHR.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
 FillChar(fSubgroupSizeControlPropertiesEXT,SizeOf(TVkPhysicalDeviceSubgroupSizeControlProperties),#0);
 fSubgroupSizeControlPropertiesEXT.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
 FillChar(fMaintenance4PropertiesKHR,SizeOf(TVkPhysicalDeviceMaintenance4Properties),#0);
 fMaintenance4PropertiesKHR.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES;
 FillChar(fPushDescriptorPropertiesKHR,SizeOf(TVkPhysicalDevicePushDescriptorProperties),#0);
 fPushDescriptorPropertiesKHR.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES;
 FillChar(fCooperativeMatrixPropertiesKHR,SizeOf(TVkPhysicalDeviceCooperativeMatrixPropertiesKHR),#0);
 fCooperativeMatrixPropertiesKHR.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR;

 // Vulkan 1.1 and 1.2: the structures of the core versions from 1.2 on, the single ones before
 if fAPIVersion>=VK_API_VERSION_1_2 then begin
  fVulkan11Features.pNext:=fFeatures2.pNext;
  fFeatures2.pNext:=@fVulkan11Features;
  fVulkan12Features.pNext:=fFeatures2.pNext;
  fFeatures2.pNext:=@fVulkan12Features;
  fVulkan11Properties.pNext:=fProperties2.pNext;
  fProperties2.pNext:=@fVulkan11Properties;
  fVulkan12Properties.pNext:=fProperties2.pNext;
  fProperties2.pNext:=@fVulkan12Properties;
 end else begin

  fShader16BitStorageFeaturesKHR.pNext:=fFeatures2.pNext;
  fFeatures2.pNext:=@fShader16BitStorageFeaturesKHR;

  if HasExtension(VK_KHR_8BIT_STORAGE_EXTENSION_NAME) then begin
   fShader8BitStorageFeaturesKHR.pNext:=fFeatures2.pNext;
   fFeatures2.pNext:=@fShader8BitStorageFeaturesKHR;
  end;

  if HasExtension(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME) then begin
   fShaderFloat16Int8FeaturesKHR.pNext:=fFeatures2.pNext;
   fFeatures2.pNext:=@fShaderFloat16Int8FeaturesKHR;
  end;

  if HasExtension(VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME) then begin
   fTimelineSemaphoreFeaturesKHR.pNext:=fFeatures2.pNext;
   fFeatures2.pNext:=@fTimelineSemaphoreFeaturesKHR;
  end;

  if HasExtension(VK_KHR_VULKAN_MEMORY_MODEL_EXTENSION_NAME) then begin
   fVulkanMemoryModelFeaturesKHR.pNext:=fFeatures2.pNext;
   fFeatures2.pNext:=@fVulkanMemoryModelFeaturesKHR;
  end;

  fSubgroupProperties.pNext:=fProperties2.pNext;
  fProperties2.pNext:=@fSubgroupProperties;
  fMaintenance3Properties.pNext:=fProperties2.pNext;
  fProperties2.pNext:=@fMaintenance3Properties;

  if HasExtension(VK_KHR_DRIVER_PROPERTIES_EXTENSION_NAME) then begin
   fDriverPropertiesKHR.pNext:=fProperties2.pNext;
   fProperties2.pNext:=@fDriverPropertiesKHR;
  end;

 end;

 // Vulkan 1.3
 if fAPIVersion>=VK_API_VERSION_1_3 then begin
  fVulkan13Features.pNext:=fFeatures2.pNext;
  fFeatures2.pNext:=@fVulkan13Features;
  fVulkan13Properties.pNext:=fProperties2.pNext;
  fProperties2.pNext:=@fVulkan13Properties;
 end else begin

  if HasExtension(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME) then begin
   fSubgroupSizeControlFeaturesEXT.pNext:=fFeatures2.pNext;
   fFeatures2.pNext:=@fSubgroupSizeControlFeaturesEXT;
   fSubgroupSizeControlPropertiesEXT.pNext:=fProperties2.pNext;
   fProperties2.pNext:=@fSubgroupSizeControlPropertiesEXT;
  end;

  if HasExtension(VK_KHR_MAINTENANCE_4_EXTENSION_NAME) then begin
   fMaintenance4FeaturesKHR.pNext:=fFeatures2.pNext;
   fFeatures2.pNext:=@fMaintenance4FeaturesKHR;
   fMaintenance4PropertiesKHR.pNext:=fProperties2.pNext;
   fProperties2.pNext:=@fMaintenance4PropertiesKHR;
  end;

  if HasExtension(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME) then begin
   fShaderIntegerDotProductFeaturesKHR.pNext:=fFeatures2.pNext;
   fFeatures2.pNext:=@fShaderIntegerDotProductFeaturesKHR;
  end;

 end;

 // Vulkan 1.4, or push descriptors of their extension
 if fAPIVersion>=VK_API_VERSION_1_4 then begin
  fVulkan14Features.pNext:=fFeatures2.pNext;
  fFeatures2.pNext:=@fVulkan14Features;
  fVulkan14Properties.pNext:=fProperties2.pNext;
  fProperties2.pNext:=@fVulkan14Properties;
 end else if HasExtension(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) then begin
  fPushDescriptorPropertiesKHR.pNext:=fProperties2.pNext;
  fProperties2.pNext:=@fPushDescriptorPropertiesKHR;
 end;

 // The extensions of no core version
 if HasExtension(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) then begin
  fCooperativeMatrixFeaturesKHR.pNext:=fFeatures2.pNext;
  fFeatures2.pNext:=@fCooperativeMatrixFeaturesKHR;
  fCooperativeMatrixPropertiesKHR.pNext:=fProperties2.pNext;
  fProperties2.pNext:=@fCooperativeMatrixPropertiesKHR;
 end;

 if HasExtension(VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME) then begin
  fShaderBFloat16FeaturesKHR.pNext:=fFeatures2.pNext;
  fFeatures2.pNext:=@fShaderBFloat16FeaturesKHR;
 end;

 // The queries, where the device has Vulkan 1.1 at all
 if fAPIVersion>=VK_API_VERSION_1_1 then begin
  fInstance.fInstanceVulkan.GetPhysicalDeviceFeatures2(fPhysicalDeviceHandle,@fFeatures2);
  fInstance.fInstanceVulkan.GetPhysicalDeviceProperties2(fPhysicalDeviceHandle,@fProperties2);
 end else begin
  fInstance.fInstanceVulkan.GetPhysicalDeviceFeatures(fPhysicalDeviceHandle,@fFeatures2.features);
 end;

 fFeatures:=fFeatures2.features;

 // The answers of the core versions copied into the single structures, so that both read alike
 if fAPIVersion>=VK_API_VERSION_1_2 then begin
  fShader16BitStorageFeaturesKHR.storageBuffer16BitAccess:=fVulkan11Features.storageBuffer16BitAccess;
  fShader16BitStorageFeaturesKHR.uniformAndStorageBuffer16BitAccess:=fVulkan11Features.uniformAndStorageBuffer16BitAccess;
  fShader16BitStorageFeaturesKHR.storagePushConstant16:=fVulkan11Features.storagePushConstant16;
  fShader16BitStorageFeaturesKHR.storageInputOutput16:=fVulkan11Features.storageInputOutput16;
  fShader8BitStorageFeaturesKHR.storageBuffer8BitAccess:=fVulkan12Features.storageBuffer8BitAccess;
  fShader8BitStorageFeaturesKHR.uniformAndStorageBuffer8BitAccess:=fVulkan12Features.uniformAndStorageBuffer8BitAccess;
  fShader8BitStorageFeaturesKHR.storagePushConstant8:=fVulkan12Features.storagePushConstant8;
  fShaderFloat16Int8FeaturesKHR.shaderFloat16:=fVulkan12Features.shaderFloat16;
  fShaderFloat16Int8FeaturesKHR.shaderInt8:=fVulkan12Features.shaderInt8;
  fTimelineSemaphoreFeaturesKHR.timelineSemaphore:=fVulkan12Features.timelineSemaphore;
  fVulkanMemoryModelFeaturesKHR.vulkanMemoryModel:=fVulkan12Features.vulkanMemoryModel;
  fVulkanMemoryModelFeaturesKHR.vulkanMemoryModelDeviceScope:=fVulkan12Features.vulkanMemoryModelDeviceScope;
  fSubgroupProperties.subgroupSize:=fVulkan11Properties.subgroupSize;
  fSubgroupProperties.supportedStages:=fVulkan11Properties.subgroupSupportedStages;
  fSubgroupProperties.supportedOperations:=fVulkan11Properties.subgroupSupportedOperations;
  fSubgroupProperties.quadOperationsInAllStages:=fVulkan11Properties.subgroupQuadOperationsInAllStages;
  fMaintenance3Properties.maxPerSetDescriptors:=fVulkan11Properties.maxPerSetDescriptors;
  fMaintenance3Properties.maxMemoryAllocationSize:=fVulkan11Properties.maxMemoryAllocationSize;
  fDriverPropertiesKHR.driverID:=fVulkan12Properties.driverID;
  Move(fVulkan12Properties.driverName,fDriverPropertiesKHR.driverName,SizeOf(fDriverPropertiesKHR.driverName));
  Move(fVulkan12Properties.driverInfo,fDriverPropertiesKHR.driverInfo,SizeOf(fDriverPropertiesKHR.driverInfo));
  fDriverPropertiesKHR.conformanceVersion:=fVulkan12Properties.conformanceVersion;
 end;

 if fAPIVersion>=VK_API_VERSION_1_3 then begin
  fSubgroupSizeControlFeaturesEXT.subgroupSizeControl:=fVulkan13Features.subgroupSizeControl;
  fSubgroupSizeControlFeaturesEXT.computeFullSubgroups:=fVulkan13Features.computeFullSubgroups;
  fMaintenance4FeaturesKHR.maintenance4:=fVulkan13Features.maintenance4;
  fShaderIntegerDotProductFeaturesKHR.shaderIntegerDotProduct:=fVulkan13Features.shaderIntegerDotProduct;
  fSubgroupSizeControlPropertiesEXT.minSubgroupSize:=fVulkan13Properties.minSubgroupSize;
  fSubgroupSizeControlPropertiesEXT.maxSubgroupSize:=fVulkan13Properties.maxSubgroupSize;
  fSubgroupSizeControlPropertiesEXT.maxComputeWorkgroupSubgroups:=fVulkan13Properties.maxComputeWorkgroupSubgroups;
  fSubgroupSizeControlPropertiesEXT.requiredSubgroupSizeStages:=fVulkan13Properties.requiredSubgroupSizeStages;
  fMaintenance4PropertiesKHR.maxBufferSize:=fVulkan13Properties.maxBufferSize;
 end;

 if fAPIVersion>=VK_API_VERSION_1_4 then begin
  fPushDescriptorPropertiesKHR.maxPushDescriptors:=fVulkan14Properties.maxPushDescriptors;
 end;

 // The summary
 fDriverName:=PVkChar(@fDriverPropertiesKHR.driverName[0]);
 fDriverInfo:=PVkChar(@fDriverPropertiesKHR.driverInfo[0]);
 fSubgroupSize:=fSubgroupProperties.subgroupSize;
 fSubgroupSupportedStages:=fSubgroupProperties.supportedStages;
 fSubgroupSupportedOperations:=fSubgroupProperties.supportedOperations;
 fMinSubgroupSize:=fSubgroupSizeControlPropertiesEXT.minSubgroupSize;
 fMaxSubgroupSize:=fSubgroupSizeControlPropertiesEXT.maxSubgroupSize;

 if fMinSubgroupSize=0 then begin
  fMinSubgroupSize:=fSubgroupSize;
 end;

 // Derive the subgroup limits exposed to the compute backend.
 if fMaxSubgroupSize=0 then begin
  fMaxSubgroupSize:=fSubgroupSize;
 end;

 fMaxComputeWorkgroupSubgroups:=fSubgroupSizeControlPropertiesEXT.maxComputeWorkgroupSubgroups;
 fRequiredSubgroupSizeStages:=fSubgroupSizeControlPropertiesEXT.requiredSubgroupSizeStages;
 fMaxMemoryAllocationSize:=fMaintenance3Properties.maxMemoryAllocationSize;
 fMaxBufferSize:=fMaintenance4PropertiesKHR.maxBufferSize;
 fMaxPushDescriptors:=fPushDescriptorPropertiesKHR.maxPushDescriptors;

 // The supported features
 fSupportedFeatures:=[];

 if fShader8BitStorageFeaturesKHR.storageBuffer8BitAccess<>VK_FALSE then begin
  Include(fSupportedFeatures,TPasLLMVulkanFeature.StorageBuffer8BitAccess);
 end;

 if fShader16BitStorageFeaturesKHR.storageBuffer16BitAccess<>VK_FALSE then begin
  Include(fSupportedFeatures,TPasLLMVulkanFeature.StorageBuffer16BitAccess);
 end;

 if fShaderFloat16Int8FeaturesKHR.shaderFloat16<>VK_FALSE then begin
  Include(fSupportedFeatures,TPasLLMVulkanFeature.ShaderFloat16);
 end;

 if fShaderFloat16Int8FeaturesKHR.shaderInt8<>VK_FALSE then begin
  Include(fSupportedFeatures,TPasLLMVulkanFeature.ShaderInt8);
 end;

 if fFeatures.shaderInt16<>VK_FALSE then begin
  Include(fSupportedFeatures,TPasLLMVulkanFeature.ShaderInt16);
 end;

 if fFeatures.shaderInt64<>VK_FALSE then begin
  Include(fSupportedFeatures,TPasLLMVulkanFeature.ShaderInt64);
 end;

 // Record subgroup execution and full-subgroup support.
 if fSubgroupSizeControlFeaturesEXT.subgroupSizeControl<>VK_FALSE then begin
  Include(fSupportedFeatures,TPasLLMVulkanFeature.SubgroupSizeControl);
 end;

 if fSubgroupSizeControlFeaturesEXT.computeFullSubgroups<>VK_FALSE then begin
  Include(fSupportedFeatures,TPasLLMVulkanFeature.ComputeFullSubgroups);
 end;

 if fTimelineSemaphoreFeaturesKHR.timelineSemaphore<>VK_FALSE then begin
  Include(fSupportedFeatures,TPasLLMVulkanFeature.TimelineSemaphore);
 end;

 if fMaintenance4FeaturesKHR.maintenance4<>VK_FALSE then begin
  Include(fSupportedFeatures,TPasLLMVulkanFeature.Maintenance4);
 end;

 // Record the arithmetic and memory-model feature bits.
 if fShaderIntegerDotProductFeaturesKHR.shaderIntegerDotProduct<>VK_FALSE then begin
  Include(fSupportedFeatures,TPasLLMVulkanFeature.ShaderIntegerDotProduct);
 end;

 if fVulkanMemoryModelFeaturesKHR.vulkanMemoryModel<>VK_FALSE then begin
  Include(fSupportedFeatures,TPasLLMVulkanFeature.VulkanMemoryModel);
 end;

 if (fCooperativeMatrixFeaturesKHR.cooperativeMatrix<>VK_FALSE) and
    ((fCooperativeMatrixPropertiesKHR.cooperativeMatrixSupportedStages and TVkShaderStageFlags(VK_SHADER_STAGE_COMPUTE_BIT))<>0) then begin
  Include(fSupportedFeatures,TPasLLMVulkanFeature.CooperativeMatrix);
 end;

 // Record support for the bfloat16 storage and arithmetic features.
 if fShaderBFloat16FeaturesKHR.shaderBFloat16Type<>VK_FALSE then begin
  Include(fSupportedFeatures,TPasLLMVulkanFeature.ShaderBFloat16Type);
 end;

 if fShaderBFloat16FeaturesKHR.shaderBFloat16DotProduct<>VK_FALSE then begin
  Include(fSupportedFeatures,TPasLLMVulkanFeature.ShaderBFloat16DotProduct);
 end;

 if fShaderBFloat16FeaturesKHR.shaderBFloat16CooperativeMatrix<>VK_FALSE then begin
  Include(fSupportedFeatures,TPasLLMVulkanFeature.ShaderBFloat16CooperativeMatrix);
 end;

 if fAPIVersion>=VK_API_VERSION_1_4 then begin
  if fVulkan14Features.pushDescriptor<>VK_FALSE then begin
   Include(fSupportedFeatures,TPasLLMVulkanFeature.PushDescriptor);
  end;
 end else if HasExtension(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) then begin
  Include(fSupportedFeatures,TPasLLMVulkanFeature.PushDescriptor);
 end;

end;

// Collect the cooperative matrix shapes and component types supported by the device.
procedure TPasLLMVulkanPhysicalDevice.QueryCooperativeMatrixProperties;
var Index:TPasLLMInt32;
    Count:TPasLLMUInt32;
    CooperativeMatrixProperties:PVkCooperativeMatrixPropertiesKHR;
begin

 fCooperativeMatrixProperties:=nil;

 if HasExtension(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) and
    assigned(fInstance.fInstanceVulkan.Commands.GetPhysicalDeviceCooperativeMatrixPropertiesKHR) then begin
  Count:=0;
  PasLLMVulkanCheckResult(fInstance.fInstanceVulkan.GetPhysicalDeviceCooperativeMatrixPropertiesKHR(fPhysicalDeviceHandle,@Count,nil),'vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR');

  if Count>0 then begin

   SetLength(fCooperativeMatrixProperties,Count);

   for Index:=0 to TPasLLMInt32(Count)-1 do begin
    CooperativeMatrixProperties:=@fCooperativeMatrixProperties[Index];
    FillChar(CooperativeMatrixProperties^,SizeOf(TVkCooperativeMatrixPropertiesKHR),#0);
    CooperativeMatrixProperties^.sType:=VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
   end;

   PasLLMVulkanCheckResult(fInstance.fInstanceVulkan.GetPhysicalDeviceCooperativeMatrixPropertiesKHR(fPhysicalDeviceHandle,@Count,@fCooperativeMatrixProperties[0]),'vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR');
   SetLength(fCooperativeMatrixProperties,Count);

  end;
 end;

end;

function TPasLLMVulkanPhysicalDevice.GetAPIVersionString:TPasLLMRawByteString;
begin
 result:=PasLLMVulkanVersionToString(fProperties.apiVersion);
end;

// Decode the vendor's packed Vulkan driver version into a display string.
function TPasLLMVulkanPhysicalDevice.GetDriverVersionString:TPasLLMRawByteString;
begin
 case fProperties.vendorID of
  $10de:begin
   // NVIDIA: 10 bits major, 8 bits minor, 8 bits secondary, 6 bits tertiary
   result:=TPasLLMRawByteString((((((IntToStr((fProperties.driverVersion shr 22) and $3ff)+'.')+
                                IntToStr((fProperties.driverVersion shr 14) and $ff))+'.')+
                                IntToStr((fProperties.driverVersion shr 6) and $ff))+'.')+
                                IntToStr(fProperties.driverVersion and $3f));
  end;
  else begin
   result:=PasLLMVulkanVersionToString(fProperties.driverVersion);
  end;
 end;
end;

function TPasLLMVulkanPhysicalDevice.GetDeviceTypeName:TPasLLMRawByteString;
begin
 case fProperties.deviceType of
  VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:begin
   result:='discrete GPU';
  end;
  VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:begin
   result:='integrated GPU';
  end;
  VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:begin
   result:='virtual GPU';
  end;
  VK_PHYSICAL_DEVICE_TYPE_CPU:begin
   result:='CPU';
  end;
  else begin
   result:='other';
  end;
 end;
end;

function TPasLLMVulkanPhysicalDevice.GetVendorName:TPasLLMRawByteString;
begin
 case fProperties.vendorID of
  $1002:begin
   result:='AMD';
  end;
  $1010:begin
   result:='ImgTec';
  end;
  $106b:begin
   result:='Apple';
  end;
  $10de:begin
   result:='NVIDIA';
  end;
  $13b5:begin
   result:='ARM';
  end;
  $5143:begin
   result:='Qualcomm';
  end;
  $8086:begin
   result:='Intel';
  end;
  $10005:begin
   result:='Mesa';
  end;
  else begin
   result:=TPasLLMRawByteString('0x'+LowerCase(IntToHex(fProperties.vendorID,4)));
  end;
 end;
end;

function TPasLLMVulkanPhysicalDevice.HasExtension(const aExtensionName:TPasLLMRawByteString):boolean;
begin
 result:=fAvailableExtensionNames.IndexOf(string(aExtensionName))>=0;
end;

// Select a compatible physical memory type for the requested flags.
function TPasLLMVulkanPhysicalDevice.GetMemoryType(const aTypeBits:TPasLLMUInt32;const aProperties:TVkMemoryPropertyFlags):TPasLLMUInt32;
var Index:TPasLLMUInt32;
    DeviceMemoryProperties:TVkPhysicalDeviceMemoryProperties;
begin

 result:=TPasLLMUInt32($ffffffff);
 fInstance.fInstanceVulkan.GetPhysicalDeviceMemoryProperties(fPhysicalDeviceHandle,@DeviceMemoryProperties);

 for Index:=0 to 31 do begin
  if (aTypeBits and (TPasLLMUInt32(1) shl Index))<>0 then begin
   if (DeviceMemoryProperties.MemoryTypes[Index].PropertyFlags and aProperties)=aProperties then begin
    result:=Index;
    exit;
   end;
  end;
 end;

end;

{ TPasLLMVulkanDeviceQueueCreateInfo }

constructor TPasLLMVulkanDeviceQueueCreateInfo.Create(const aQueueFamilyIndex:TPasLLMUInt32;const aQueuePriorities:array of TPasLLMFloat);
begin
 inherited Create;
 fQueueFamilyIndex:=aQueueFamilyIndex;
 fQueuePriorities:=nil;
 SetLength(fQueuePriorities,length(aQueuePriorities));
 if length(aQueuePriorities)>0 then begin
  Move(aQueuePriorities[0],fQueuePriorities[0],length(aQueuePriorities)*SizeOf(TPasLLMFloat));
 end;
end;

destructor TPasLLMVulkanDeviceQueueCreateInfo.Destroy;
begin
 fQueuePriorities:=nil;
 inherited Destroy;
end;

{ TPasLLMVulkanDevice }

// Select the physical device and prepare queues and device configuration.
constructor TPasLLMVulkanDevice.Create(const aInstance:TPasLLMVulkanInstance;const aPhysicalDevice:TPasLLMVulkanPhysicalDevice);
begin

 inherited Create;

 fInstance:=aInstance;

 // The physical device given, or the best one
 if assigned(aPhysicalDevice) then begin
  fPhysicalDevice:=aPhysicalDevice;
 end else begin
  fPhysicalDevice:=fInstance.FindPhysicalDevice(-1,'');
 end;

 if not assigned(fPhysicalDevice) then begin
  raise EPasLLMVulkan.Create('No suitable Vulkan device found');
 end;

 if not fPhysicalDevice.fUsable then begin
  raise EPasLLMVulkan.Create(('The Vulkan device "'+string(fPhysicalDevice.fDeviceName))+'" has no Vulkan 1.1 or no compute queue');
 end;

 // Nothing created yet
 fDeviceQueueCreateInfoList:=TPasLLMVulkanDeviceQueueCreateInfoList.Create(true);
 fDeviceQueueCreateInfos:=nil;
 fEnabledLayerNames:=TStringList.Create;
 fEnabledExtensionNames:=TStringList.Create;
 fEnabledLayerNameStrings:=nil;
 fEnabledExtensionNameStrings:=nil;
 fRawEnabledLayerNameStrings:=nil;
 fRawEnabledExtensionNameStrings:=nil;
 fRequestedFeatures:=PasLLMVulkanAllFeatures;
 fEnabledFeatures:=[];
 fAllocationCallbacks:=fInstance.fAllocationCallbacks;
 fDeviceHandle:=VK_NULL_HANDLE;
 fDeviceVulkan:=nil;
 fComputeQueueFamilyIndex:=-1;
 fTransferQueueFamilyIndex:=-1;
 fAllQueueFamilyIndices:=nil;
 fQueueFamilyQueues:=nil;
 fComputeQueue:=nil;
 fTransferQueue:=nil;
 fMemoryManager:=nil;
 fPushDescriptorSupport:=TPasLLMVulkanPushDescriptorSupport.None;
 fStagingBufferSize:=PasLLMVulkanDefaultStagingBufferSize;

end;

// Release the queues and destroy the logical device.
destructor TPasLLMVulkanDevice.Destroy;
var Index,SubIndex:TPasLLMInt32;
begin

 for Index:=0 to length(fQueueFamilyQueues)-1 do begin
  for SubIndex:=0 to length(fQueueFamilyQueues[Index])-1 do begin
   FreeAndNil(fQueueFamilyQueues[Index,SubIndex]);
  end;
 end;

 fQueueFamilyQueues:=nil;
 fComputeQueue:=nil;
 fTransferQueue:=nil;
 fAllQueueFamilyIndices:=nil;
 FreeAndNil(fMemoryManager);

 if fDeviceHandle<>VK_NULL_HANDLE then begin
  fDeviceVulkan.DestroyDevice(fDeviceHandle,fAllocationCallbacks);
  fDeviceHandle:=VK_NULL_HANDLE;
 end;

 FreeAndNil(fDeviceVulkan);
 fDeviceQueueCreateInfos:=nil;
 FreeAndNil(fDeviceQueueCreateInfoList);
 FreeAndNil(fEnabledLayerNames);
 FreeAndNil(fEnabledExtensionNames);
 fEnabledLayerNameStrings:=nil;
 fRawEnabledLayerNameStrings:=nil;
 fEnabledExtensionNameStrings:=nil;
 fRawEnabledExtensionNameStrings:=nil;
 inherited Destroy;

end;

// Reserve a queue with the requested family and priority.
procedure TPasLLMVulkanDevice.AddQueue(const aQueueFamilyIndex:TPasLLMUInt32;const aQueuePriorities:array of TPasLLMFloat);
var Index,OldCount:TPasLLMSizeInt;
    VulkanDeviceQueueCreateInfo:TPasLLMVulkanDeviceQueueCreateInfo;
begin

 if aQueueFamilyIndex<TPasLLMUInt32(length(fPhysicalDevice.fQueueFamilyProperties)) then begin

  VulkanDeviceQueueCreateInfo:=nil;

  for Index:=0 to fDeviceQueueCreateInfoList.Count-1 do begin
   if fDeviceQueueCreateInfoList[Index].fQueueFamilyIndex=aQueueFamilyIndex then begin
    VulkanDeviceQueueCreateInfo:=fDeviceQueueCreateInfoList[Index];
    break;
   end;
  end;

  if assigned(VulkanDeviceQueueCreateInfo) then begin
   if length(aQueuePriorities)>0 then begin
    OldCount:=length(VulkanDeviceQueueCreateInfo.fQueuePriorities);
    SetLength(VulkanDeviceQueueCreateInfo.fQueuePriorities,OldCount+length(aQueuePriorities));
    Move(aQueuePriorities[0],VulkanDeviceQueueCreateInfo.fQueuePriorities[OldCount],length(aQueuePriorities)*SizeOf(TPasLLMFloat));
   end;
  end else begin
   fDeviceQueueCreateInfoList.Add(TPasLLMVulkanDeviceQueueCreateInfo.Create(aQueueFamilyIndex,aQueuePriorities));
  end;

 end else begin
  raise EPasLLMVulkan.Create('Queue family index out of bounds');
 end;

end;

// Reserve queues from families that meet the requested flags.
procedure TPasLLMVulkanDevice.AddQueues;
var Index,Score,BestScore:TPasLLMInt32;
    QueueFamilyProperties:PVkQueueFamilyProperties;
begin

 // The compute family: timestamps first, then without graphics, so that it is the asynchronous one
 fComputeQueueFamilyIndex:=-1;
 BestScore:=-1;

 for Index:=0 to length(fPhysicalDevice.fQueueFamilyProperties)-1 do begin

  QueueFamilyProperties:=@fPhysicalDevice.fQueueFamilyProperties[Index];

  if ((QueueFamilyProperties^.queueFlags and TVkQueueFlags(VK_QUEUE_COMPUTE_BIT))<>0) and
     (QueueFamilyProperties^.queueCount>0) then begin
   Score:=0;

   if QueueFamilyProperties^.timestampValidBits>0 then begin
    inc(Score,2);
   end;

   if (QueueFamilyProperties^.queueFlags and TVkQueueFlags(VK_QUEUE_GRAPHICS_BIT))=0 then begin
    inc(Score);
   end;

   if BestScore<Score then begin
    BestScore:=Score;
    fComputeQueueFamilyIndex:=Index;
   end;
  end;

 end;

 if fComputeQueueFamilyIndex<0 then begin
  raise EPasLLMVulkan.Create('No compute queue family');
 end;

 AddQueue(fComputeQueueFamilyIndex,[1.0]);

 // The transfer family, where there is one of its own
 fTransferQueueFamilyIndex:=fComputeQueueFamilyIndex;

 for Index:=0 to length(fPhysicalDevice.fQueueFamilyProperties)-1 do begin

  QueueFamilyProperties:=@fPhysicalDevice.fQueueFamilyProperties[Index];

  if (((Index<>fComputeQueueFamilyIndex) and
     ((QueueFamilyProperties^.queueFlags and TVkQueueFlags(VK_QUEUE_TRANSFER_BIT))<>0)) and
     ((QueueFamilyProperties^.queueFlags and (TVkQueueFlags(VK_QUEUE_GRAPHICS_BIT) or TVkQueueFlags(VK_QUEUE_COMPUTE_BIT)))=0)) and
     (QueueFamilyProperties^.queueCount>0) then begin
   fTransferQueueFamilyIndex:=Index;
   AddQueue(fTransferQueueFamilyIndex,[1.0]);
   break;
  end;

 end;

end;

procedure TPasLLMVulkanDevice.AddEnabledExtension(const aExtensionName:TPasLLMRawByteString);
begin
 if fEnabledExtensionNames.IndexOf(string(aExtensionName))<0 then begin
  fEnabledExtensionNames.Add(string(aExtensionName));
 end;
end;

// Enable the supported features and extensions required by the device.
procedure TPasLLMVulkanDevice.ChooseFeaturesAndExtensions;
var APIVersion:TPasLLMUInt32;
begin

 APIVersion:=fPhysicalDevice.fAPIVersion;

 // What the device has of what was asked for, with the dependencies between the features
 fEnabledFeatures:=fPhysicalDevice.fSupportedFeatures*fRequestedFeatures;

 if not (TPasLLMVulkanFeature.SubgroupSizeControl in fEnabledFeatures) then begin
  Exclude(fEnabledFeatures,TPasLLMVulkanFeature.ComputeFullSubgroups);
 end;

 // Disable dependent features when their prerequisite is unavailable.
 if not (TPasLLMVulkanFeature.CooperativeMatrix in fEnabledFeatures) then begin
  Exclude(fEnabledFeatures,TPasLLMVulkanFeature.ShaderBFloat16CooperativeMatrix);
 end;

 // The extensions of the features where their core version is not there
 if APIVersion<VK_API_VERSION_1_2 then begin

  if TPasLLMVulkanFeature.StorageBuffer8BitAccess in fEnabledFeatures then begin
   AddEnabledExtension(VK_KHR_8BIT_STORAGE_EXTENSION_NAME);
  end;

  if (fEnabledFeatures*[TPasLLMVulkanFeature.ShaderFloat16,TPasLLMVulkanFeature.ShaderInt8])<>[] then begin
   AddEnabledExtension(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
  end;

  if TPasLLMVulkanFeature.TimelineSemaphore in fEnabledFeatures then begin
   AddEnabledExtension(VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME);
  end;

  if TPasLLMVulkanFeature.VulkanMemoryModel in fEnabledFeatures then begin
   AddEnabledExtension(VK_KHR_VULKAN_MEMORY_MODEL_EXTENSION_NAME);
  end;

 end;

 if APIVersion<VK_API_VERSION_1_3 then begin

  if TPasLLMVulkanFeature.SubgroupSizeControl in fEnabledFeatures then begin
   AddEnabledExtension(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
  end;

  if TPasLLMVulkanFeature.Maintenance4 in fEnabledFeatures then begin
   AddEnabledExtension(VK_KHR_MAINTENANCE_4_EXTENSION_NAME);
  end;

  if TPasLLMVulkanFeature.ShaderIntegerDotProduct in fEnabledFeatures then begin
   AddEnabledExtension(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
  end;

 end;

 if APIVersion<VK_API_VERSION_1_4 then begin
  if TPasLLMVulkanFeature.PushDescriptor in fEnabledFeatures then begin
   AddEnabledExtension(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
  end;
 end;

 if TPasLLMVulkanFeature.CooperativeMatrix in fEnabledFeatures then begin
  AddEnabledExtension(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
 end;

 if (fEnabledFeatures*[TPasLLMVulkanFeature.ShaderBFloat16Type,
                       TPasLLMVulkanFeature.ShaderBFloat16DotProduct,
                       TPasLLMVulkanFeature.ShaderBFloat16CooperativeMatrix])<>[] then begin
  AddEnabledExtension(VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
 end;

 // A device behind a portability layer has to say that it knows
 if fPhysicalDevice.HasExtension(VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME) then begin
  AddEnabledExtension(VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME);
 end;

 // The feature structures, cleared and typed
 FillChar(fFeatures2,SizeOf(TVkPhysicalDeviceFeatures2),#0);
 fFeatures2.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
 FillChar(fVulkan11Features,SizeOf(TVkPhysicalDeviceVulkan11Features),#0);
 fVulkan11Features.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
 FillChar(fVulkan12Features,SizeOf(TVkPhysicalDeviceVulkan12Features),#0);
 fVulkan12Features.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
 FillChar(fVulkan13Features,SizeOf(TVkPhysicalDeviceVulkan13Features),#0);
 fVulkan13Features.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
 FillChar(fVulkan14Features,SizeOf(TVkPhysicalDeviceVulkan14Features),#0);
 fVulkan14Features.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES;
 FillChar(fShader16BitStorageFeaturesKHR,SizeOf(TVkPhysicalDevice16BitStorageFeatures),#0);
 fShader16BitStorageFeaturesKHR.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
 FillChar(fShader8BitStorageFeaturesKHR,SizeOf(TVkPhysicalDevice8BitStorageFeatures),#0);
 fShader8BitStorageFeaturesKHR.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
 FillChar(fShaderFloat16Int8FeaturesKHR,SizeOf(TVkPhysicalDeviceShaderFloat16Int8Features),#0);
 fShaderFloat16Int8FeaturesKHR.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
 FillChar(fTimelineSemaphoreFeaturesKHR,SizeOf(TVkPhysicalDeviceTimelineSemaphoreFeatures),#0);
 fTimelineSemaphoreFeaturesKHR.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
 FillChar(fVulkanMemoryModelFeaturesKHR,SizeOf(TVkPhysicalDeviceVulkanMemoryModelFeatures),#0);
 fVulkanMemoryModelFeaturesKHR.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
 FillChar(fSubgroupSizeControlFeaturesEXT,SizeOf(TVkPhysicalDeviceSubgroupSizeControlFeatures),#0);
 fSubgroupSizeControlFeaturesEXT.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
 FillChar(fMaintenance4FeaturesKHR,SizeOf(TVkPhysicalDeviceMaintenance4Features),#0);
 fMaintenance4FeaturesKHR.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES;
 FillChar(fShaderIntegerDotProductFeaturesKHR,SizeOf(TVkPhysicalDeviceShaderIntegerDotProductFeatures),#0);
 fShaderIntegerDotProductFeaturesKHR.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
 FillChar(fCooperativeMatrixFeaturesKHR,SizeOf(TVkPhysicalDeviceCooperativeMatrixFeaturesKHR),#0);
 fCooperativeMatrixFeaturesKHR.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
 FillChar(fShaderBFloat16FeaturesKHR,SizeOf(TVkPhysicalDeviceShaderBfloat16FeaturesKHR),#0);
 fShaderBFloat16FeaturesKHR.sType:=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR;

 // The core features
 fFeatures2.features.shaderInt16:=VulkanBool(TPasLLMVulkanFeature.ShaderInt16 in fEnabledFeatures);
 fFeatures2.features.shaderInt64:=VulkanBool(TPasLLMVulkanFeature.ShaderInt64 in fEnabledFeatures);

 // Vulkan 1.1 and 1.2: the structures of the core versions from 1.2 on, the single ones before; a
 // structure of a core version and a single one of the same features must not be chained together
 if APIVersion>=VK_API_VERSION_1_2 then begin
  fVulkan11Features.storageBuffer16BitAccess:=VulkanBool(TPasLLMVulkanFeature.StorageBuffer16BitAccess in fEnabledFeatures);
  fVulkan12Features.storageBuffer8BitAccess:=VulkanBool(TPasLLMVulkanFeature.StorageBuffer8BitAccess in fEnabledFeatures);
  fVulkan12Features.shaderFloat16:=VulkanBool(TPasLLMVulkanFeature.ShaderFloat16 in fEnabledFeatures);
  fVulkan12Features.shaderInt8:=VulkanBool(TPasLLMVulkanFeature.ShaderInt8 in fEnabledFeatures);
  fVulkan12Features.timelineSemaphore:=VulkanBool(TPasLLMVulkanFeature.TimelineSemaphore in fEnabledFeatures);
  fVulkan12Features.vulkanMemoryModel:=VulkanBool(TPasLLMVulkanFeature.VulkanMemoryModel in fEnabledFeatures);
  fVulkan12Features.vulkanMemoryModelDeviceScope:=VulkanBool((TPasLLMVulkanFeature.VulkanMemoryModel in fEnabledFeatures) and
                                                             (fPhysicalDevice.fVulkanMemoryModelFeaturesKHR.vulkanMemoryModelDeviceScope<>VK_FALSE));
  fVulkan11Features.pNext:=fFeatures2.pNext;
  fFeatures2.pNext:=@fVulkan11Features;
  fVulkan12Features.pNext:=fFeatures2.pNext;
  fFeatures2.pNext:=@fVulkan12Features;
 end else begin

  if TPasLLMVulkanFeature.StorageBuffer16BitAccess in fEnabledFeatures then begin
   fShader16BitStorageFeaturesKHR.storageBuffer16BitAccess:=VK_TRUE;
   fShader16BitStorageFeaturesKHR.pNext:=fFeatures2.pNext;
   fFeatures2.pNext:=@fShader16BitStorageFeaturesKHR;
  end;

  if TPasLLMVulkanFeature.StorageBuffer8BitAccess in fEnabledFeatures then begin
   fShader8BitStorageFeaturesKHR.storageBuffer8BitAccess:=VK_TRUE;
   fShader8BitStorageFeaturesKHR.pNext:=fFeatures2.pNext;
   fFeatures2.pNext:=@fShader8BitStorageFeaturesKHR;
  end;

  if (fEnabledFeatures*[TPasLLMVulkanFeature.ShaderFloat16,TPasLLMVulkanFeature.ShaderInt8])<>[] then begin
   fShaderFloat16Int8FeaturesKHR.shaderFloat16:=VulkanBool(TPasLLMVulkanFeature.ShaderFloat16 in fEnabledFeatures);
   fShaderFloat16Int8FeaturesKHR.shaderInt8:=VulkanBool(TPasLLMVulkanFeature.ShaderInt8 in fEnabledFeatures);
   fShaderFloat16Int8FeaturesKHR.pNext:=fFeatures2.pNext;
   fFeatures2.pNext:=@fShaderFloat16Int8FeaturesKHR;
  end;

  if TPasLLMVulkanFeature.TimelineSemaphore in fEnabledFeatures then begin
   fTimelineSemaphoreFeaturesKHR.timelineSemaphore:=VK_TRUE;
   fTimelineSemaphoreFeaturesKHR.pNext:=fFeatures2.pNext;
   fFeatures2.pNext:=@fTimelineSemaphoreFeaturesKHR;
  end;

  if TPasLLMVulkanFeature.VulkanMemoryModel in fEnabledFeatures then begin
   fVulkanMemoryModelFeaturesKHR.vulkanMemoryModel:=VK_TRUE;
   fVulkanMemoryModelFeaturesKHR.vulkanMemoryModelDeviceScope:=fPhysicalDevice.fVulkanMemoryModelFeaturesKHR.vulkanMemoryModelDeviceScope;
   fVulkanMemoryModelFeaturesKHR.pNext:=fFeatures2.pNext;
   fFeatures2.pNext:=@fVulkanMemoryModelFeaturesKHR;
  end;

 end;

 // Vulkan 1.3
 if APIVersion>=VK_API_VERSION_1_3 then begin
  fVulkan13Features.subgroupSizeControl:=VulkanBool(TPasLLMVulkanFeature.SubgroupSizeControl in fEnabledFeatures);
  fVulkan13Features.computeFullSubgroups:=VulkanBool(TPasLLMVulkanFeature.ComputeFullSubgroups in fEnabledFeatures);
  fVulkan13Features.maintenance4:=VulkanBool(TPasLLMVulkanFeature.Maintenance4 in fEnabledFeatures);
  fVulkan13Features.shaderIntegerDotProduct:=VulkanBool(TPasLLMVulkanFeature.ShaderIntegerDotProduct in fEnabledFeatures);
  fVulkan13Features.pNext:=fFeatures2.pNext;
  fFeatures2.pNext:=@fVulkan13Features;
 end else begin

  if TPasLLMVulkanFeature.SubgroupSizeControl in fEnabledFeatures then begin
   fSubgroupSizeControlFeaturesEXT.subgroupSizeControl:=VK_TRUE;
   fSubgroupSizeControlFeaturesEXT.computeFullSubgroups:=VulkanBool(TPasLLMVulkanFeature.ComputeFullSubgroups in fEnabledFeatures);
   fSubgroupSizeControlFeaturesEXT.pNext:=fFeatures2.pNext;
   fFeatures2.pNext:=@fSubgroupSizeControlFeaturesEXT;
  end;

  if TPasLLMVulkanFeature.Maintenance4 in fEnabledFeatures then begin
   fMaintenance4FeaturesKHR.maintenance4:=VK_TRUE;
   fMaintenance4FeaturesKHR.pNext:=fFeatures2.pNext;
   fFeatures2.pNext:=@fMaintenance4FeaturesKHR;
  end;

  if TPasLLMVulkanFeature.ShaderIntegerDotProduct in fEnabledFeatures then begin
   fShaderIntegerDotProductFeaturesKHR.shaderIntegerDotProduct:=VK_TRUE;
   fShaderIntegerDotProductFeaturesKHR.pNext:=fFeatures2.pNext;
   fFeatures2.pNext:=@fShaderIntegerDotProductFeaturesKHR;
  end;

 end;

 // Vulkan 1.4
 if APIVersion>=VK_API_VERSION_1_4 then begin
  fVulkan14Features.pushDescriptor:=VulkanBool(TPasLLMVulkanFeature.PushDescriptor in fEnabledFeatures);
  fVulkan14Features.pNext:=fFeatures2.pNext;
  fFeatures2.pNext:=@fVulkan14Features;
 end;

 // The extensions of no core version
 if TPasLLMVulkanFeature.CooperativeMatrix in fEnabledFeatures then begin
  fCooperativeMatrixFeaturesKHR.cooperativeMatrix:=VK_TRUE;
  fCooperativeMatrixFeaturesKHR.pNext:=fFeatures2.pNext;
  fFeatures2.pNext:=@fCooperativeMatrixFeaturesKHR;
 end;

 if (fEnabledFeatures*[TPasLLMVulkanFeature.ShaderBFloat16Type,
                       TPasLLMVulkanFeature.ShaderBFloat16DotProduct,
                       TPasLLMVulkanFeature.ShaderBFloat16CooperativeMatrix])<>[] then begin
  fShaderBFloat16FeaturesKHR.shaderBFloat16Type:=VulkanBool(TPasLLMVulkanFeature.ShaderBFloat16Type in fEnabledFeatures);
  fShaderBFloat16FeaturesKHR.shaderBFloat16DotProduct:=VulkanBool(TPasLLMVulkanFeature.ShaderBFloat16DotProduct in fEnabledFeatures);
  fShaderBFloat16FeaturesKHR.shaderBFloat16CooperativeMatrix:=VulkanBool(TPasLLMVulkanFeature.ShaderBFloat16CooperativeMatrix in fEnabledFeatures);
  fShaderBFloat16FeaturesKHR.pNext:=fFeatures2.pNext;
  fFeatures2.pNext:=@fShaderBFloat16FeaturesKHR;
 end;

 // How push descriptors are recorded
 if TPasLLMVulkanFeature.PushDescriptor in fEnabledFeatures then begin
  if APIVersion>=VK_API_VERSION_1_4 then begin
   fPushDescriptorSupport:=TPasLLMVulkanPushDescriptorSupport.Core;
  end else begin
   fPushDescriptorSupport:=TPasLLMVulkanPushDescriptorSupport.KHR;
  end;
 end else begin
  fPushDescriptorSupport:=TPasLLMVulkanPushDescriptorSupport.None;
 end;

end;

// Create the logical device and acquire its selected queues.
procedure TPasLLMVulkanDevice.Initialize;
var Index,SubIndex,Count:TPasLLMInt32;
    DeviceQueueCreateInfo:PVkDeviceQueueCreateInfo;
    SourceDeviceQueueCreateInfo:TPasLLMVulkanDeviceQueueCreateInfo;
    DeviceCommands:PVulkanCommands;
    Queue:TVkQueue;
    Queues:PPasLLMVulkanQueues;
    QueueFamily:TPasLLMUInt32;
    DeviceCreateInfo:TVkDeviceCreateInfo;
    Found:boolean;
begin

 if fDeviceHandle=VK_NULL_HANDLE then begin

  // The queues, unless the caller chose them already
  if fDeviceQueueCreateInfoList.Count=0 then begin
   AddQueues;
  end;

  ChooseFeaturesAndExtensions;

  // The names as C strings which live as long as the device
  SetLength(fEnabledLayerNameStrings,fEnabledLayerNames.Count);
  SetLength(fRawEnabledLayerNameStrings,fEnabledLayerNames.Count);

  for Index:=0 to fEnabledLayerNames.Count-1 do begin
   fEnabledLayerNameStrings[Index]:=TPasLLMRawByteString(fEnabledLayerNames.Strings[Index]);
   fRawEnabledLayerNameStrings[Index]:=PVkChar(fEnabledLayerNameStrings[Index]);
  end;

  SetLength(fEnabledExtensionNameStrings,fEnabledExtensionNames.Count);
  SetLength(fRawEnabledExtensionNameStrings,fEnabledExtensionNames.Count);

  for Index:=0 to fEnabledExtensionNames.Count-1 do begin
   fEnabledExtensionNameStrings[Index]:=TPasLLMRawByteString(fEnabledExtensionNames.Strings[Index]);
   fRawEnabledExtensionNameStrings[Index]:=PVkChar(fEnabledExtensionNameStrings[Index]);
  end;

  // The queue create infos and the distinct queue families
  SetLength(fDeviceQueueCreateInfos,fDeviceQueueCreateInfoList.Count);
  SetLength(fAllQueueFamilyIndices,fDeviceQueueCreateInfoList.Count);
  Count:=0;

  for Index:=0 to fDeviceQueueCreateInfoList.Count-1 do begin

   SourceDeviceQueueCreateInfo:=fDeviceQueueCreateInfoList[Index];
   DeviceQueueCreateInfo:=@fDeviceQueueCreateInfos[Index];
   FillChar(DeviceQueueCreateInfo^,SizeOf(TVkDeviceQueueCreateInfo),#0);
   DeviceQueueCreateInfo^.sType:=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
   DeviceQueueCreateInfo^.queueFamilyIndex:=SourceDeviceQueueCreateInfo.fQueueFamilyIndex;
   DeviceQueueCreateInfo^.queueCount:=length(SourceDeviceQueueCreateInfo.fQueuePriorities);

   if DeviceQueueCreateInfo^.queueCount>0 then begin
    DeviceQueueCreateInfo^.pQueuePriorities:=@SourceDeviceQueueCreateInfo.fQueuePriorities[0];
   end;

   QueueFamily:=SourceDeviceQueueCreateInfo.fQueueFamilyIndex;
   Found:=false;

   for SubIndex:=0 to Count-1 do begin
    if fAllQueueFamilyIndices[SubIndex]=QueueFamily then begin
     Found:=true;
     break;
    end;
   end;

   if not Found then begin
    fAllQueueFamilyIndices[Count]:=QueueFamily;
    inc(Count);
   end;

  end;

  SetLength(fAllQueueFamilyIndices,Count);

  // The device, its features through the chain of fFeatures2
  FillChar(DeviceCreateInfo,SizeOf(TVkDeviceCreateInfo),#0);
  DeviceCreateInfo.sType:=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  DeviceCreateInfo.pNext:=@fFeatures2;

  if length(fDeviceQueueCreateInfos)>0 then begin
   DeviceCreateInfo.queueCreateInfoCount:=length(fDeviceQueueCreateInfos);
   DeviceCreateInfo.pQueueCreateInfos:=@fDeviceQueueCreateInfos[0];
  end;

  if length(fEnabledLayerNameStrings)>0 then begin
   DeviceCreateInfo.enabledLayerCount:=length(fEnabledLayerNameStrings);
   DeviceCreateInfo.ppEnabledLayerNames:=@fRawEnabledLayerNameStrings[0];
  end;

  if length(fEnabledExtensionNameStrings)>0 then begin
   DeviceCreateInfo.enabledExtensionCount:=length(fEnabledExtensionNameStrings);
   DeviceCreateInfo.ppEnabledExtensionNames:=@fRawEnabledExtensionNameStrings[0];
  end;

  DeviceCreateInfo.pEnabledFeatures:=nil;
  PasLLMVulkanCheckResult(fInstance.fInstanceVulkan.CreateDevice(fPhysicalDevice.fPhysicalDeviceHandle,@DeviceCreateInfo,fAllocationCallbacks,@fDeviceHandle),'vkCreateDevice');

  // The commands of the device
  GetMem(DeviceCommands,SizeOf(TVulkanCommands));

  try

   FillChar(DeviceCommands^,SizeOf(TVulkanCommands),#0);

   if LoadVulkanDeviceCommands(fInstance.fInstanceVulkan.Commands.GetDeviceProcAddr,fDeviceHandle,DeviceCommands^) then begin
    fDeviceVulkan:=TVulkan.Create(DeviceCommands^);
   end else begin
    raise EPasLLMVulkan.Create('The Vulkan device commands could not be loaded');
   end;

  finally
   FreeMem(DeviceCommands);
  end;

  // The queues
  SetLength(fQueueFamilyQueues,length(fPhysicalDevice.fQueueFamilyProperties));

  for Index:=0 to length(fDeviceQueueCreateInfos)-1 do begin

   DeviceQueueCreateInfo:=@fDeviceQueueCreateInfos[Index];
   Queues:=@fQueueFamilyQueues[DeviceQueueCreateInfo^.queueFamilyIndex];
   SetLength(Queues^,DeviceQueueCreateInfo^.queueCount);

   for SubIndex:=0 to TPasLLMInt32(DeviceQueueCreateInfo^.queueCount)-1 do begin
    fDeviceVulkan.GetDeviceQueue(fDeviceHandle,DeviceQueueCreateInfo^.queueFamilyIndex,SubIndex,@Queue);
    Queues^[SubIndex]:=TPasLLMVulkanQueue.Create(self,Queue,DeviceQueueCreateInfo^.queueFamilyIndex);
   end;

  end;

  if (fComputeQueueFamilyIndex>=0) and (length(fQueueFamilyQueues[fComputeQueueFamilyIndex])>0) then begin
   fComputeQueue:=fQueueFamilyQueues[fComputeQueueFamilyIndex,0];
  end else begin
   raise EPasLLMVulkan.Create('The compute queue could not be created');
  end;

  if (fTransferQueueFamilyIndex>=0) and (length(fQueueFamilyQueues[fTransferQueueFamilyIndex])>0) then begin
   fTransferQueue:=fQueueFamilyQueues[fTransferQueueFamilyIndex,0];
  end else begin
   fTransferQueueFamilyIndex:=fComputeQueueFamilyIndex;
   fTransferQueue:=fComputeQueue;
  end;

  // The memory manager, with dedicated allocations of Vulkan 1.1
  fMemoryManager:=TPasLLMVulkanDeviceMemoryManager.Create(fDeviceVulkan,
                                                          fDeviceHandle,
                                                          fPhysicalDevice.fMemoryProperties,
                                                          fPhysicalDevice.fProperties.limits,
                                                          true);

 end;

end;

procedure TPasLLMVulkanDevice.WaitIdle;
begin
 PasLLMVulkanCheckResult(fDeviceVulkan.DeviceWaitIdle(fDeviceHandle),'vkDeviceWaitIdle');
end;

function TPasLLMVulkanDevice.GetMaximumBufferSize:TVkDeviceSize;
begin
 result:=fPhysicalDevice.fMaxMemoryAllocationSize;
 if (result=0) or ((fPhysicalDevice.fMaxBufferSize>0) and (fPhysicalDevice.fMaxBufferSize<result)) then begin
  result:=fPhysicalDevice.fMaxBufferSize;
 end;
 if result=0 then begin
  result:=TVkDeviceSize($ffffffffffffffff);
 end;
end;

{ TPasLLMVulkanQueue }

constructor TPasLLMVulkanQueue.Create(const aDevice:TPasLLMVulkanDevice;const aQueue:TVkQueue;const aQueueFamilyIndex:TPasLLMUInt32);
var QueueFamilyProperties:PVkQueueFamilyProperties;
begin
 inherited Create;
 fDevice:=aDevice;
 fQueueHandle:=aQueue;
 fQueueFamilyIndex:=aQueueFamilyIndex;
 QueueFamilyProperties:=@fDevice.fPhysicalDevice.fQueueFamilyProperties[aQueueFamilyIndex];
 fQueueFlags:=QueueFamilyProperties^.queueFlags;
 fTimestampValidBits:=QueueFamilyProperties^.timestampValidBits;
 fLock:=TPasMPCriticalSection.Create;
end;

destructor TPasLLMVulkanQueue.Destroy;
begin
 FreeAndNil(fLock);
 inherited Destroy;
end;

function TPasLLMVulkanQueue.GetSupportsCompute:boolean;
begin
 result:=(fQueueFlags and TVkQueueFlags(VK_QUEUE_COMPUTE_BIT))<>0;
end;

// Submit the recorded work to the Vulkan queue.
procedure TPasLLMVulkanQueue.Submit(const aSubmitCount:TPasLLMUInt32;const aSubmits:PVkSubmitInfo;const aFence:TPasLLMVulkanFence);
var FenceHandle:TVkFence;
begin

 if assigned(aFence) then begin
  FenceHandle:=aFence.fFenceHandle;
 end else begin
  FenceHandle:=VK_NULL_HANDLE;
 end;

 fLock.Acquire;

 try
  PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.QueueSubmit(fQueueHandle,aSubmitCount,aSubmits,FenceHandle),'vkQueueSubmit');
 finally
  fLock.Release;
 end;

end;

procedure TPasLLMVulkanQueue.WaitIdle;
begin
 fLock.Acquire;
 try
  PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.QueueWaitIdle(fQueueHandle),'vkQueueWaitIdle');
 finally
  fLock.Release;
 end;
end;

{ TPasLLMVulkanCommandPool }

constructor TPasLLMVulkanCommandPool.Create(const aDevice:TPasLLMVulkanDevice;
                                            const aQueueFamilyIndex:TPasLLMUInt32;
                                            const aFlags:TVkCommandPoolCreateFlags);
var CommandPoolCreateInfo:TVkCommandPoolCreateInfo;
begin
 inherited Create;
 fDevice:=aDevice;
 fQueueFamilyIndex:=aQueueFamilyIndex;
 fFlags:=aFlags;
 fCommandPoolHandle:=VK_NULL_HANDLE;
 FillChar(CommandPoolCreateInfo,SizeOf(TVkCommandPoolCreateInfo),#0);
 CommandPoolCreateInfo.sType:=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
 CommandPoolCreateInfo.queueFamilyIndex:=fQueueFamilyIndex;
 CommandPoolCreateInfo.flags:=fFlags;
 PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.CreateCommandPool(fDevice.fDeviceHandle,@CommandPoolCreateInfo,fDevice.fAllocationCallbacks,@fCommandPoolHandle),'vkCreateCommandPool');
end;

destructor TPasLLMVulkanCommandPool.Destroy;
begin
 if fCommandPoolHandle<>VK_NULL_HANDLE then begin
  fDevice.fDeviceVulkan.DestroyCommandPool(fDevice.fDeviceHandle,fCommandPoolHandle,fDevice.fAllocationCallbacks);
  fCommandPoolHandle:=VK_NULL_HANDLE;
 end;
 inherited Destroy;
end;

{ TPasLLMVulkanCommandBuffer }

constructor TPasLLMVulkanCommandBuffer.Create(const aCommandPool:TPasLLMVulkanCommandPool;const aLevel:TVkCommandBufferLevel);
var CommandBufferAllocateInfo:TVkCommandBufferAllocateInfo;
begin
 inherited Create;
 fDevice:=aCommandPool.fDevice;
 fCommandPool:=aCommandPool;
 fLevel:=aLevel;
 fCommandBufferHandle:=VK_NULL_HANDLE;
 FillChar(CommandBufferAllocateInfo,SizeOf(TVkCommandBufferAllocateInfo),#0);
 CommandBufferAllocateInfo.sType:=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
 CommandBufferAllocateInfo.commandPool:=fCommandPool.fCommandPoolHandle;
 CommandBufferAllocateInfo.level:=aLevel;
 CommandBufferAllocateInfo.commandBufferCount:=1;
 PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.AllocateCommandBuffers(fDevice.fDeviceHandle,@CommandBufferAllocateInfo,@fCommandBufferHandle),'vkAllocateCommandBuffers');
end;

destructor TPasLLMVulkanCommandBuffer.Destroy;
begin
 if fCommandBufferHandle<>VK_NULL_HANDLE then begin
  fDevice.fDeviceVulkan.FreeCommandBuffers(fDevice.fDeviceHandle,fCommandPool.fCommandPoolHandle,1,@fCommandBufferHandle);
  fCommandBufferHandle:=VK_NULL_HANDLE;
 end;
 inherited Destroy;
end;

procedure TPasLLMVulkanCommandBuffer.BeginRecording(const aFlags:TVkCommandBufferUsageFlags);
var CommandBufferBeginInfo:TVkCommandBufferBeginInfo;
begin
 FillChar(CommandBufferBeginInfo,SizeOf(TVkCommandBufferBeginInfo),#0);
 CommandBufferBeginInfo.sType:=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
 CommandBufferBeginInfo.pNext:=nil;
 CommandBufferBeginInfo.flags:=aFlags;
 CommandBufferBeginInfo.pInheritanceInfo:=nil;
 PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.BeginCommandBuffer(fCommandBufferHandle,@CommandBufferBeginInfo),'vkBeginCommandBuffer');
end;

procedure TPasLLMVulkanCommandBuffer.EndRecording;
begin
 PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.EndCommandBuffer(fCommandBufferHandle),'vkEndCommandBuffer');
end;

procedure TPasLLMVulkanCommandBuffer.Reset(const aFlags:TVkCommandBufferResetFlags);
begin
 PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.ResetCommandBuffer(fCommandBufferHandle,aFlags),'vkResetCommandBuffer');
end;

procedure TPasLLMVulkanCommandBuffer.CmdBindPipeline(const aPipelineBindPoint:TVkPipelineBindPoint;const aPipeline:TVkPipeline);
begin
 fDevice.fDeviceVulkan.CmdBindPipeline(fCommandBufferHandle,aPipelineBindPoint,aPipeline);
end;

procedure TPasLLMVulkanCommandBuffer.CmdBindDescriptorSets(const aPipelineBindPoint:TVkPipelineBindPoint;
                                                           const aLayout:TVkPipelineLayout;
                                                           const aFirstSet:TPasLLMUInt32;
                                                           const aDescriptorSetCount:TPasLLMUInt32;
                                                           const aDescriptorSets:PVkDescriptorSet;
                                                           const aDynamicOffsetCount:TPasLLMUInt32;
                                                           const aDynamicOffsets:PVkUInt32);
begin
 fDevice.fDeviceVulkan.CmdBindDescriptorSets(fCommandBufferHandle,aPipelineBindPoint,aLayout,aFirstSet,aDescriptorSetCount,aDescriptorSets,aDynamicOffsetCount,aDynamicOffsets);
end;

procedure TPasLLMVulkanCommandBuffer.CmdPushDescriptorSet(const aPipelineBindPoint:TVkPipelineBindPoint;
                                                          const aLayout:TVkPipelineLayout;
                                                          const aSet:TPasLLMUInt32;
                                                          const aDescriptorWriteCount:TPasLLMUInt32;
                                                          const aDescriptorWrites:PVkWriteDescriptorSet);
begin
 case fDevice.fPushDescriptorSupport of
  TPasLLMVulkanPushDescriptorSupport.Core:begin
   fDevice.fDeviceVulkan.CmdPushDescriptorSet(fCommandBufferHandle,aPipelineBindPoint,aLayout,aSet,aDescriptorWriteCount,aDescriptorWrites);
  end;
  TPasLLMVulkanPushDescriptorSupport.KHR:begin
   fDevice.fDeviceVulkan.CmdPushDescriptorSetKHR(fCommandBufferHandle,aPipelineBindPoint,aLayout,aSet,aDescriptorWriteCount,aDescriptorWrites);
  end;
  else begin
   raise EPasLLMVulkan.Create('Push descriptors are not enabled on this device');
  end;
 end;
end;

procedure TPasLLMVulkanCommandBuffer.CmdPushConstants(const aLayout:TVkPipelineLayout;
                                                      const aStageFlags:TVkShaderStageFlags;
                                                      const aOffset:TPasLLMUInt32;
                                                      const aSize:TPasLLMUInt32;
                                                      const aValues:PVkVoid);
begin
 fDevice.fDeviceVulkan.CmdPushConstants(fCommandBufferHandle,aLayout,aStageFlags,aOffset,aSize,aValues);
end;

procedure TPasLLMVulkanCommandBuffer.CmdDispatch(const aX:TPasLLMUInt32;const aY:TPasLLMUInt32;const aZ:TPasLLMUInt32);
begin
 fDevice.fDeviceVulkan.CmdDispatch(fCommandBufferHandle,aX,aY,aZ);
end;

procedure TPasLLMVulkanCommandBuffer.CmdDispatchIndirect(const aBuffer:TVkBuffer;const aOffset:TVkDeviceSize);
begin
 fDevice.fDeviceVulkan.CmdDispatchIndirect(fCommandBufferHandle,aBuffer,aOffset);
end;

procedure TPasLLMVulkanCommandBuffer.CmdCopyBuffer(const aSourceBuffer:TVkBuffer;const aDestinationBuffer:TVkBuffer;const aRegionCount:TPasLLMUInt32;const aRegions:PVkBufferCopy);
begin
 fDevice.fDeviceVulkan.CmdCopyBuffer(fCommandBufferHandle,aSourceBuffer,aDestinationBuffer,aRegionCount,aRegions);
end;

procedure TPasLLMVulkanCommandBuffer.CmdUpdateBuffer(const aDestinationBuffer:TVkBuffer;const aDestinationOffset:TVkDeviceSize;const aDataSize:TVkDeviceSize;const aData:PVkVoid);
begin
 fDevice.fDeviceVulkan.CmdUpdateBuffer(fCommandBufferHandle,aDestinationBuffer,aDestinationOffset,aDataSize,aData);
end;

procedure TPasLLMVulkanCommandBuffer.CmdFillBuffer(const aDestinationBuffer:TVkBuffer;const aDestinationOffset:TVkDeviceSize;const aSize:TVkDeviceSize;const aData:TPasLLMUInt32);
begin
 fDevice.fDeviceVulkan.CmdFillBuffer(fCommandBufferHandle,aDestinationBuffer,aDestinationOffset,aSize,aData);
end;

procedure TPasLLMVulkanCommandBuffer.CmdPipelineBarrier(const aSourceStageMask:TVkPipelineStageFlags;
                                                        const aDestinationStageMask:TVkPipelineStageFlags;
                                                        const aDependencyFlags:TVkDependencyFlags;
                                                        const aMemoryBarrierCount:TPasLLMUInt32;
                                                        const aMemoryBarriers:PVkMemoryBarrier;
                                                        const aBufferMemoryBarrierCount:TPasLLMUInt32;
                                                        const aBufferMemoryBarriers:PVkBufferMemoryBarrier);
begin
 fDevice.fDeviceVulkan.CmdPipelineBarrier(fCommandBufferHandle,
                                          aSourceStageMask,
                                          aDestinationStageMask,
                                          aDependencyFlags,
                                          aMemoryBarrierCount,
                                          aMemoryBarriers,
                                          aBufferMemoryBarrierCount,
                                          aBufferMemoryBarriers,
                                          0,
                                          nil);
end;

procedure TPasLLMVulkanCommandBuffer.CmdResetQueryPool(const aQueryPool:TVkQueryPool;const aFirstQuery:TPasLLMUInt32;const aQueryCount:TPasLLMUInt32);
begin
 fDevice.fDeviceVulkan.CmdResetQueryPool(fCommandBufferHandle,aQueryPool,aFirstQuery,aQueryCount);
end;

procedure TPasLLMVulkanCommandBuffer.CmdWriteTimestamp(const aPipelineStage:TVkPipelineStageFlagBits;const aQueryPool:TVkQueryPool;const aQuery:TPasLLMUInt32);
begin
 fDevice.fDeviceVulkan.CmdWriteTimestamp(fCommandBufferHandle,aPipelineStage,aQueryPool,aQuery);
end;

procedure TPasLLMVulkanCommandBuffer.MetaCmdMemoryBarrier(const aSourceStageMask:TVkPipelineStageFlags;
                                                          const aDestinationStageMask:TVkPipelineStageFlags;
                                                          const aSourceAccessMask:TVkAccessFlags;
                                                          const aDestinationAccessMask:TVkAccessFlags);
var MemoryBarrier:TVkMemoryBarrier;
begin
 FillChar(MemoryBarrier,SizeOf(TVkMemoryBarrier),#0);
 MemoryBarrier.sType:=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
 MemoryBarrier.pNext:=nil;
 MemoryBarrier.srcAccessMask:=aSourceAccessMask;
 MemoryBarrier.dstAccessMask:=aDestinationAccessMask;
 CmdPipelineBarrier(aSourceStageMask,aDestinationStageMask,0,1,@MemoryBarrier,0,nil);
end;

procedure TPasLLMVulkanCommandBuffer.MetaCmdBufferMemoryBarrier(const aBuffer:TPasLLMVulkanBuffer;
                                                                const aSourceStageMask:TVkPipelineStageFlags;
                                                                const aDestinationStageMask:TVkPipelineStageFlags;
                                                                const aSourceAccessMask:TVkAccessFlags;
                                                                const aDestinationAccessMask:TVkAccessFlags;
                                                                const aOffset:TVkDeviceSize;
                                                                const aSize:TVkDeviceSize);
var BufferMemoryBarrier:TVkBufferMemoryBarrier;
begin
 FillChar(BufferMemoryBarrier,SizeOf(TVkBufferMemoryBarrier),#0);
 BufferMemoryBarrier.sType:=VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
 BufferMemoryBarrier.pNext:=nil;
 BufferMemoryBarrier.srcAccessMask:=aSourceAccessMask;
 BufferMemoryBarrier.dstAccessMask:=aDestinationAccessMask;
 BufferMemoryBarrier.srcQueueFamilyIndex:=VK_QUEUE_FAMILY_IGNORED;
 BufferMemoryBarrier.dstQueueFamilyIndex:=VK_QUEUE_FAMILY_IGNORED;
 BufferMemoryBarrier.buffer:=aBuffer.fBufferHandle;
 BufferMemoryBarrier.offset:=aOffset;
 BufferMemoryBarrier.size:=aSize;
 CmdPipelineBarrier(aSourceStageMask,aDestinationStageMask,0,0,nil,1,@BufferMemoryBarrier);
end;

// Bind the supplied storage buffers to the compute pipeline.
procedure TPasLLMVulkanCommandBuffer.MetaCmdPushStorageBuffers(const aPipelineLayout:TPasLLMVulkanPipelineLayout;
                                                               const aSet:TPasLLMUInt32;
                                                               const aBuffers:array of TPasLLMVulkanBuffer);
var Index:TPasLLMInt32;
    BufferInfos:TPasLLMVulkanDescriptorBufferInfoArray;
begin

 BufferInfos:=nil;

 try

  SetLength(BufferInfos,length(aBuffers));

  for Index:=0 to length(aBuffers)-1 do begin
   BufferInfos[Index].buffer:=aBuffers[Index].fBufferHandle;
   BufferInfos[Index].offset:=0;
   BufferInfos[Index].range:=TVkDeviceSize(VK_WHOLE_SIZE);
  end;

  MetaCmdPushStorageBufferInfos(aPipelineLayout,aSet,BufferInfos);

 finally
  BufferInfos:=nil;
 end;

end;

// Bind storage-buffer descriptors to the compute command buffer.
procedure TPasLLMVulkanCommandBuffer.MetaCmdPushStorageBufferInfos(const aPipelineLayout:TPasLLMVulkanPipelineLayout;
                                                                   const aSet:TPasLLMUInt32;
                                                                   const aBufferInfos:array of TVkDescriptorBufferInfo);
var Index:TPasLLMInt32;
    WriteDescriptorSets:TPasLLMVulkanWriteDescriptorSetArray;
    WriteDescriptorSet:PVkWriteDescriptorSet;
begin

 if length(aBufferInfos)>0 then begin

  WriteDescriptorSets:=nil;

  try

   SetLength(WriteDescriptorSets,length(aBufferInfos));

   for Index:=0 to length(aBufferInfos)-1 do begin
    WriteDescriptorSet:=@WriteDescriptorSets[Index];
    FillChar(WriteDescriptorSet^,SizeOf(TVkWriteDescriptorSet),#0);
    WriteDescriptorSet^.sType:=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    WriteDescriptorSet^.dstSet:=VK_NULL_HANDLE;
    WriteDescriptorSet^.dstBinding:=Index;
    WriteDescriptorSet^.dstArrayElement:=0;
    WriteDescriptorSet^.descriptorCount:=1;
    WriteDescriptorSet^.descriptorType:=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    WriteDescriptorSet^.pBufferInfo:=@aBufferInfos[Index];
   end;

   CmdPushDescriptorSet(VK_PIPELINE_BIND_POINT_COMPUTE,aPipelineLayout.fPipelineLayoutHandle,aSet,length(WriteDescriptorSets),@WriteDescriptorSets[0]);

  finally
   WriteDescriptorSets:=nil;
  end;

 end;

end;

// Submit the command buffer and synchronize with its signals and fences.
procedure TPasLLMVulkanCommandBuffer.Execute(const aQueue:TPasLLMVulkanQueue;
                                             const aWaitDestinationStageFlags:TVkPipelineStageFlags;
                                             const aWaitSemaphore:TPasLLMVulkanSemaphore;
                                             const aSignalSemaphore:TPasLLMVulkanSemaphore;
                                             const aFence:TPasLLMVulkanFence;
                                             const aDoWaitAndResetFence:boolean);
var SubmitInfo:TVkSubmitInfo;
    WaitDestinationStageFlags:TVkPipelineStageFlags;
begin

 if fLevel=VK_COMMAND_BUFFER_LEVEL_PRIMARY then begin

  WaitDestinationStageFlags:=aWaitDestinationStageFlags;
  FillChar(SubmitInfo,SizeOf(TVkSubmitInfo),#0);
  SubmitInfo.sType:=VK_STRUCTURE_TYPE_SUBMIT_INFO;
  SubmitInfo.pNext:=nil;

  if assigned(aWaitSemaphore) then begin
   SubmitInfo.waitSemaphoreCount:=1;
   SubmitInfo.pWaitSemaphores:=@aWaitSemaphore.fSemaphoreHandle;
   SubmitInfo.pWaitDstStageMask:=@WaitDestinationStageFlags;
  end;

  SubmitInfo.commandBufferCount:=1;
  SubmitInfo.pCommandBuffers:=@fCommandBufferHandle;

  if assigned(aSignalSemaphore) then begin
   SubmitInfo.signalSemaphoreCount:=1;
   SubmitInfo.pSignalSemaphores:=@aSignalSemaphore.fSemaphoreHandle;
  end;

  aQueue.Submit(1,@SubmitInfo,aFence);

  if assigned(aFence) and aDoWaitAndResetFence then begin
   aFence.WaitFor;
   aFence.Reset;
  end;

 end else begin
  raise EPasLLMVulkan.Create('Execute called from a non-primary command buffer');
 end;

end;

// Submit work using timeline semaphore values for synchronization.
procedure TPasLLMVulkanCommandBuffer.ExecuteTimeline(const aQueue:TPasLLMVulkanQueue;
                                                     const aWaitSemaphore:TPasLLMVulkanTimelineSemaphore;
                                                     const aWaitValue:TPasLLMUInt64;
                                                     const aWaitDestinationStageFlags:TVkPipelineStageFlags;
                                                     const aSignalSemaphore:TPasLLMVulkanTimelineSemaphore;
                                                     const aSignalValue:TPasLLMUInt64;
                                                     const aFence:TPasLLMVulkanFence);
var SubmitInfo:TVkSubmitInfo;
    TimelineSemaphoreSubmitInfo:TVkTimelineSemaphoreSubmitInfo;
    WaitDestinationStageFlags:TVkPipelineStageFlags;
    WaitValue,SignalValue:TPasLLMUInt64;
begin

 if fLevel=VK_COMMAND_BUFFER_LEVEL_PRIMARY then begin

  WaitDestinationStageFlags:=aWaitDestinationStageFlags;
  WaitValue:=aWaitValue;
  SignalValue:=aSignalValue;
  FillChar(TimelineSemaphoreSubmitInfo,SizeOf(TVkTimelineSemaphoreSubmitInfo),#0);
  TimelineSemaphoreSubmitInfo.sType:=VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
  FillChar(SubmitInfo,SizeOf(TVkSubmitInfo),#0);
  SubmitInfo.sType:=VK_STRUCTURE_TYPE_SUBMIT_INFO;
  SubmitInfo.pNext:=@TimelineSemaphoreSubmitInfo;

  if assigned(aWaitSemaphore) then begin
   SubmitInfo.waitSemaphoreCount:=1;
   SubmitInfo.pWaitSemaphores:=@aWaitSemaphore.fSemaphoreHandle;
   SubmitInfo.pWaitDstStageMask:=@WaitDestinationStageFlags;
   TimelineSemaphoreSubmitInfo.waitSemaphoreValueCount:=1;
   TimelineSemaphoreSubmitInfo.pWaitSemaphoreValues:=@WaitValue;
  end;

  SubmitInfo.commandBufferCount:=1;
  SubmitInfo.pCommandBuffers:=@fCommandBufferHandle;

  if assigned(aSignalSemaphore) then begin
   SubmitInfo.signalSemaphoreCount:=1;
   SubmitInfo.pSignalSemaphores:=@aSignalSemaphore.fSemaphoreHandle;
   TimelineSemaphoreSubmitInfo.signalSemaphoreValueCount:=1;
   TimelineSemaphoreSubmitInfo.pSignalSemaphoreValues:=@SignalValue;
  end;

  aQueue.Submit(1,@SubmitInfo,aFence);

 end else begin
  raise EPasLLMVulkan.Create('ExecuteTimeline called from a non-primary command buffer');
 end;

end;

{ TPasLLMVulkanFence }

constructor TPasLLMVulkanFence.Create(const aDevice:TPasLLMVulkanDevice;const aFlags:TVkFenceCreateFlags);
var FenceCreateInfo:TVkFenceCreateInfo;
begin
 inherited Create;
 fDevice:=aDevice;
 fFenceHandle:=VK_NULL_HANDLE;
 FillChar(FenceCreateInfo,SizeOf(TVkFenceCreateInfo),#0);
 FenceCreateInfo.sType:=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
 FenceCreateInfo.pNext:=nil;
 FenceCreateInfo.flags:=aFlags;
 PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.CreateFence(fDevice.fDeviceHandle,@FenceCreateInfo,fDevice.fAllocationCallbacks,@fFenceHandle),'vkCreateFence');
end;

destructor TPasLLMVulkanFence.Destroy;
begin
 if fFenceHandle<>VK_NULL_HANDLE then begin
  fDevice.fDeviceVulkan.DestroyFence(fDevice.fDeviceHandle,fFenceHandle,fDevice.fAllocationCallbacks);
  fFenceHandle:=VK_NULL_HANDLE;
 end;
 inherited Destroy;
end;

function TPasLLMVulkanFence.GetStatus:TVkResult;
begin
 result:=fDevice.fDeviceVulkan.GetFenceStatus(fDevice.fDeviceHandle,fFenceHandle);
end;

function TPasLLMVulkanFence.Reset:TVkResult;
begin
 result:=fDevice.fDeviceVulkan.ResetFences(fDevice.fDeviceHandle,1,@fFenceHandle);
 PasLLMVulkanCheckResult(result,'vkResetFences');
end;

// Reset the fence for the next submission.
class function TPasLLMVulkanFence.Reset(const aFences:array of TPasLLMVulkanFence):TVkResult;
var Index:TPasLLMInt32;
    Handles:TPasLLMVulkanFenceHandleArray;
begin

 result:=VK_SUCCESS;

 if length(aFences)>0 then begin

  Handles:=nil;

  try

   SetLength(Handles,length(aFences));

   for Index:=0 to length(aFences)-1 do begin
    Handles[Index]:=aFences[Index].fFenceHandle;
   end;

   result:=aFences[0].fDevice.fDeviceVulkan.ResetFences(aFences[0].fDevice.fDeviceHandle,length(aFences),@Handles[0]);

  finally
   Handles:=nil;
  end;

  PasLLMVulkanCheckResult(result,'vkResetFences');

 end;

end;

function TPasLLMVulkanFence.WaitFor(const aTimeOut:TPasLLMUInt64):TVkResult;
begin
 result:=fDevice.fDeviceVulkan.WaitForFences(fDevice.fDeviceHandle,1,@fFenceHandle,VK_TRUE,aTimeOut);
 PasLLMVulkanCheckResult(result,'vkWaitForFences');
end;

// Wait for the fence up to the configured timeout.
class function TPasLLMVulkanFence.WaitFor(const aFences:array of TPasLLMVulkanFence;const aWaitAll:boolean;const aTimeOut:TPasLLMUInt64):TVkResult;
var Index:TPasLLMInt32;
    Handles:TPasLLMVulkanFenceHandleArray;
begin

 result:=VK_SUCCESS;

 if length(aFences)>0 then begin

  Handles:=nil;

  try

   SetLength(Handles,length(aFences));

   for Index:=0 to length(aFences)-1 do begin
    Handles[Index]:=aFences[Index].fFenceHandle;
   end;

   result:=aFences[0].fDevice.fDeviceVulkan.WaitForFences(aFences[0].fDevice.fDeviceHandle,length(aFences),@Handles[0],VulkanBool(aWaitAll),aTimeOut);

  finally
   Handles:=nil;
  end;

  PasLLMVulkanCheckResult(result,'vkWaitForFences');

 end;

end;

{ TPasLLMVulkanSemaphore }

constructor TPasLLMVulkanSemaphore.Create(const aDevice:TPasLLMVulkanDevice;const aFlags:TVkSemaphoreCreateFlags);
var SemaphoreCreateInfo:TVkSemaphoreCreateInfo;
begin
 inherited Create;
 fDevice:=aDevice;
 fSemaphoreHandle:=VK_NULL_HANDLE;
 FillChar(SemaphoreCreateInfo,SizeOf(TVkSemaphoreCreateInfo),#0);
 SemaphoreCreateInfo.sType:=VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
 SemaphoreCreateInfo.pNext:=nil;
 SemaphoreCreateInfo.flags:=aFlags;
 PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.CreateSemaphore(fDevice.fDeviceHandle,@SemaphoreCreateInfo,fDevice.fAllocationCallbacks,@fSemaphoreHandle),'vkCreateSemaphore');
end;

destructor TPasLLMVulkanSemaphore.Destroy;
begin
 if fSemaphoreHandle<>VK_NULL_HANDLE then begin
  fDevice.fDeviceVulkan.DestroySemaphore(fDevice.fDeviceHandle,fSemaphoreHandle,fDevice.fAllocationCallbacks);
  fSemaphoreHandle:=VK_NULL_HANDLE;
 end;
 inherited Destroy;
end;

{ TPasLLMVulkanTimelineSemaphore }

// Create a timeline semaphore with the requested initial counter.
constructor TPasLLMVulkanTimelineSemaphore.Create(const aDevice:TPasLLMVulkanDevice;const aInitialValue:TPasLLMUInt64);
var SemaphoreCreateInfo:TVkSemaphoreCreateInfo;
    SemaphoreTypeCreateInfo:TVkSemaphoreTypeCreateInfo;
begin

 inherited Create;
 fDevice:=aDevice;
 fSemaphoreHandle:=VK_NULL_HANDLE;

 if not (TPasLLMVulkanFeature.TimelineSemaphore in fDevice.fEnabledFeatures) then begin
  raise EPasLLMVulkan.Create('Timeline semaphores are not enabled on this device');
 end;

 FillChar(SemaphoreTypeCreateInfo,SizeOf(TVkSemaphoreTypeCreateInfo),#0);
 SemaphoreTypeCreateInfo.sType:=VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
 SemaphoreTypeCreateInfo.pNext:=nil;
 SemaphoreTypeCreateInfo.semaphoreType:=VK_SEMAPHORE_TYPE_TIMELINE;
 SemaphoreTypeCreateInfo.initialValue:=aInitialValue;
 FillChar(SemaphoreCreateInfo,SizeOf(TVkSemaphoreCreateInfo),#0);
 SemaphoreCreateInfo.sType:=VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
 SemaphoreCreateInfo.pNext:=@SemaphoreTypeCreateInfo;
 SemaphoreCreateInfo.flags:=0;
 PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.CreateSemaphore(fDevice.fDeviceHandle,@SemaphoreCreateInfo,fDevice.fAllocationCallbacks,@fSemaphoreHandle),'vkCreateSemaphore');

end;

destructor TPasLLMVulkanTimelineSemaphore.Destroy;
begin
 if fSemaphoreHandle<>VK_NULL_HANDLE then begin
  fDevice.fDeviceVulkan.DestroySemaphore(fDevice.fDeviceHandle,fSemaphoreHandle,fDevice.fAllocationCallbacks);
  fSemaphoreHandle:=VK_NULL_HANDLE;
 end;
 inherited Destroy;
end;

function TPasLLMVulkanTimelineSemaphore.GetCounterValue:TPasLLMUInt64;
begin
 result:=0;
 if assigned(fDevice.fDeviceVulkan.Commands.GetSemaphoreCounterValue) then begin
  PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.GetSemaphoreCounterValue(fDevice.fDeviceHandle,fSemaphoreHandle,@result),'vkGetSemaphoreCounterValue');
 end else begin
  PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.GetSemaphoreCounterValueKHR(fDevice.fDeviceHandle,fSemaphoreHandle,@result),'vkGetSemaphoreCounterValueKHR');
 end;
end;

// Signal the supplied timeline value from the host.
procedure TPasLLMVulkanTimelineSemaphore.Signal(const aValue:TPasLLMUInt64);
var SignalInfo:TVkSemaphoreSignalInfo;
begin

 FillChar(SignalInfo,SizeOf(TVkSemaphoreSignalInfo),#0);
 SignalInfo.sType:=VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
 SignalInfo.pNext:=nil;
 SignalInfo.semaphore:=fSemaphoreHandle;
 SignalInfo.value:=aValue;

 if assigned(fDevice.fDeviceVulkan.Commands.SignalSemaphore) then begin
  PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.SignalSemaphore(fDevice.fDeviceHandle,@SignalInfo),'vkSignalSemaphore');
 end else begin
  PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.SignalSemaphoreKHR(fDevice.fDeviceHandle,@SignalInfo),'vkSignalSemaphoreKHR');
 end;

end;

// Wait for the timeline to reach the requested value.
function TPasLLMVulkanTimelineSemaphore.WaitFor(const aValue:TPasLLMUInt64;const aTimeOut:TPasLLMUInt64):TVkResult;
var WaitInfo:TVkSemaphoreWaitInfo;
    Value:TPasLLMUInt64;
begin

 Value:=aValue;
 FillChar(WaitInfo,SizeOf(TVkSemaphoreWaitInfo),#0);
 WaitInfo.sType:=VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
 WaitInfo.pNext:=nil;
 WaitInfo.flags:=0;
 WaitInfo.semaphoreCount:=1;
 WaitInfo.pSemaphores:=@fSemaphoreHandle;
 WaitInfo.pValues:=@Value;

 if assigned(fDevice.fDeviceVulkan.Commands.WaitSemaphores) then begin
  result:=fDevice.fDeviceVulkan.WaitSemaphores(fDevice.fDeviceHandle,@WaitInfo,aTimeOut);
 end else begin
  result:=fDevice.fDeviceVulkan.WaitSemaphoresKHR(fDevice.fDeviceHandle,@WaitInfo,aTimeOut);
 end;

 PasLLMVulkanCheckResult(result,'vkWaitSemaphores');

end;

{ TPasLLMVulkanBuffer }

// Create the Vulkan buffer and reserve compatible memory for its contents.
constructor TPasLLMVulkanBuffer.Create(const aDevice:TPasLLMVulkanDevice;
                                       const aSize:TVkDeviceSize;
                                       const aUsage:TVkBufferUsageFlags;
                                       const aSharingMode:TVkSharingMode;
                                       const aQueueFamilyIndices:array of TVkUInt32;
                                       const aMemoryRequiredPropertyFlags:TVkMemoryPropertyFlags;
                                       const aMemoryPreferredPropertyFlags:TVkMemoryPropertyFlags;
                                       const aMemoryAvoidPropertyFlags:TVkMemoryPropertyFlags;
                                       const aMemoryPreferredNotPropertyFlags:TVkMemoryPropertyFlags;
                                       const aMemoryRequiredHeapFlags:TVkMemoryHeapFlags;
                                       const aMemoryPreferredHeapFlags:TVkMemoryHeapFlags;
                                       const aMemoryAvoidHeapFlags:TVkMemoryHeapFlags;
                                       const aMemoryPreferredNotHeapFlags:TVkMemoryHeapFlags;
                                       const aBufferFlags:TPasLLMVulkanBufferFlags;
                                       const aAlignment:TVkDeviceSize;
                                       const aName:TPasLLMRawByteString);
var Index:TPasLLMInt32;
    BufferCreateInfo:TVkBufferCreateInfo;
    MemoryBlockFlags:TPasLLMVulkanDeviceMemoryBlockFlags;
    RequiresDedicatedAllocation,
    PrefersDedicatedAllocation:boolean;
begin

 inherited Create;
 fDevice:=aDevice;
 fSize:=aSize;
 fUsage:=aUsage;
 fBufferFlags:=aBufferFlags;
 fBufferHandle:=VK_NULL_HANDLE;
 fMemoryBlock:=nil;
 fQueueFamilyIndices:=nil;

 // A buffer larger than the device takes is refused before the driver is asked
 if (fSize=0) or (fSize>fDevice.GetMaximumBufferSize) then begin
  raise EPasLLMVulkan.Create((('Vulkan buffer size '+IntToStr(fSize))+' is outside 1..')+IntToStr(fDevice.GetMaximumBufferSize));
 end;

 // The queue families of a shared buffer
 if length(aQueueFamilyIndices)>0 then begin

  fCountQueueFamilyIndices:=length(aQueueFamilyIndices);
  SetLength(fQueueFamilyIndices,fCountQueueFamilyIndices);

  for Index:=0 to fCountQueueFamilyIndices-1 do begin
   fQueueFamilyIndices[Index]:=aQueueFamilyIndices[Index];
  end;

 end else begin
  fCountQueueFamilyIndices:=0;
 end;

 FillChar(BufferCreateInfo,SizeOf(TVkBufferCreateInfo),#0);
 BufferCreateInfo.sType:=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
 BufferCreateInfo.size:=fSize;
 BufferCreateInfo.usage:=aUsage;
 BufferCreateInfo.sharingMode:=aSharingMode;

 if fCountQueueFamilyIndices>0 then begin
  BufferCreateInfo.pQueueFamilyIndices:=@fQueueFamilyIndices[0];
  BufferCreateInfo.queueFamilyIndexCount:=fCountQueueFamilyIndices;
 end;

 // Create the Vulkan buffer and acquire its backing memory.
 try

  PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.CreateBuffer(fDevice.fDeviceHandle,@BufferCreateInfo,fDevice.fAllocationCallbacks,@fBufferHandle),'vkCreateBuffer');

  fMemoryRequirements:=fDevice.fMemoryManager.GetBufferMemoryRequirements(fBufferHandle,
                                                                          RequiresDedicatedAllocation,
                                                                          PrefersDedicatedAllocation);

  // The block flags from the buffer flags and the driver's wish for a memory object of its own
  MemoryBlockFlags:=[];

  if TPasLLMVulkanBufferFlag.PersistentMapped in fBufferFlags then begin
   Include(MemoryBlockFlags,TPasLLMVulkanDeviceMemoryBlockFlag.PersistentMapped);
  end;

  if TPasLLMVulkanBufferFlag.PersistentMappedIfPossible in fBufferFlags then begin
   Include(MemoryBlockFlags,TPasLLMVulkanDeviceMemoryBlockFlag.PersistentMappedIfPossibe);
  end;

  if TPasLLMVulkanBufferFlag.OwnSingleMemoryChunk in fBufferFlags then begin
   Include(MemoryBlockFlags,TPasLLMVulkanDeviceMemoryBlockFlag.OwnSingleMemoryChunk);
  end;

  if RequiresDedicatedAllocation or
     (TPasLLMVulkanBufferFlag.DedicatedAllocation in fBufferFlags) then begin
   Include(fBufferFlags,TPasLLMVulkanBufferFlag.DedicatedAllocation);
   Include(MemoryBlockFlags,TPasLLMVulkanDeviceMemoryBlockFlag.DedicatedAllocation);
  end else if PrefersDedicatedAllocation or
              (TPasLLMVulkanBufferFlag.PreferDedicatedAllocation in fBufferFlags) then begin
   Include(fBufferFlags,TPasLLMVulkanBufferFlag.PreferDedicatedAllocation);
   Include(MemoryBlockFlags,TPasLLMVulkanDeviceMemoryBlockFlag.PreferDedicatedAllocation);
  end else begin
   fBufferFlags:=fBufferFlags-[TPasLLMVulkanBufferFlag.DedicatedAllocation,TPasLLMVulkanBufferFlag.PreferDedicatedAllocation];
  end;

  // A buffer with a memory object of its own describes exactly the range allocated for it: the driver
  // rounds the requirement up to the alignment, so the buffer is made as large as its allocation
  if fDevice.fMemoryManager.WouldUseDedicatedAllocation(MemoryBlockFlags,
                                                        fMemoryRequirements.size,
                                                        TPasLLMVulkanDeviceMemoryAllocationType.Buffer,
                                                        true) and
     (fMemoryRequirements.size<>fSize) then begin
   fDevice.fDeviceVulkan.DestroyBuffer(fDevice.fDeviceHandle,fBufferHandle,fDevice.fAllocationCallbacks);
   fBufferHandle:=VK_NULL_HANDLE;
   fSize:=fMemoryRequirements.size;
   BufferCreateInfo.size:=fSize;
   PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.CreateBuffer(fDevice.fDeviceHandle,@BufferCreateInfo,fDevice.fAllocationCallbacks,@fBufferHandle),'vkCreateBuffer');
   fMemoryRequirements:=fDevice.fMemoryManager.GetBufferMemoryRequirements(fBufferHandle,
                                                                           RequiresDedicatedAllocation,
                                                                           PrefersDedicatedAllocation);
  end;

  // The memory and the binding to it
  fMemoryBlock:=fDevice.fMemoryManager.AllocateMemoryBlock(MemoryBlockFlags,
                                                           fMemoryRequirements.size,
                                                           Max(fMemoryRequirements.alignment,aAlignment),
                                                           fMemoryRequirements.memoryTypeBits,
                                                           aMemoryRequiredPropertyFlags,
                                                           aMemoryPreferredPropertyFlags,
                                                           aMemoryAvoidPropertyFlags,
                                                           aMemoryPreferredNotPropertyFlags,
                                                           aMemoryRequiredHeapFlags,
                                                           aMemoryPreferredHeapFlags,
                                                           aMemoryAvoidHeapFlags,
                                                           aMemoryPreferredNotHeapFlags,
                                                           TPasLLMVulkanDeviceMemoryAllocationType.Buffer,
                                                           @fBufferHandle,
                                                           aName);
  fMemoryBlock.AssociatedObject:=self;
  Bind;

  // What the memory turned out to be
  Exclude(fBufferFlags,TPasLLMVulkanBufferFlag.PersistentMappedIfPossible);

  if TPasLLMVulkanDeviceMemoryChunkFlag.PersistentMapped in fMemoryBlock.MemoryChunk.MemoryChunkFlags then begin
   Include(fBufferFlags,TPasLLMVulkanBufferFlag.PersistentMapped);
  end;

  fMemoryPropertyFlags:=fMemoryBlock.MemoryChunk.MemoryPropertyFlags;

  fDescriptorBufferInfo.buffer:=fBufferHandle;
  fDescriptorBufferInfo.offset:=0;
  fDescriptorBufferInfo.range:=fSize;

 except
  if fBufferHandle<>VK_NULL_HANDLE then begin
   fDevice.fDeviceVulkan.DestroyBuffer(fDevice.fDeviceHandle,fBufferHandle,fDevice.fAllocationCallbacks);
   fBufferHandle:=VK_NULL_HANDLE;
  end;

  if assigned(fMemoryBlock) then begin
   fMemoryBlock.AssociatedObject:=nil;
   fDevice.fMemoryManager.FreeMemoryBlock(fMemoryBlock);
   fMemoryBlock:=nil;
  end;

  fQueueFamilyIndices:=nil;
  raise;
 end;

end;

constructor TPasLLMVulkanBuffer.Create(const aDevice:TPasLLMVulkanDevice;
                                       const aSize:TVkDeviceSize;
                                       const aUsage:TVkBufferUsageFlags;
                                       const aMemoryUsage:TPasLLMVulkanBufferMemoryUsage;
                                       const aBufferFlags:TPasLLMVulkanBufferFlags;
                                       const aName:TPasLLMRawByteString);
begin
 case aMemoryUsage of
  TPasLLMVulkanBufferMemoryUsage.Upload:begin
   // Host memory the device reads over the bus, without caching on the host, where there is such
   Create(aDevice,
          aSize,
          aUsage,
          VK_SHARING_MODE_EXCLUSIVE,
          [],
          TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) or TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
          0,
          0,
          TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) or TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_CACHED_BIT),
          0,
          0,
          0,
          0,
          aBufferFlags+[TPasLLMVulkanBufferFlag.PersistentMapped],
          0,
          aName);
  end;
  TPasLLMVulkanBufferMemoryUsage.ReadBack:begin
   // Host memory with caching on the host, for reading
   Create(aDevice,
          aSize,
          aUsage,
          VK_SHARING_MODE_EXCLUSIVE,
          [],
          TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT),
          TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_CACHED_BIT) or TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
          0,
          TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
          0,
          0,
          0,
          0,
          aBufferFlags+[TPasLLMVulkanBufferFlag.PersistentMapped],
          0,
          aName);
  end;
  TPasLLMVulkanBufferMemoryUsage.DeviceLocal:begin
   // Device memory, preferably not visible to the host, so that the window of resizable BAR stays free
   Create(aDevice,
          aSize,
          aUsage,
          VK_SHARING_MODE_EXCLUSIVE,
          [],
          TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
          0,
          0,
          TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT),
          0,
          0,
          0,
          0,
          aBufferFlags,
          0,
          aName);
  end;
  else begin
  end;
 end;
end;

// Destroy the Vulkan buffer and return its allocation to the device.
destructor TPasLLMVulkanBuffer.Destroy;
begin

 if fBufferHandle<>VK_NULL_HANDLE then begin
  fDevice.fDeviceVulkan.DestroyBuffer(fDevice.fDeviceHandle,fBufferHandle,fDevice.fAllocationCallbacks);
  fBufferHandle:=VK_NULL_HANDLE;
 end;

 if assigned(fMemoryBlock) then begin
  fMemoryBlock.AssociatedObject:=nil;
  fDevice.fMemoryManager.FreeMemoryBlock(fMemoryBlock);
  fMemoryBlock:=nil;
 end;

 fQueueFamilyIndices:=nil;
 inherited Destroy;

end;

procedure TPasLLMVulkanBuffer.Bind;
begin
 PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.BindBufferMemory(fDevice.fDeviceHandle,fBufferHandle,fMemoryBlock.MemoryChunk.Handle,fMemoryBlock.Offset),'vkBindBufferMemory');
end;

// Check the byte offset and length against the allocated buffer.
procedure TPasLLMVulkanBuffer.CheckRange(const aDataOffset:TVkDeviceSize;const aDataSize:TVkDeviceSize);
begin
 if (aDataOffset>fSize) or (aDataSize>(fSize-aDataOffset)) then begin
  raise EPasLLMVulkan.Create((((('Vulkan buffer range '+IntToStr(aDataOffset))+'+')+IntToStr(aDataSize))+' outside of the buffer size ')+IntToStr(fSize));
 end;
end;

// Make pending host writes visible to the device.
procedure TPasLLMVulkanBuffer.Flush(const aMappedMemory:pointer;const aDataOffset,aDataSize:TVkDeviceSize;const aForceFlush:boolean);
var DataSize,NonCoherentAtomSize:TVkDeviceSize;
begin

 if aForceFlush or VulkanIsNonCoherent(fMemoryPropertyFlags) then begin

  DataSize:=aDataSize;
  NonCoherentAtomSize:=fDevice.fPhysicalDevice.fProperties.limits.nonCoherentAtomSize;

  if NonCoherentAtomSize>0 then begin

   if (NonCoherentAtomSize and (NonCoherentAtomSize-1))=0 then begin
    if (DataSize and (NonCoherentAtomSize-1))<>0 then begin
     inc(DataSize,NonCoherentAtomSize-(DataSize and (NonCoherentAtomSize-1)));
    end;
   end else begin
    if (DataSize mod NonCoherentAtomSize)<>0 then begin
     inc(DataSize,NonCoherentAtomSize-(DataSize mod NonCoherentAtomSize));
    end;
   end;

   // Clamped against the rounded size: the rounding up to the atom size is what can reach past the end
   // of the allocation
   if (aDataOffset<fMemoryBlock.Size) and ((aDataOffset+DataSize)>fMemoryBlock.Size) then begin
    DataSize:=fMemoryBlock.Size-aDataOffset;
   end;

  end;

  fMemoryBlock.FlushMappedMemoryRange(aMappedMemory,DataSize);

 end;

end;

// Make completed device writes visible to the host.
procedure TPasLLMVulkanBuffer.Invalidate(const aMappedMemory:pointer;const aDataOffset,aDataSize:TVkDeviceSize;const aForceInvalidate:boolean);
var DataSize,NonCoherentAtomSize:TVkDeviceSize;
begin

 if aForceInvalidate or VulkanIsNonCoherent(fMemoryPropertyFlags) then begin

  DataSize:=aDataSize;
  NonCoherentAtomSize:=fDevice.fPhysicalDevice.fProperties.limits.nonCoherentAtomSize;

  if NonCoherentAtomSize>0 then begin

   if (NonCoherentAtomSize and (NonCoherentAtomSize-1))=0 then begin
    if (DataSize and (NonCoherentAtomSize-1))<>0 then begin
     inc(DataSize,NonCoherentAtomSize-(DataSize and (NonCoherentAtomSize-1)));
    end;
   end else begin
    if (DataSize mod NonCoherentAtomSize)<>0 then begin
     inc(DataSize,NonCoherentAtomSize-(DataSize mod NonCoherentAtomSize));
    end;
   end;

   if (aDataOffset<fMemoryBlock.Size) and ((aDataOffset+DataSize)>fMemoryBlock.Size) then begin
    DataSize:=fMemoryBlock.Size-aDataOffset;
   end;

  end;

  fMemoryBlock.InvalidateMappedMemoryRange(aMappedMemory,DataSize);

 end;

end;

// Borrow a suitable transfer buffer, or allocate one for the duration of the copy
function TPasLLMVulkanBuffer.TransferBuffer(const aReusable:TPasLLMVulkanBuffer;const aUsage:TVkBufferUsageFlags;const aMemoryUsage:TPasLLMVulkanBufferMemoryUsage;
                                           const aDataSize:TVkDeviceSize;out aChunkSize:TVkDeviceSize):TPasLLMVulkanBuffer;
begin

 aChunkSize:=Min(aDataSize,fDevice.fStagingBufferSize);

 if assigned(aReusable) then begin
  if (((aReusable=self) or (aReusable.Device<>fDevice)) or ((aReusable.fUsage and aUsage)<>aUsage)) or
     ((aReusable.MemoryPropertyFlags and TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))=0) then begin
   raise EPasLLMVulkan.Create('Invalid Vulkan staging buffer for this transfer');
  end;

  aChunkSize:=Min(aChunkSize,aReusable.Size);
 end;

 // All further copy offsets stay aligned to a word
 if aChunkSize<aDataSize then begin
  aChunkSize:=aChunkSize and (not TVkDeviceSize(3));

  if aChunkSize=0 then begin
   raise EPasLLMVulkan.Create('Vulkan staging buffer cannot hold a transfer word');
  end;
 end;

 if assigned(aReusable) then begin
  result:=aReusable;
 end else begin
  result:=TPasLLMVulkanBuffer.Create(fDevice,aChunkSize,aUsage,aMemoryUsage,[TPasLLMVulkanBufferFlag.OwnSingleMemoryChunk],'StagingBuffer');
 end;

end;

// Transfer host data into the Vulkan buffer.
procedure TPasLLMVulkanBuffer.UploadData(const aQueue:TPasLLMVulkanQueue;
                                         const aCommandBuffer:TPasLLMVulkanCommandBuffer;
                                         const aFence:TPasLLMVulkanFence;
                                         const aData;
                                         const aDataOffset:TVkDeviceSize;
                                         const aDataSize:TVkDeviceSize;
                                         const aUseTemporaryStagingBufferMode:TPasLLMVulkanBufferUseTemporaryStagingBufferMode;
                                         const aStagingBuffer:TPasLLMVulkanBuffer);
var StagingBuffer:TPasLLMVulkanBuffer;
    StagingMemory:pointer;
    StagingSize,Offset,Size:TVkDeviceSize;
    BufferCopy:TVkBufferCopy;
    DestinationStages:TVkPipelineStageFlags;
    DestinationAccesses:TVkAccessFlags;
begin

 if aDataSize=0 then begin
  exit;
 end;

 CheckRange(aDataOffset,aDataSize);

 if (aUseTemporaryStagingBufferMode=TPasLLMVulkanBufferUseTemporaryStagingBufferMode.Yes) or
    ((aUseTemporaryStagingBufferMode=TPasLLMVulkanBufferUseTemporaryStagingBufferMode.Automatic) and
     ((fMemoryPropertyFlags and TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))=0)) then begin

  // Who reads the data later: compute shaders and transfers, as far as the queue runs them
  DestinationStages:=TVkPipelineStageFlags(VK_PIPELINE_STAGE_TRANSFER_BIT);
  DestinationAccesses:=TVkAccessFlags(VK_ACCESS_TRANSFER_READ_BIT) or TVkAccessFlags(VK_ACCESS_TRANSFER_WRITE_BIT);

  if aQueue.GetSupportsCompute then begin
   DestinationStages:=DestinationStages or TVkPipelineStageFlags(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
   DestinationAccesses:=(DestinationAccesses or TVkAccessFlags(VK_ACCESS_SHADER_READ_BIT)) or TVkAccessFlags(VK_ACCESS_SHADER_WRITE_BIT);
  end;

  // Through a staging buffer, piece by piece
  StagingBuffer:=TransferBuffer(aStagingBuffer,TVkBufferUsageFlags(VK_BUFFER_USAGE_TRANSFER_SRC_BIT),TPasLLMVulkanBufferMemoryUsage.Upload,aDataSize,StagingSize);

  try

   StagingMemory:=StagingBuffer.fMemoryBlock.MapMemory;

   try

    if not assigned(StagingMemory) then begin
     raise EPasLLMVulkan.Create('Vulkan staging buffer map failed');
    end;

    Offset:=0;

    while Offset<aDataSize do begin

     // The piece into the staging buffer
     Size:=Min(aDataSize-Offset,StagingSize);
     Move(pointer(TPasLLMPtrUInt(TPasLLMPtrUInt(@aData)+TPasLLMPtrUInt(Offset)))^,StagingMemory^,Size);
     StagingBuffer.Flush(StagingMemory,0,Size);

     // Copied after what the queue did with the buffer before, and visible to what it does later
     BufferCopy.srcOffset:=0;
     BufferCopy.dstOffset:=aDataOffset+Offset;
     BufferCopy.size:=Size;
     aCommandBuffer.Reset(TVkCommandBufferResetFlags(VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT));
     aCommandBuffer.BeginRecording(TVkCommandBufferUsageFlags(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT));
     aCommandBuffer.MetaCmdBufferMemoryBarrier(self,
                                               DestinationStages,
                                               TVkPipelineStageFlags(VK_PIPELINE_STAGE_TRANSFER_BIT),
                                               DestinationAccesses and (TVkAccessFlags(VK_ACCESS_SHADER_WRITE_BIT) or TVkAccessFlags(VK_ACCESS_TRANSFER_WRITE_BIT)),
                                               TVkAccessFlags(VK_ACCESS_TRANSFER_WRITE_BIT),
                                               BufferCopy.dstOffset,
                                               Size);
     aCommandBuffer.CmdCopyBuffer(StagingBuffer.fBufferHandle,fBufferHandle,1,@BufferCopy);
     aCommandBuffer.MetaCmdBufferMemoryBarrier(self,
                                               TVkPipelineStageFlags(VK_PIPELINE_STAGE_TRANSFER_BIT),
                                               DestinationStages,
                                               TVkAccessFlags(VK_ACCESS_TRANSFER_WRITE_BIT),
                                               DestinationAccesses,
                                               BufferCopy.dstOffset,
                                               Size);
     aCommandBuffer.EndRecording;
     aCommandBuffer.Execute(aQueue,0,nil,nil,aFence,true);

     inc(Offset,Size);

    end;

   finally
    StagingBuffer.fMemoryBlock.UnmapMemory;
   end;

  finally
   if not assigned(aStagingBuffer) then begin
    FreeAndNil(StagingBuffer);
   end;
  end;

 end else if (fMemoryPropertyFlags and TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))<>0 then begin

  // Straight into the memory
  UpdateData(aData,aDataOffset,aDataSize,false);

 end else begin
  raise EPasLLMVulkan.Create('Vulkan buffer memory is not host visible');
 end;

end;

// Copy data out of the Vulkan buffer into host memory.
procedure TPasLLMVulkanBuffer.DownloadData(const aQueue:TPasLLMVulkanQueue;
                                           const aCommandBuffer:TPasLLMVulkanCommandBuffer;
                                           const aFence:TPasLLMVulkanFence;
                                           out aData;
                                           const aDataOffset:TVkDeviceSize;
                                           const aDataSize:TVkDeviceSize;
                                           const aUseTemporaryStagingBufferMode:TPasLLMVulkanBufferUseTemporaryStagingBufferMode;
                                           const aStagingBuffer:TPasLLMVulkanBuffer);
var StagingBuffer:TPasLLMVulkanBuffer;
    StagingMemory:pointer;
    StagingSize,Offset,Size:TVkDeviceSize;
    BufferCopy:TVkBufferCopy;
    SourceStages:TVkPipelineStageFlags;
    SourceAccesses:TVkAccessFlags;
begin

 if aDataSize=0 then begin
  exit;
 end;

 CheckRange(aDataOffset,aDataSize);

 if (aUseTemporaryStagingBufferMode=TPasLLMVulkanBufferUseTemporaryStagingBufferMode.Yes) or
    ((aUseTemporaryStagingBufferMode=TPasLLMVulkanBufferUseTemporaryStagingBufferMode.Automatic) and
     ((fMemoryPropertyFlags and TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))=0)) then begin

  // Who wrote the data before: compute shaders and transfers, as far as the queue runs them
  SourceStages:=TVkPipelineStageFlags(VK_PIPELINE_STAGE_TRANSFER_BIT);
  SourceAccesses:=TVkAccessFlags(VK_ACCESS_TRANSFER_WRITE_BIT);

  if aQueue.GetSupportsCompute then begin
   SourceStages:=SourceStages or TVkPipelineStageFlags(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
   SourceAccesses:=SourceAccesses or TVkAccessFlags(VK_ACCESS_SHADER_WRITE_BIT);
  end;

  // Through a staging buffer, piece by piece
  StagingBuffer:=TransferBuffer(aStagingBuffer,TVkBufferUsageFlags(VK_BUFFER_USAGE_TRANSFER_DST_BIT),TPasLLMVulkanBufferMemoryUsage.ReadBack,aDataSize,StagingSize);

  try

   StagingMemory:=StagingBuffer.fMemoryBlock.MapMemory;

   try

    if not assigned(StagingMemory) then begin
     raise EPasLLMVulkan.Create('Vulkan staging buffer map failed');
    end;

    Offset:=0;

    while Offset<aDataSize do begin

     // The piece copied after what the queue did with the buffer before, and made visible to the host
     Size:=Min(aDataSize-Offset,StagingSize);
     BufferCopy.srcOffset:=aDataOffset+Offset;
     BufferCopy.dstOffset:=0;
     BufferCopy.size:=Size;
     aCommandBuffer.Reset(TVkCommandBufferResetFlags(VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT));
     aCommandBuffer.BeginRecording(TVkCommandBufferUsageFlags(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT));
     aCommandBuffer.MetaCmdBufferMemoryBarrier(self,
                                               SourceStages,
                                               TVkPipelineStageFlags(VK_PIPELINE_STAGE_TRANSFER_BIT),
                                               SourceAccesses,
                                               TVkAccessFlags(VK_ACCESS_TRANSFER_READ_BIT),
                                               BufferCopy.srcOffset,
                                               Size);
     aCommandBuffer.CmdCopyBuffer(fBufferHandle,StagingBuffer.fBufferHandle,1,@BufferCopy);
     aCommandBuffer.MetaCmdBufferMemoryBarrier(StagingBuffer,
                                               TVkPipelineStageFlags(VK_PIPELINE_STAGE_TRANSFER_BIT),
                                               TVkPipelineStageFlags(VK_PIPELINE_STAGE_HOST_BIT),
                                               TVkAccessFlags(VK_ACCESS_TRANSFER_WRITE_BIT),
                                               TVkAccessFlags(VK_ACCESS_HOST_READ_BIT),
                                               0,
                                               Size);
     aCommandBuffer.EndRecording;
     aCommandBuffer.Execute(aQueue,0,nil,nil,aFence,true);

     // The piece out of the staging buffer
     StagingBuffer.Invalidate(StagingMemory,0,Size);
     Move(StagingMemory^,pointer(TPasLLMPtrUInt(TPasLLMPtrUInt(@aData)+TPasLLMPtrUInt(Offset)))^,Size);

     inc(Offset,Size);

    end;

   finally
    StagingBuffer.fMemoryBlock.UnmapMemory;
   end;

  finally
   if not assigned(aStagingBuffer) then begin
    FreeAndNil(StagingBuffer);
   end;
  end;

 end else if (fMemoryPropertyFlags and TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))<>0 then begin

  // Straight out of the memory
  FetchData(aData,aDataOffset,aDataSize);

 end else begin
  raise EPasLLMVulkan.Create('Vulkan buffer memory is not host visible');
 end;

end;

// Record a buffer update for the specified byte range.
procedure TPasLLMVulkanBuffer.UpdateData(const aData;
                                         const aDataOffset:TVkDeviceSize;
                                         const aDataSize:TVkDeviceSize;
                                         const aForceFlush:boolean);
var Memory:pointer;
begin

 CheckRange(aDataOffset,aDataSize);

 if (fMemoryPropertyFlags and TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))<>0 then begin

  Memory:=fMemoryBlock.MapMemory(aDataOffset,aDataSize);

  try
   if assigned(Memory) then begin
    Move(aData,Memory^,aDataSize);
    Flush(Memory,aDataOffset,aDataSize,aForceFlush);
   end else begin
    raise EPasLLMVulkan.Create('Vulkan buffer memory block map failed');
   end;
  finally
   fMemoryBlock.UnmapMemory;
  end;

 end else begin
  raise EPasLLMVulkan.Create('Vulkan buffer memory is not host visible');
 end;

end;

// Copy the requested buffer range into the destination.
procedure TPasLLMVulkanBuffer.FetchData(out aData;
                                        const aDataOffset:TVkDeviceSize;
                                        const aDataSize:TVkDeviceSize);
var Memory:pointer;
begin

 CheckRange(aDataOffset,aDataSize);

 if (fMemoryPropertyFlags and TVkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))<>0 then begin

  Memory:=fMemoryBlock.MapMemory(aDataOffset,aDataSize);

  try
   if assigned(Memory) then begin
    Invalidate(Memory,aDataOffset,aDataSize);
    Move(Memory^,aData,aDataSize);
   end else begin
    raise EPasLLMVulkan.Create('Vulkan buffer memory block map failed');
   end;
  finally
   fMemoryBlock.UnmapMemory;
  end;

 end else begin
  raise EPasLLMVulkan.Create('Vulkan buffer memory is not host visible');
 end;

end;

// Fill the requested Vulkan buffer range with the supplied value.
procedure TPasLLMVulkanBuffer.FillData(const aQueue:TPasLLMVulkanQueue;
                                       const aCommandBuffer:TPasLLMVulkanCommandBuffer;
                                       const aFence:TPasLLMVulkanFence;
                                       const aDataOffset:TVkDeviceSize;
                                       const aDataSize:TVkDeviceSize;
                                       const aValue:TPasLLMUInt32);
var Stages:TVkPipelineStageFlags;
    Accesses:TVkAccessFlags;
    DataSize:TVkDeviceSize;
begin

 // The range, VK_WHOLE_SIZE up to the end
 if aDataSize=TVkDeviceSize(VK_WHOLE_SIZE) then begin
  DataSize:=fSize-aDataOffset;
 end else begin
  DataSize:=aDataSize;
 end;

 CheckRange(aDataOffset,DataSize);

 if ((aDataOffset and 3)<>0) or ((aDataSize<>TVkDeviceSize(VK_WHOLE_SIZE)) and ((aDataSize and 3)<>0)) then begin
  raise EPasLLMVulkan.Create('Vulkan buffer fill range must be aligned to four bytes');
 end;

 // Compute shaders and transfers before and after, as far as the queue runs them
 Stages:=TVkPipelineStageFlags(VK_PIPELINE_STAGE_TRANSFER_BIT);
 Accesses:=TVkAccessFlags(VK_ACCESS_TRANSFER_READ_BIT) or TVkAccessFlags(VK_ACCESS_TRANSFER_WRITE_BIT);

 if aQueue.GetSupportsCompute then begin
  Stages:=Stages or TVkPipelineStageFlags(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  Accesses:=(Accesses or TVkAccessFlags(VK_ACCESS_SHADER_READ_BIT)) or TVkAccessFlags(VK_ACCESS_SHADER_WRITE_BIT);
 end;

 aCommandBuffer.Reset(TVkCommandBufferResetFlags(VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT));
 aCommandBuffer.BeginRecording(TVkCommandBufferUsageFlags(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT));
 aCommandBuffer.MetaCmdBufferMemoryBarrier(self,
                                           Stages,
                                           TVkPipelineStageFlags(VK_PIPELINE_STAGE_TRANSFER_BIT),
                                           Accesses and (TVkAccessFlags(VK_ACCESS_SHADER_WRITE_BIT) or TVkAccessFlags(VK_ACCESS_TRANSFER_WRITE_BIT)),
                                           TVkAccessFlags(VK_ACCESS_TRANSFER_WRITE_BIT),
                                           aDataOffset,
                                           DataSize);
 aCommandBuffer.CmdFillBuffer(fBufferHandle,aDataOffset,aDataSize,aValue);
 aCommandBuffer.MetaCmdBufferMemoryBarrier(self,
                                           TVkPipelineStageFlags(VK_PIPELINE_STAGE_TRANSFER_BIT),
                                           Stages,
                                           TVkAccessFlags(VK_ACCESS_TRANSFER_WRITE_BIT),
                                           Accesses,
                                           aDataOffset,
                                           DataSize);
 aCommandBuffer.EndRecording;
 aCommandBuffer.Execute(aQueue,0,nil,nil,aFence,true);

end;

// Copy a byte range from the source buffer.
procedure TPasLLMVulkanBuffer.CopyFrom(const aQueue:TPasLLMVulkanQueue;
                                       const aCommandBuffer:TPasLLMVulkanCommandBuffer;
                                       const aFence:TPasLLMVulkanFence;
                                       const aSourceBuffer:TPasLLMVulkanBuffer;
                                       const aSourceOffset:TVkDeviceSize;
                                       const aDestinationOffset:TVkDeviceSize;
                                       const aDataSize:TVkDeviceSize);
var BufferCopy:TVkBufferCopy;
    Stages:TVkPipelineStageFlags;
    Accesses,WriteAccesses:TVkAccessFlags;
begin

 if aDataSize=0 then begin
  exit;
 end;

 CheckRange(aDestinationOffset,aDataSize);
 aSourceBuffer.CheckRange(aSourceOffset,aDataSize);

 // Compute shaders and transfers before and after, as far as the queue runs them
 Stages:=TVkPipelineStageFlags(VK_PIPELINE_STAGE_TRANSFER_BIT);
 Accesses:=TVkAccessFlags(VK_ACCESS_TRANSFER_READ_BIT) or TVkAccessFlags(VK_ACCESS_TRANSFER_WRITE_BIT);

 if aQueue.GetSupportsCompute then begin
  Stages:=Stages or TVkPipelineStageFlags(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  Accesses:=(Accesses or TVkAccessFlags(VK_ACCESS_SHADER_READ_BIT)) or TVkAccessFlags(VK_ACCESS_SHADER_WRITE_BIT);
 end;

 // Derive the write accesses that require a buffer memory barrier.
 WriteAccesses:=Accesses and (TVkAccessFlags(VK_ACCESS_SHADER_WRITE_BIT) or TVkAccessFlags(VK_ACCESS_TRANSFER_WRITE_BIT));

 BufferCopy.srcOffset:=aSourceOffset;
 BufferCopy.dstOffset:=aDestinationOffset;
 BufferCopy.size:=aDataSize;
 aCommandBuffer.Reset(TVkCommandBufferResetFlags(VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT));
 aCommandBuffer.BeginRecording(TVkCommandBufferUsageFlags(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT));
 aCommandBuffer.MetaCmdMemoryBarrier(Stages,
                                     TVkPipelineStageFlags(VK_PIPELINE_STAGE_TRANSFER_BIT),
                                     WriteAccesses,
                                     TVkAccessFlags(VK_ACCESS_TRANSFER_READ_BIT) or TVkAccessFlags(VK_ACCESS_TRANSFER_WRITE_BIT));
 aCommandBuffer.CmdCopyBuffer(aSourceBuffer.fBufferHandle,fBufferHandle,1,@BufferCopy);
 aCommandBuffer.MetaCmdBufferMemoryBarrier(self,
                                           TVkPipelineStageFlags(VK_PIPELINE_STAGE_TRANSFER_BIT),
                                           Stages,
                                           TVkAccessFlags(VK_ACCESS_TRANSFER_WRITE_BIT),
                                           Accesses,
                                           aDestinationOffset,
                                           aDataSize);
 aCommandBuffer.EndRecording;
 aCommandBuffer.Execute(aQueue,0,nil,nil,aFence,true);

end;

{ TPasLLMVulkanShaderModule }

// Copy the supplied SPIR-V into word-aligned shader storage.
constructor TPasLLMVulkanShaderModule.Create(const aDevice:TPasLLMVulkanDevice;const aData;const aDataSize:TVkSize);
begin

 inherited Create;
 fDevice:=aDevice;
 fShaderModuleHandle:=VK_NULL_HANDLE;
 fData:=nil;
 SetLength(fData,(aDataSize+3) shr 2);

 if length(fData)>0 then begin
  fData[length(fData)-1]:=0;
  Move(aData,fData[0],aDataSize);
 end;

 Load;

end;

// Copy the supplied SPIR-V into word-aligned shader storage.
constructor TPasLLMVulkanShaderModule.Create(const aDevice:TPasLLMVulkanDevice;const aWords:array of TPasLLMUInt32);
begin

 inherited Create;
 fDevice:=aDevice;
 fShaderModuleHandle:=VK_NULL_HANDLE;
 fData:=nil;
 SetLength(fData,length(aWords));

 if length(aWords)>0 then begin
  Move(aWords[0],fData[0],length(aWords)*SizeOf(TPasLLMUInt32));
 end;

 Load;

end;

// Copy the supplied SPIR-V into word-aligned shader storage.
constructor TPasLLMVulkanShaderModule.Create(const aDevice:TPasLLMVulkanDevice;const aStream:TStream);
var DataSize:TPasLLMInt64;
begin

 inherited Create;
 fDevice:=aDevice;
 fShaderModuleHandle:=VK_NULL_HANDLE;
 fData:=nil;
 DataSize:=aStream.Size;
 SetLength(fData,(DataSize+3) shr 2);

 if length(fData)>0 then begin

  fData[length(fData)-1]:=0;

  if aStream.Seek(0,soBeginning)<>0 then begin
   raise EInOutError.Create('Stream seek error');
  end;

  if aStream.Read(fData[0],DataSize)<>DataSize then begin
   raise EInOutError.Create('Stream read error');
  end;

 end;

 Load;

end;

constructor TPasLLMVulkanShaderModule.Create(const aDevice:TPasLLMVulkanDevice;const aFileName:string);
var FileStream:TFileStream;
begin
 FileStream:=TFileStream.Create(aFileName,fmOpenRead or fmShareDenyWrite);
 try
  Create(aDevice,FileStream);
 finally
  FreeAndNil(FileStream);
 end;
end;

destructor TPasLLMVulkanShaderModule.Destroy;
begin
 if assigned(fDevice) and (fShaderModuleHandle<>VK_NULL_HANDLE) then begin
  fDevice.fDeviceVulkan.DestroyShaderModule(fDevice.fDeviceHandle,fShaderModuleHandle,fDevice.fAllocationCallbacks);
  fShaderModuleHandle:=VK_NULL_HANDLE;
 end;
 fData:=nil;
 inherited Destroy;
end;

// Create the shader module from the supplied SPIR-V words.
procedure TPasLLMVulkanShaderModule.Load;
var ShaderModuleCreateInfo:TVkShaderModuleCreateInfo;
begin

 if assigned(fDevice) and (fShaderModuleHandle=VK_NULL_HANDLE) then begin

  if length(fData)=0 then begin
   raise EPasLLMVulkan.Create('Empty shader module');
  end;

  FillChar(ShaderModuleCreateInfo,SizeOf(TVkShaderModuleCreateInfo),#0);
  ShaderModuleCreateInfo.sType:=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  ShaderModuleCreateInfo.codeSize:=length(fData)*SizeOf(TPasLLMUInt32);
  ShaderModuleCreateInfo.pCode:=@fData[0];
  PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.CreateShaderModule(fDevice.fDeviceHandle,@ShaderModuleCreateInfo,fDevice.fAllocationCallbacks,@fShaderModuleHandle),'vkCreateShaderModule');

 end;

end;

{ TPasLLMVulkanDescriptorPool }

constructor TPasLLMVulkanDescriptorPool.Create(const aDevice:TPasLLMVulkanDevice;const aFlags:TVkDescriptorPoolCreateFlags;const aMaxSets:TPasLLMUInt32);
begin
 inherited Create;
 fDevice:=aDevice;
 fDescriptorPoolHandle:=VK_NULL_HANDLE;
 fFlags:=aFlags;
 fMaxSets:=aMaxSets;
 fDescriptorPoolSizes:=nil;
 fCountDescriptorPoolSizes:=0;
end;

destructor TPasLLMVulkanDescriptorPool.Destroy;
begin
 if fDescriptorPoolHandle<>VK_NULL_HANDLE then begin
  fDevice.fDeviceVulkan.DestroyDescriptorPool(fDevice.fDeviceHandle,fDescriptorPoolHandle,fDevice.fAllocationCallbacks);
  fDescriptorPoolHandle:=VK_NULL_HANDLE;
 end;
 fDescriptorPoolSizes:=nil;
 inherited Destroy;
end;

function TPasLLMVulkanDescriptorPool.AddDescriptorPoolSize(const aType:TVkDescriptorType;const aDescriptorCount:TPasLLMUInt32):TPasLLMInt32;
var DescriptorPoolSize:PVkDescriptorPoolSize;
begin
 result:=fCountDescriptorPoolSizes;
 inc(fCountDescriptorPoolSizes);
 if fCountDescriptorPoolSizes>length(fDescriptorPoolSizes) then begin
  SetLength(fDescriptorPoolSizes,fCountDescriptorPoolSizes*2);
 end;
 DescriptorPoolSize:=@fDescriptorPoolSizes[result];
 DescriptorPoolSize^.type_:=aType;
 DescriptorPoolSize^.descriptorCount:=aDescriptorCount;
end;

// Create the pool with the accumulated descriptor counts.
procedure TPasLLMVulkanDescriptorPool.Initialize;
var DescriptorPoolCreateInfo:TVkDescriptorPoolCreateInfo;
begin

 if fDescriptorPoolHandle=VK_NULL_HANDLE then begin

  FillChar(DescriptorPoolCreateInfo,SizeOf(TVkDescriptorPoolCreateInfo),#0);
  DescriptorPoolCreateInfo.sType:=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  DescriptorPoolCreateInfo.flags:=fFlags;
  DescriptorPoolCreateInfo.maxSets:=fMaxSets;

  if fCountDescriptorPoolSizes>0 then begin
   SetLength(fDescriptorPoolSizes,fCountDescriptorPoolSizes);
   DescriptorPoolCreateInfo.poolSizeCount:=length(fDescriptorPoolSizes);
   DescriptorPoolCreateInfo.pPoolSizes:=@fDescriptorPoolSizes[0];
  end;

  PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.CreateDescriptorPool(fDevice.fDeviceHandle,@DescriptorPoolCreateInfo,fDevice.fAllocationCallbacks,@fDescriptorPoolHandle),'vkCreateDescriptorPool');

 end;

end;

procedure TPasLLMVulkanDescriptorPool.Reset;
begin
 PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.ResetDescriptorPool(fDevice.fDeviceHandle,fDescriptorPoolHandle,0),'vkResetDescriptorPool');
end;

{ TPasLLMVulkanDescriptorSetLayout }

constructor TPasLLMVulkanDescriptorSetLayout.Create(const aDevice:TPasLLMVulkanDevice;const aFlags:TVkDescriptorSetLayoutCreateFlags);
begin
 inherited Create;
 fDevice:=aDevice;
 fDescriptorSetLayoutHandle:=VK_NULL_HANDLE;
 fFlags:=aFlags;
 fDescriptorSetLayoutBindings:=nil;
 fCountDescriptorSetLayoutBindings:=0;
end;

destructor TPasLLMVulkanDescriptorSetLayout.Destroy;
begin
 if fDescriptorSetLayoutHandle<>VK_NULL_HANDLE then begin
  fDevice.fDeviceVulkan.DestroyDescriptorSetLayout(fDevice.fDeviceHandle,fDescriptorSetLayoutHandle,fDevice.fAllocationCallbacks);
  fDescriptorSetLayoutHandle:=VK_NULL_HANDLE;
 end;
 fDescriptorSetLayoutBindings:=nil;
 inherited Destroy;
end;

// Append a binding to the descriptor set layout.
procedure TPasLLMVulkanDescriptorSetLayout.AddBinding(const aBinding:TPasLLMUInt32;
                                                      const aDescriptorType:TVkDescriptorType;
                                                      const aDescriptorCount:TPasLLMUInt32;
                                                      const aStageFlags:TVkShaderStageFlags);
var DescriptorSetLayoutBinding:PVkDescriptorSetLayoutBinding;
begin

 if length(fDescriptorSetLayoutBindings)<=fCountDescriptorSetLayoutBindings then begin
  SetLength(fDescriptorSetLayoutBindings,(fCountDescriptorSetLayoutBindings*2)+16);
 end;

 DescriptorSetLayoutBinding:=@fDescriptorSetLayoutBindings[fCountDescriptorSetLayoutBindings];
 inc(fCountDescriptorSetLayoutBindings);
 FillChar(DescriptorSetLayoutBinding^,SizeOf(TVkDescriptorSetLayoutBinding),#0);
 DescriptorSetLayoutBinding^.binding:=aBinding;
 DescriptorSetLayoutBinding^.descriptorType:=aDescriptorType;
 DescriptorSetLayoutBinding^.descriptorCount:=aDescriptorCount;
 DescriptorSetLayoutBinding^.stageFlags:=aStageFlags;
 DescriptorSetLayoutBinding^.pImmutableSamplers:=nil;

end;

// Create the device layout from the accumulated descriptor bindings.
procedure TPasLLMVulkanDescriptorSetLayout.Initialize;
var DescriptorSetLayoutCreateInfo:TVkDescriptorSetLayoutCreateInfo;
begin

 if fDescriptorSetLayoutHandle=VK_NULL_HANDLE then begin

  FillChar(DescriptorSetLayoutCreateInfo,SizeOf(TVkDescriptorSetLayoutCreateInfo),#0);
  DescriptorSetLayoutCreateInfo.sType:=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  DescriptorSetLayoutCreateInfo.flags:=fFlags;
  SetLength(fDescriptorSetLayoutBindings,fCountDescriptorSetLayoutBindings);

  if fCountDescriptorSetLayoutBindings>0 then begin
   DescriptorSetLayoutCreateInfo.bindingCount:=fCountDescriptorSetLayoutBindings;
   DescriptorSetLayoutCreateInfo.pBindings:=@fDescriptorSetLayoutBindings[0];
  end;

  PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.CreateDescriptorSetLayout(fDevice.fDeviceHandle,@DescriptorSetLayoutCreateInfo,fDevice.fAllocationCallbacks,@fDescriptorSetLayoutHandle),'vkCreateDescriptorSetLayout');

 end;

end;

{ TPasLLMVulkanDescriptorSet }

constructor TPasLLMVulkanDescriptorSet.Create(const aDescriptorPool:TPasLLMVulkanDescriptorPool;const aDescriptorSetLayout:TPasLLMVulkanDescriptorSetLayout);
var DescriptorSetAllocateInfo:TVkDescriptorSetAllocateInfo;
begin
 inherited Create;
 fDevice:=aDescriptorPool.fDevice;
 fDescriptorPool:=aDescriptorPool;
 fDescriptorSetLayout:=aDescriptorSetLayout;
 fDescriptorSetHandle:=VK_NULL_HANDLE;
 fWriteDescriptorSetQueue:=nil;
 fWriteDescriptorSetQueueBufferInfos:=nil;
 fWriteDescriptorSetQueueSize:=0;
 FillChar(DescriptorSetAllocateInfo,SizeOf(TVkDescriptorSetAllocateInfo),#0);
 DescriptorSetAllocateInfo.sType:=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
 DescriptorSetAllocateInfo.descriptorPool:=fDescriptorPool.fDescriptorPoolHandle;
 DescriptorSetAllocateInfo.descriptorSetCount:=1;
 DescriptorSetAllocateInfo.pSetLayouts:=@fDescriptorSetLayout.fDescriptorSetLayoutHandle;
 PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.AllocateDescriptorSets(fDevice.fDeviceHandle,@DescriptorSetAllocateInfo,@fDescriptorSetHandle),'vkAllocateDescriptorSets');
end;

// Free the descriptor set when its pool supports individual releases.
destructor TPasLLMVulkanDescriptorSet.Destroy;
begin

 // A set goes back on its own only into a pool which allows it, otherwise with the pool
 if (fDescriptorSetHandle<>VK_NULL_HANDLE) and
    ((fDescriptorPool.fFlags and TVkDescriptorPoolCreateFlags(VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT))<>0) then begin
  fDevice.fDeviceVulkan.FreeDescriptorSets(fDevice.fDeviceHandle,fDescriptorPool.fDescriptorPoolHandle,1,@fDescriptorSetHandle);
 end;

 fDescriptorSetHandle:=VK_NULL_HANDLE;
 fWriteDescriptorSetQueue:=nil;
 fWriteDescriptorSetQueueBufferInfos:=nil;
 inherited Destroy;

end;

// Write the resource binding into the Vulkan descriptor set.
procedure TPasLLMVulkanDescriptorSet.WriteToDescriptorSet(const aDestinationBinding:TPasLLMUInt32;
                                                          const aDestinationArrayElement:TPasLLMUInt32;
                                                          const aDescriptorCount:TPasLLMUInt32;
                                                          const aDescriptorType:TVkDescriptorType;
                                                          const aBufferInfo:array of TVkDescriptorBufferInfo;
                                                          const aDoInstant:boolean);
var Index:TPasLLMInt32;
    WriteDescriptorSet:PVkWriteDescriptorSet;
    BufferInfos:PPasLLMVulkanDescriptorBufferInfoArray;
begin

 // Queued, with a copy of the buffer infos, until Flush
 Index:=fWriteDescriptorSetQueueSize;
 inc(fWriteDescriptorSetQueueSize);

 if length(fWriteDescriptorSetQueue)<fWriteDescriptorSetQueueSize then begin
  SetLength(fWriteDescriptorSetQueue,(fWriteDescriptorSetQueueSize*2)+16);
 end;

 if length(fWriteDescriptorSetQueueBufferInfos)<fWriteDescriptorSetQueueSize then begin
  SetLength(fWriteDescriptorSetQueueBufferInfos,(fWriteDescriptorSetQueueSize*2)+16);
 end;

 WriteDescriptorSet:=@fWriteDescriptorSetQueue[Index];
 FillChar(WriteDescriptorSet^,SizeOf(TVkWriteDescriptorSet),#0);
 WriteDescriptorSet^.sType:=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
 WriteDescriptorSet^.pNext:=nil;
 WriteDescriptorSet^.dstSet:=fDescriptorSetHandle;
 WriteDescriptorSet^.dstBinding:=aDestinationBinding;
 WriteDescriptorSet^.dstArrayElement:=aDestinationArrayElement;
 WriteDescriptorSet^.descriptorType:=aDescriptorType;
 WriteDescriptorSet^.descriptorCount:=aDescriptorCount;
 BufferInfos:=@fWriteDescriptorSetQueueBufferInfos[Index];
 BufferInfos^:=nil;

 if length(aBufferInfo)>0 then begin
  SetLength(BufferInfos^,length(aBufferInfo));
  Move(aBufferInfo[0],BufferInfos^[0],length(aBufferInfo)*SizeOf(TVkDescriptorBufferInfo));
 end;

 if aDoInstant then begin
  Flush;
 end;

end;

// Make pending host writes visible to the device.
procedure TPasLLMVulkanDescriptorSet.Flush;
var Index:TPasLLMInt32;
    WriteDescriptorSet:PVkWriteDescriptorSet;
    BufferInfos:PPasLLMVulkanDescriptorBufferInfoArray;
begin

 if fWriteDescriptorSetQueueSize>0 then begin

  for Index:=0 to fWriteDescriptorSetQueueSize-1 do begin

   WriteDescriptorSet:=@fWriteDescriptorSetQueue[Index];
   BufferInfos:=@fWriteDescriptorSetQueueBufferInfos[Index];

   if length(BufferInfos^)>0 then begin
    WriteDescriptorSet^.pBufferInfo:=@BufferInfos^[0];
   end else begin
    WriteDescriptorSet^.pBufferInfo:=nil;
   end;

  end;

  fDevice.fDeviceVulkan.UpdateDescriptorSets(fDevice.fDeviceHandle,fWriteDescriptorSetQueueSize,@fWriteDescriptorSetQueue[0],0,nil);

 end;

 fWriteDescriptorSetQueueSize:=0;

end;

{ TPasLLMVulkanPipelineLayout }

constructor TPasLLMVulkanPipelineLayout.Create(const aDevice:TPasLLMVulkanDevice);
begin
 inherited Create;
 fDevice:=aDevice;
 fPipelineLayoutHandle:=VK_NULL_HANDLE;
 fDescriptorSetLayouts:=nil;
 fCountDescriptorSetLayouts:=0;
 fPushConstantRanges:=nil;
 fCountPushConstantRanges:=0;
end;

destructor TPasLLMVulkanPipelineLayout.Destroy;
begin
 if fPipelineLayoutHandle<>VK_NULL_HANDLE then begin
  fDevice.fDeviceVulkan.DestroyPipelineLayout(fDevice.fDeviceHandle,fPipelineLayoutHandle,fDevice.fAllocationCallbacks);
  fPipelineLayoutHandle:=VK_NULL_HANDLE;
 end;
 fDescriptorSetLayouts:=nil;
 fPushConstantRanges:=nil;
 inherited Destroy;
end;

function TPasLLMVulkanPipelineLayout.AddDescriptorSetLayout(const aDescriptorSetLayout:TVkDescriptorSetLayout):TPasLLMInt32;
begin
 result:=fCountDescriptorSetLayouts;
 inc(fCountDescriptorSetLayouts);
 if fCountDescriptorSetLayouts>length(fDescriptorSetLayouts) then begin
  SetLength(fDescriptorSetLayouts,fCountDescriptorSetLayouts*2);
 end;
 fDescriptorSetLayouts[result]:=aDescriptorSetLayout;
end;

function TPasLLMVulkanPipelineLayout.AddDescriptorSetLayout(const aDescriptorSetLayout:TPasLLMVulkanDescriptorSetLayout):TPasLLMInt32;
begin
 result:=AddDescriptorSetLayout(aDescriptorSetLayout.fDescriptorSetLayoutHandle);
end;

function TPasLLMVulkanPipelineLayout.AddPushConstantRange(const aPushConstantRange:TVkPushConstantRange):TPasLLMInt32;
begin
 result:=fCountPushConstantRanges;
 inc(fCountPushConstantRanges);
 if fCountPushConstantRanges>length(fPushConstantRanges) then begin
  SetLength(fPushConstantRanges,fCountPushConstantRanges*2);
 end;
 fPushConstantRanges[result]:=aPushConstantRange;
end;

function TPasLLMVulkanPipelineLayout.AddPushConstantRange(const aStageFlags:TVkShaderStageFlags;const aOffset,aSize:TPasLLMUInt32):TPasLLMInt32;
var PushConstantRange:TVkPushConstantRange;
begin
 PushConstantRange.stageFlags:=aStageFlags;
 PushConstantRange.offset:=aOffset;
 PushConstantRange.size:=aSize;
 result:=AddPushConstantRange(PushConstantRange);
end;

// Create the layout for descriptor sets and push constants.
procedure TPasLLMVulkanPipelineLayout.Initialize;
var PipelineLayoutCreateInfo:TVkPipelineLayoutCreateInfo;
begin

 if fPipelineLayoutHandle=VK_NULL_HANDLE then begin

  FillChar(PipelineLayoutCreateInfo,SizeOf(TVkPipelineLayoutCreateInfo),#0);
  PipelineLayoutCreateInfo.sType:=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  PipelineLayoutCreateInfo.pNext:=nil;
  PipelineLayoutCreateInfo.flags:=0;
  SetLength(fDescriptorSetLayouts,fCountDescriptorSetLayouts);
  PipelineLayoutCreateInfo.setLayoutCount:=fCountDescriptorSetLayouts;

  if fCountDescriptorSetLayouts>0 then begin
   PipelineLayoutCreateInfo.pSetLayouts:=@fDescriptorSetLayouts[0];
  end else begin
   PipelineLayoutCreateInfo.pSetLayouts:=nil;
  end;

  SetLength(fPushConstantRanges,fCountPushConstantRanges);
  PipelineLayoutCreateInfo.pushConstantRangeCount:=fCountPushConstantRanges;

  if fCountPushConstantRanges>0 then begin
   PipelineLayoutCreateInfo.pPushConstantRanges:=@fPushConstantRanges[0];
  end else begin
   PipelineLayoutCreateInfo.pPushConstantRanges:=nil;
  end;

  PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.CreatePipelineLayout(fDevice.fDeviceHandle,@PipelineLayoutCreateInfo,fDevice.fAllocationCallbacks,@fPipelineLayoutHandle),'vkCreatePipelineLayout');

 end;

end;

{ TPasLLMVulkanPipelineShaderStage }

constructor TPasLLMVulkanPipelineShaderStage.Create(const aStage:TVkShaderStageFlagBits;const aModule:TPasLLMVulkanShaderModule;const aName:TPasLLMRawByteString);
begin
 inherited Create;
 fName:=aName;
 FillChar(fPipelineShaderStageCreateInfo,SizeOf(TVkPipelineShaderStageCreateInfo),#0);
 fPipelineShaderStageCreateInfo.sType:=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
 fPipelineShaderStageCreateInfo.pNext:=nil;
 fPipelineShaderStageCreateInfo.flags:=0;
 fPipelineShaderStageCreateInfo.stage:=aStage;
 fPipelineShaderStageCreateInfo.module:=aModule.fShaderModuleHandle;
 fPipelineShaderStageCreateInfo.pName:=PVkChar(fName);
 fPipelineShaderStageCreateInfo.pSpecializationInfo:=nil;
 fPointerToPipelineShaderStageCreateInfo:=@fPipelineShaderStageCreateInfo;
 FillChar(fSpecializationInfo,SizeOf(TVkSpecializationInfo),#0);
 fSpecializationData:=nil;
 fSpecializationMapEntries:=nil;
 fCountSpecializationMapEntries:=0;
 FillChar(fRequiredSubgroupSizeCreateInfo,SizeOf(TVkPipelineShaderStageRequiredSubgroupSizeCreateInfo),#0);
 fRequiredSubgroupSize:=0;
 fInitialized:=false;
end;

destructor TPasLLMVulkanPipelineShaderStage.Destroy;
begin
 fName:='';
 fSpecializationData:=nil;
 fSpecializationMapEntries:=nil;
 inherited Destroy;
end;

function TPasLLMVulkanPipelineShaderStage.GetFlags:TVkPipelineShaderStageCreateFlags;
begin
 result:=fPipelineShaderStageCreateInfo.flags;
end;

procedure TPasLLMVulkanPipelineShaderStage.SetFlags(const aFlags:TVkPipelineShaderStageCreateFlags);
begin
 fPipelineShaderStageCreateInfo.flags:=aFlags;
end;

procedure TPasLLMVulkanPipelineShaderStage.AddSpecializationDataFromMemory(const aData:TPasLLMPointer;const aDataSize:TVkSize);
begin
 fSpecializationData:=nil;
 if assigned(aData) and (aDataSize>0) then begin
  SetLength(fSpecializationData,aDataSize);
  Move(aData^,fSpecializationData[0],aDataSize);
 end;
end;

function TPasLLMVulkanPipelineShaderStage.AddSpecializationMapEntry(const aSpecializationMapEntry:TVkSpecializationMapEntry):TPasLLMInt32;
begin
 result:=fCountSpecializationMapEntries;
 inc(fCountSpecializationMapEntries);
 if length(fSpecializationMapEntries)<fCountSpecializationMapEntries then begin
  SetLength(fSpecializationMapEntries,fCountSpecializationMapEntries*2);
 end;
 fSpecializationMapEntries[result]:=aSpecializationMapEntry;
end;

function TPasLLMVulkanPipelineShaderStage.AddSpecializationMapEntry(const aConstantID,aOffset:TPasLLMUInt32;const aSize:TVkSize):TPasLLMInt32;
var SpecializationMapEntry:TVkSpecializationMapEntry;
begin
 SpecializationMapEntry.constantID:=aConstantID;
 SpecializationMapEntry.offset:=aOffset;
 SpecializationMapEntry.size:=aSize;
 result:=AddSpecializationMapEntry(SpecializationMapEntry);
end;

procedure TPasLLMVulkanPipelineShaderStage.AddSpecializationConstant(const aConstantID:TPasLLMUInt32;const aData;const aSize:TVkSize);
var Offset:TPasLLMSizeInt;
begin
 Offset:=length(fSpecializationData);
 SetLength(fSpecializationData,Offset+TPasLLMSizeInt(aSize));
 if aSize>0 then begin
  Move(aData,fSpecializationData[Offset],aSize);
 end;
 AddSpecializationMapEntry(aConstantID,Offset,aSize);
end;

procedure TPasLLMVulkanPipelineShaderStage.AddSpecializationConstantUInt32(const aConstantID:TPasLLMUInt32;const aValue:TPasLLMUInt32);
begin
 AddSpecializationConstant(aConstantID,aValue,SizeOf(TPasLLMUInt32));
end;

// Prepare the shader stage and its specialization information.
procedure TPasLLMVulkanPipelineShaderStage.Initialize;
begin

 if not fInitialized then begin

  fInitialized:=true;

  // The specialization constants
  if fCountSpecializationMapEntries>0 then begin

   SetLength(fSpecializationMapEntries,fCountSpecializationMapEntries);
   fSpecializationInfo.mapEntryCount:=fCountSpecializationMapEntries;
   fSpecializationInfo.pMapEntries:=@fSpecializationMapEntries[0];
   fSpecializationInfo.dataSize:=length(fSpecializationData);

   if length(fSpecializationData)>0 then begin
    fSpecializationInfo.pData:=@fSpecializationData[0];
   end else begin
    fSpecializationInfo.pData:=nil;
   end;

   fPipelineShaderStageCreateInfo.pSpecializationInfo:=@fSpecializationInfo;

  end;

  // The required subgroup size
  if fRequiredSubgroupSize>0 then begin
   fRequiredSubgroupSizeCreateInfo.sType:=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
   fRequiredSubgroupSizeCreateInfo.pNext:=fPipelineShaderStageCreateInfo.pNext;
   fRequiredSubgroupSizeCreateInfo.requiredSubgroupSize:=fRequiredSubgroupSize;
   fPipelineShaderStageCreateInfo.pNext:=@fRequiredSubgroupSizeCreateInfo;
  end;

 end;

end;

{ TPasLLMVulkanPipelineCache }

constructor TPasLLMVulkanPipelineCache.Create(const aDevice:TPasLLMVulkanDevice;const aInitialData:TPasLLMPointer;const aInitialDataSize:TVkSize);
begin
 inherited Create;
 fDevice:=aDevice;
 fPipelineCacheHandle:=VK_NULL_HANDLE;
 fLoadedFromFile:=false;
 CreateHandle(aInitialData,aInitialDataSize);
end;

destructor TPasLLMVulkanPipelineCache.Destroy;
begin
 if fPipelineCacheHandle<>VK_NULL_HANDLE then begin
  fDevice.fDeviceVulkan.DestroyPipelineCache(fDevice.fDeviceHandle,fPipelineCacheHandle,fDevice.fAllocationCallbacks);
  fPipelineCacheHandle:=VK_NULL_HANDLE;
 end;
 inherited Destroy;
end;

constructor TPasLLMVulkanPipelineCache.CreateFromMemory(const aDevice:TPasLLMVulkanDevice;const aInitialData:TPasLLMPointer;const aInitialDataSize:TVkSize);
begin
 if not assigned(aInitialData) then begin
  raise EPasLLMVulkanPipelineCache.Create('Pipeline cache data is missing');
 end else if aInitialDataSize<SizeOf(TPasLLMVulkanUUID) then begin
  raise EPasLLMVulkanPipelineCache.Create('Pipeline cache data is too small');
 end else if not CompareMem(aInitialData,@aDevice.fPhysicalDevice.fProperties.pipelineCacheUUID,SizeOf(TPasLLMVulkanUUID)) then begin
  raise EPasLLMVulkanPipelineCache.Create('Pipeline cache data does not fit the physical device');
 end else begin
  Create(aDevice,pointer(TPasLLMPtrUInt(TPasLLMPtrUInt(aInitialData)+SizeOf(TPasLLMVulkanUUID))),aInitialDataSize-SizeOf(TPasLLMVulkanUUID));
 end;
end;

// Read the Vulkan object data from a stream.
constructor TPasLLMVulkanPipelineCache.CreateFromStream(const aDevice:TPasLLMVulkanDevice;const aStream:TStream);
var Data:TPasLLMUInt8DynamicArray;
    DataSize:TPasLLMInt64;
begin

 Data:=nil;

 try

  DataSize:=aStream.Size;

  if DataSize>0 then begin

   SetLength(Data,DataSize);

   if aStream.Seek(0,soBeginning)<>0 then begin
    raise EInOutError.Create('Stream seek error');
   end;

   if aStream.Read(Data[0],DataSize)<>DataSize then begin
    raise EInOutError.Create('Stream read error');
   end;

   CreateFromMemory(aDevice,@Data[0],DataSize);

  end else begin
   Create(aDevice);
  end;

 finally
  Data:=nil;
 end;

end;

constructor TPasLLMVulkanPipelineCache.CreateFromFile(const aDevice:TPasLLMVulkanDevice;const aFileName:string);
var FileStream:TFileStream;
begin
 FileStream:=TFileStream.Create(aFileName,fmOpenRead or fmShareDenyWrite);
 try
  CreateFromStream(aDevice,FileStream);
 finally
  FreeAndNil(FileStream);
 end;
 fLoadedFromFile:=true;
end;

// Load cached pipeline data if the file exists.
constructor TPasLLMVulkanPipelineCache.CreateFromFileOrEmpty(const aDevice:TPasLLMVulkanDevice;const aFileName:string);
var Data:TPasLLMUInt8DynamicArray;
    FileStream:TFileStream;
    DataSize:TPasLLMInt64;
begin

 inherited Create;
 fDevice:=aDevice;
 fPipelineCacheHandle:=VK_NULL_HANDLE;
 fLoadedFromFile:=false;
 Data:=nil;

 try

  // The file, where it can be read
  if FileExists(aFileName) then begin

   try

    FileStream:=TFileStream.Create(aFileName,fmOpenRead or fmShareDenyWrite);

    try

     DataSize:=FileStream.Size;

     if DataSize>SizeOf(TPasLLMVulkanUUID) then begin
      SetLength(Data,DataSize);

      if FileStream.Read(Data[0],DataSize)<>DataSize then begin
       Data:=nil;
      end;
     end;

    finally
     FreeAndNil(FileStream);
    end;

   except
    on EStreamError do begin
     Data:=nil;
    end;
   end;

  end;

  // Its cache, where it fits the physical device and the driver takes it
  if (length(Data)>SizeOf(TPasLLMVulkanUUID)) and
     CompareMem(@Data[0],@fDevice.fPhysicalDevice.fProperties.pipelineCacheUUID,SizeOf(TPasLLMVulkanUUID)) then begin
   try
    CreateHandle(@Data[SizeOf(TPasLLMVulkanUUID)],length(Data)-SizeOf(TPasLLMVulkanUUID));
    fLoadedFromFile:=true;
   except
    on EPasLLMVulkanResult do begin
     fPipelineCacheHandle:=VK_NULL_HANDLE;
    end;
   end;
  end;

 finally
  Data:=nil;
 end;

 // Otherwise an empty one
 if fPipelineCacheHandle=VK_NULL_HANDLE then begin
  CreateHandle(nil,0);
 end;

end;

procedure TPasLLMVulkanPipelineCache.CreateHandle(const aInitialData:TPasLLMPointer;const aInitialDataSize:TVkSize);
var PipelineCacheCreateInfo:TVkPipelineCacheCreateInfo;
begin
 FillChar(PipelineCacheCreateInfo,SizeOf(TVkPipelineCacheCreateInfo),#0);
 PipelineCacheCreateInfo.sType:=VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
 PipelineCacheCreateInfo.pNext:=nil;
 PipelineCacheCreateInfo.flags:=0;
 PipelineCacheCreateInfo.pInitialData:=aInitialData;
 PipelineCacheCreateInfo.initialDataSize:=aInitialDataSize;
 PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.CreatePipelineCache(fDevice.fDeviceHandle,@PipelineCacheCreateInfo,fDevice.fAllocationCallbacks,@fPipelineCacheHandle),'vkCreatePipelineCache');
end;

function TPasLLMVulkanPipelineCache.GetDataSize:TVkSize;
begin
 result:=0;
 PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.GetPipelineCacheData(fDevice.fDeviceHandle,fPipelineCacheHandle,@result,nil),'vkGetPipelineCacheData');
end;

// Write the cached pipeline data to the stream.
procedure TPasLLMVulkanPipelineCache.SaveToStream(const aStream:TStream);
var Data:TPasLLMUInt8DynamicArray;
    DataSize:TVkSize;
begin

 Data:=nil;

 try

  DataSize:=0;
  PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.GetPipelineCacheData(fDevice.fDeviceHandle,fPipelineCacheHandle,@DataSize,nil),'vkGetPipelineCacheData');

  if DataSize>0 then begin

   SetLength(Data,DataSize);
   PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.GetPipelineCacheData(fDevice.fDeviceHandle,fPipelineCacheHandle,@DataSize,@Data[0]),'vkGetPipelineCacheData');

   if aStream.Write(fDevice.fPhysicalDevice.fProperties.pipelineCacheUUID,SizeOf(TPasLLMVulkanUUID))<>SizeOf(TPasLLMVulkanUUID) then begin
    raise EInOutError.Create('Stream write error');
   end;

   if aStream.Write(Data[0],DataSize)<>TPasLLMPtrInt(DataSize) then begin
    raise EInOutError.Create('Stream write error');
   end;

  end;

 finally
  Data:=nil;
 end;

end;

procedure TPasLLMVulkanPipelineCache.SaveToFile(const aFileName:string);
var FileStream:TFileStream;
begin
 FileStream:=TFileStream.Create(aFileName,fmCreate);
 try
  SaveToStream(FileStream);
 finally
  FreeAndNil(FileStream);
 end;
end;

procedure TPasLLMVulkanPipelineCache.Merge(const aSourcePipelineCache:TPasLLMVulkanPipelineCache);
begin
 PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.MergePipelineCaches(fDevice.fDeviceHandle,fPipelineCacheHandle,1,@aSourcePipelineCache.fPipelineCacheHandle),'vkMergePipelineCaches');
end;

// Merge the supplied Vulkan pipeline caches into this cache.
procedure TPasLLMVulkanPipelineCache.Merge(const aSourcePipelineCaches:array of TPasLLMVulkanPipelineCache);
var Index:TPasLLMInt32;
    SourcePipelineCaches:TPasLLMVulkanPipelineCacheHandleArray;
begin

 if length(aSourcePipelineCaches)>0 then begin

  SourcePipelineCaches:=nil;

  try

   SetLength(SourcePipelineCaches,length(aSourcePipelineCaches));

   for Index:=0 to length(aSourcePipelineCaches)-1 do begin
    SourcePipelineCaches[Index]:=aSourcePipelineCaches[Index].fPipelineCacheHandle;
   end;

   PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.MergePipelineCaches(fDevice.fDeviceHandle,fPipelineCacheHandle,length(SourcePipelineCaches),@SourcePipelineCaches[0]),'vkMergePipelineCaches');

  finally
   SourcePipelineCaches:=nil;
  end;

 end;

end;

{ TPasLLMVulkanPipeline }

constructor TPasLLMVulkanPipeline.Create(const aDevice:TPasLLMVulkanDevice);
begin
 inherited Create;
 fDevice:=aDevice;
 fPipelineHandle:=VK_NULL_HANDLE;
end;

destructor TPasLLMVulkanPipeline.Destroy;
begin
 if fPipelineHandle<>VK_NULL_HANDLE then begin
  fDevice.fDeviceVulkan.DestroyPipeline(fDevice.fDeviceHandle,fPipelineHandle,fDevice.fAllocationCallbacks);
  fPipelineHandle:=VK_NULL_HANDLE;
 end;
 inherited Destroy;
end;

{ TPasLLMVulkanComputePipeline }

// Build a compute pipeline from the shader stage and pipeline layout.
constructor TPasLLMVulkanComputePipeline.Create(const aDevice:TPasLLMVulkanDevice;
                                                const aCache:TPasLLMVulkanPipelineCache;
                                                const aFlags:TVkPipelineCreateFlags;
                                                const aStage:TPasLLMVulkanPipelineShaderStage;
                                                const aLayout:TPasLLMVulkanPipelineLayout;
                                                const aBasePipelineHandle:TPasLLMVulkanPipeline;
                                                const aBasePipelineIndex:TPasLLMInt32);
var PipelineCache:TVkPipelineCache;
    ComputePipelineCreateInfo:TVkComputePipelineCreateInfo;
begin

 inherited Create(aDevice);
 FillChar(ComputePipelineCreateInfo,SizeOf(TVkComputePipelineCreateInfo),#0);
 ComputePipelineCreateInfo.sType:=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
 ComputePipelineCreateInfo.pNext:=nil;
 ComputePipelineCreateInfo.flags:=aFlags;

 if assigned(aStage) then begin
  aStage.Initialize;
  ComputePipelineCreateInfo.stage:=aStage.fPipelineShaderStageCreateInfo;
 end;

 if assigned(aLayout) then begin
  ComputePipelineCreateInfo.layout:=aLayout.fPipelineLayoutHandle;
 end else begin
  ComputePipelineCreateInfo.layout:=VK_NULL_HANDLE;
 end;

 if assigned(aBasePipelineHandle) then begin
  ComputePipelineCreateInfo.basePipelineHandle:=aBasePipelineHandle.fPipelineHandle;
 end else begin
  ComputePipelineCreateInfo.basePipelineHandle:=VK_NULL_HANDLE;
 end;

 ComputePipelineCreateInfo.basePipelineIndex:=aBasePipelineIndex;

 if assigned(aCache) then begin
  PipelineCache:=aCache.fPipelineCacheHandle;
 end else begin
  PipelineCache:=VK_NULL_HANDLE;
 end;

 PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.CreateComputePipelines(fDevice.fDeviceHandle,PipelineCache,1,@ComputePipelineCreateInfo,fDevice.fAllocationCallbacks,@fPipelineHandle),'vkCreateComputePipelines');

end;

destructor TPasLLMVulkanComputePipeline.Destroy;
begin
 inherited Destroy;
end;

{ TPasLLMVulkanQueryPool }

constructor TPasLLMVulkanQueryPool.Create(const aDevice:TPasLLMVulkanDevice;
                                          const aQueryType:TVkQueryType;
                                          const aQueryCount:TPasLLMUInt32;
                                          const aPipelineStatistics:TVkQueryPipelineStatisticFlags);
var QueryPoolCreateInfo:TVkQueryPoolCreateInfo;
begin
 inherited Create;
 fDevice:=aDevice;
 fQueryPoolHandle:=VK_NULL_HANDLE;
 fQueryType:=aQueryType;
 fQueryCount:=aQueryCount;
 FillChar(QueryPoolCreateInfo,SizeOf(TVkQueryPoolCreateInfo),#0);
 QueryPoolCreateInfo.sType:=VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
 QueryPoolCreateInfo.pNext:=nil;
 QueryPoolCreateInfo.flags:=0;
 QueryPoolCreateInfo.queryType:=aQueryType;
 QueryPoolCreateInfo.queryCount:=aQueryCount;
 QueryPoolCreateInfo.pipelineStatistics:=aPipelineStatistics;
 PasLLMVulkanCheckResult(fDevice.fDeviceVulkan.CreateQueryPool(fDevice.fDeviceHandle,@QueryPoolCreateInfo,fDevice.fAllocationCallbacks,@fQueryPoolHandle),'vkCreateQueryPool');
end;

destructor TPasLLMVulkanQueryPool.Destroy;
begin
 if fQueryPoolHandle<>VK_NULL_HANDLE then begin
  fDevice.fDeviceVulkan.DestroyQueryPool(fDevice.fDeviceHandle,fQueryPoolHandle,fDevice.fAllocationCallbacks);
  fQueryPoolHandle:=VK_NULL_HANDLE;
 end;
 inherited Destroy;
end;

// Read the query results for the requested range.
function TPasLLMVulkanQueryPool.GetResults(const aFirstQuery:TPasLLMUInt32;
                                           const aQueryCount:TPasLLMUInt32;
                                           const aResults:PPasLLMUInt64;
                                           const aWait:boolean):boolean;
var Flags:TVkQueryResultFlags;
    ResultCode:TVkResult;
begin

 Flags:=TVkQueryResultFlags(VK_QUERY_RESULT_64_BIT);

 if aWait then begin
  Flags:=Flags or TVkQueryResultFlags(VK_QUERY_RESULT_WAIT_BIT);
 end;

 // Read the query results using the caller's wait policy.
 ResultCode:=fDevice.fDeviceVulkan.GetQueryPoolResults(fDevice.fDeviceHandle,
                                                       fQueryPoolHandle,
                                                       aFirstQuery,
                                                       aQueryCount,
                                                       aQueryCount*SizeOf(TPasLLMUInt64),
                                                       aResults,
                                                       SizeOf(TPasLLMUInt64),
                                                       Flags);
 PasLLMVulkanCheckResult(ResultCode,'vkGetQueryPoolResults');
 result:=ResultCode=VK_SUCCESS;

end;

end.
