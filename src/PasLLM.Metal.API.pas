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
unit PasLLM.Metal.API;
{$i PasLLM.inc}

interface

uses PasLLM.Types;

{$if defined(darwin) or defined(macos)}
{$define PasLLMMetalAvailable}
{$ifend}

{$ifdef PasLLMMetalAvailable}
type TPasLLMMetalSize=record
      Width:TPasLLMNativeUInt;
      Height:TPasLLMNativeUInt;
      Depth:TPasLLMNativeUInt;
     end;

const PasLLMMetalFamilyApple7=1007;
      PasLLMMetalStorageShared=0;
      PasLLMMetalScopeBuffers=1;
      PasLLMMetalStatusCompleted=4;
      PasLLMMetalDataTypeUInt=33;
      PasLLMMetalDataTypeInt=29;
      PasLLMMetalDataTypeFloat=3;
      PasLLMMetalDataTypeBool=53;

// Create and New return owned objects. Command buffers belong to the current autorelease pool.
// Encoders, contents and errors are borrowed. Shared no-copy storage must outlive its Metal buffer.
function PasLLMMetalCreateDevice:Pointer;
function PasLLMMetalNewPool:Pointer;
function PasLLMMetalDeviceName(const aDevice:Pointer):TPasLLMUTF8String;
function PasLLMMetalErrorText(const aError:Pointer):TPasLLMUTF8String;
function PasLLMMetalNewCompileOptions:Pointer;
function PasLLMMetalNewConstants:Pointer;
function PasLLMMetalNewLibrary(const aDevice:Pointer;const aSource:TPasLLMUTF8String;const aOptions:Pointer;out aError:Pointer):Pointer;
function PasLLMMetalNewFunction(const aLibrary:Pointer;const aName:TPasLLMUTF8String;const aConstants:Pointer;out aError:Pointer):Pointer;
procedure PasLLMMetalRelease(const aObject:Pointer);
function PasLLMMetalNewQueue(const aObject:Pointer):Pointer;
function PasLLMMetalSupportsFamily(const aObject:Pointer;const aFamily:TPasLLMNativeUInt):TPasLLMUInt8;
function PasLLMMetalMaxThreads(const aObject:Pointer):TPasLLMMetalSize;
function PasLLMMetalMaxSharedMemory(const aObject:Pointer):TPasLLMNativeUInt;
function PasLLMMetalRecommendedWorkingSet(const aObject:Pointer):TPasLLMUInt64;
function PasLLMMetalMaxBufferLength(const aObject:Pointer):TPasLLMNativeUInt;
function PasLLMMetalNewBuffer(const aObject:Pointer;const aLength:TPasLLMNativeUInt;const aOptions:TPasLLMNativeUInt):Pointer;
function PasLLMMetalNewBufferNoCopy(const aObject:Pointer;const aBytes:Pointer;const aLength:TPasLLMNativeUInt;const aOptions:TPasLLMNativeUInt;const aDeallocator:Pointer):Pointer;
function PasLLMMetalContents(const aObject:Pointer):Pointer;
function PasLLMMetalCommandBuffer(const aObject:Pointer):Pointer;
function PasLLMMetalComputeEncoder(const aObject:Pointer):Pointer;
function PasLLMMetalBlitEncoder(const aObject:Pointer):Pointer;
procedure PasLLMMetalCopyBuffer(const aEncoder,aSource:Pointer;const aSourceOffset:TPasLLMNativeUInt;const aDestination:Pointer;const aDestinationOffset,aSize:TPasLLMNativeUInt);
procedure PasLLMMetalSetPipeline(const aObject:Pointer;const aPipeline:Pointer);
procedure PasLLMMetalSetBuffer(const aObject:Pointer;const aBuffer:Pointer;const aOffset:TPasLLMNativeUInt;const aIndex:TPasLLMNativeUInt);
procedure PasLLMMetalSetBytes(const aObject:Pointer;const aBytes:Pointer;const aLength:TPasLLMNativeUInt;const aIndex:TPasLLMNativeUInt);
procedure PasLLMMetalSetSharedMemory(const aObject:Pointer;const aLength:TPasLLMNativeUInt;const aIndex:TPasLLMNativeUInt);
procedure PasLLMMetalDispatch(const aObject:Pointer;const aGroups:TPasLLMMetalSize;const aThreads:TPasLLMMetalSize);
procedure PasLLMMetalBarrier(const aObject:Pointer;const aScope:TPasLLMNativeUInt);
procedure PasLLMMetalEndEncoding(const aObject:Pointer);
procedure PasLLMMetalCommit(const aObject:Pointer);
procedure PasLLMMetalWait(const aObject:Pointer);
function PasLLMMetalStatus(const aObject:Pointer):TPasLLMNativeUInt;
function PasLLMMetalError(const aObject:Pointer):Pointer;
function PasLLMMetalGPUStartTime(const aObject:Pointer):TPasLLMDouble;
function PasLLMMetalGPUEndTime(const aObject:Pointer):TPasLLMDouble;
function PasLLMMetalThreadExecutionWidth(const aObject:Pointer):TPasLLMNativeUInt;
function PasLLMMetalMaxPipelineThreads(const aObject:Pointer):TPasLLMNativeUInt;
procedure PasLLMMetalSetFunctionConstant(const aObject:Pointer;const aValue:Pointer;const aDataType:TPasLLMNativeUInt;const aIndex:TPasLLMNativeUInt);
function PasLLMMetalNewPipeline(const aObject,aFunction:Pointer;out aError:Pointer):Pointer;
{$endif}

implementation

{$ifdef PasLLMMetalAvailable}
uses Math;

{$ifdef fpc}
{$linkframework Metal}
{$linkframework Foundation}
const ObjectiveCLibrary='objc';
{$else}
const ObjectiveCLibrary='/usr/lib/libobjc.A.dylib';
      MetalFramework='/System/Library/Frameworks/Metal.framework/Metal';
{$endif}

function objc_getClass(aName:PAnsiChar):Pointer; cdecl; external ObjectiveCLibrary name {$ifdef fpc}'objc_getClass'{$else}'_objc_getClass'{$endif};
function sel_registerName(aName:PAnsiChar):Pointer; cdecl; external ObjectiveCLibrary name {$ifdef fpc}'sel_registerName'{$else}'_sel_registerName'{$endif};
procedure objc_msgSend; cdecl; external ObjectiveCLibrary name {$ifdef fpc}'objc_msgSend'{$else}'_objc_msgSend'{$endif};
function MTLCreateSystemDefaultDevice:Pointer; cdecl; external {$ifdef fpc}name 'MTLCreateSystemDefaultDevice'{$else}MetalFramework name '_MTLCreateSystemDefaultDevice'{$endif};

// Each cast supplies the exact C ABI, including record arguments and the indirect MTLSize return on arm64.
type TPasLLMMetalMessageVoid=procedure(aObject,aSelector:Pointer); cdecl;
     TPasLLMMetalMessageObject=function(aObject,aSelector:Pointer):Pointer; cdecl;
     TPasLLMMetalMessageSupportsFamily=function(aObject,aSelector:Pointer;aArgument1:TPasLLMNativeUInt):TPasLLMUInt8; cdecl;
     TPasLLMMetalMessageSize=function(aObject,aSelector:Pointer):TPasLLMMetalSize; cdecl;
     TPasLLMMetalMessageUInt=function(aObject,aSelector:Pointer):TPasLLMNativeUInt; cdecl;
     TPasLLMMetalMessageUInt64=function(aObject,aSelector:Pointer):TPasLLMUInt64; cdecl;
     TPasLLMMetalMessageNewBuffer=function(aObject,aSelector:Pointer;aArgument1:TPasLLMNativeUInt;aArgument2:TPasLLMNativeUInt):Pointer; cdecl;
     TPasLLMMetalMessageNewBufferNoCopy=function(aObject,aSelector:Pointer;aArgument1:Pointer;aArgument2:TPasLLMNativeUInt;aArgument3:TPasLLMNativeUInt;aArgument4:Pointer):Pointer; cdecl;
     TPasLLMMetalMessageSetObject=procedure(aObject,aSelector:Pointer;aArgument1:Pointer); cdecl;
     TPasLLMMetalMessageSetPointerAndIndices=procedure(aObject,aSelector:Pointer;aArgument1:Pointer;aArgument2:TPasLLMNativeUInt;aArgument3:TPasLLMNativeUInt); cdecl;
     TPasLLMMetalMessageSetLengthAtIndex=procedure(aObject,aSelector:Pointer;aArgument1:TPasLLMNativeUInt;aArgument2:TPasLLMNativeUInt); cdecl;
     TPasLLMMetalMessageDispatch=procedure(aObject,aSelector:Pointer;aArgument1:TPasLLMMetalSize;aArgument2:TPasLLMMetalSize); cdecl;
     TPasLLMMetalMessageCopy=procedure(aObject,aSelector,aSource:Pointer;aSourceOffset:TPasLLMNativeUInt;aDestination:Pointer;aDestinationOffset,aSize:TPasLLMNativeUInt); cdecl;
     TPasLLMMetalMessageSetUInt=procedure(aObject,aSelector:Pointer;aArgument1:TPasLLMNativeUInt); cdecl;
     TPasLLMMetalMessageTime=function(aObject,aSelector:Pointer):TPasLLMDouble; cdecl;
     TPasLLMMetalMessageObjectWithTwoPointers=function(aObject,aSelector:Pointer;aArgument1:Pointer;aArgument2:Pointer):Pointer; cdecl;
     TPasLLMMetalMessageObjectWithPointer=function(aObject,aSelector:Pointer;aArgument1:Pointer):Pointer; cdecl;
     TPasLLMMetalMessageSetBool=procedure(aObject,aSelector:Pointer;aArgument1:TPasLLMUInt8); cdecl;
     TPasLLMMetalMessageObjectWithThreePointers=function(aObject,aSelector:Pointer;aArgument1:Pointer;aArgument2:Pointer;aArgument3:Pointer):Pointer; cdecl;

     TPasLLMMetalSelector=
      (
       Release,
       NewQueue,
       SupportsFamily,
       MaxThreads,
       MaxSharedMemory,
       RecommendedWorkingSet,
       MaxBufferLength,
       NewBuffer,
       NewBufferNoCopy,
       Contents,
       CommandBuffer,
       ComputeEncoder,
       BlitEncoder,
       CopyBuffer,
       SetPipeline,
       SetBuffer,
       SetBytes,
       SetSharedMemory,
       Dispatch,
       Barrier,
       EndEncoding,
       Commit,
       Wait,
       Status,
       Error,
       GPUStartTime,
       GPUEndTime,
       ThreadExecutionWidth,
       MaxPipelineThreads,
       SetFunctionConstant,
       NewPipeline,
       NewObject,
       ReadName,
       UTF8String,
       StringWithUTF8,
       ErrorDescription,
       SetLanguage,
       SetFastMath,
       LibraryFromString,
       SpecializedFunction
      );

const SelectorNames:array[TPasLLMMetalSelector] of PAnsiChar=
       (
        'release',
        'newCommandQueue',
        'supportsFamily:',
        'maxThreadsPerThreadgroup',
        'maxThreadgroupMemoryLength',
        'recommendedMaxWorkingSetSize',
        'maxBufferLength',
        'newBufferWithLength:options:',
        'newBufferWithBytesNoCopy:length:options:deallocator:',
        'contents',
        'commandBuffer',
        'computeCommandEncoder',
        'blitCommandEncoder',
        'copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:',
        'setComputePipelineState:',
        'setBuffer:offset:atIndex:',
        'setBytes:length:atIndex:',
        'setThreadgroupMemoryLength:atIndex:',
        'dispatchThreadgroups:threadsPerThreadgroup:',
        'memoryBarrierWithScope:',
        'endEncoding',
        'commit',
        'waitUntilCompleted',
        'status',
        'error',
        'GPUStartTime',
        'GPUEndTime',
        'threadExecutionWidth',
        'maxTotalThreadsPerThreadgroup',
        'setConstantValue:type:atIndex:',
        'newComputePipelineStateWithFunction:error:',
        'new',
        'name',
        'UTF8String',
        'stringWithUTF8String:',
        'localizedDescription',
        'setLanguageVersion:',
        'setFastMathEnabled:',
        'newLibraryWithSource:options:error:',
        'newFunctionWithName:constantValues:error:'
       );

var Selectors:array[TPasLLMMetalSelector] of Pointer;

procedure PasLLMMetalRelease(const aObject:Pointer);
begin
 TPasLLMMetalMessageVoid(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.Release]);
end;

function PasLLMMetalNewQueue(const aObject:Pointer):Pointer;
begin
 result:=TPasLLMMetalMessageObject(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.NewQueue]);
end;

function PasLLMMetalSupportsFamily(const aObject:Pointer;const aFamily:TPasLLMNativeUInt):TPasLLMUInt8;
begin
 result:=TPasLLMMetalMessageSupportsFamily(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.SupportsFamily],aFamily);
end;

function PasLLMMetalMaxThreads(const aObject:Pointer):TPasLLMMetalSize;
begin
 result:=TPasLLMMetalMessageSize(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.MaxThreads]);
end;

function PasLLMMetalMaxSharedMemory(const aObject:Pointer):TPasLLMNativeUInt;
begin
 result:=TPasLLMMetalMessageUInt(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.MaxSharedMemory]);
end;

function PasLLMMetalRecommendedWorkingSet(const aObject:Pointer):TPasLLMUInt64;
begin
 result:=TPasLLMMetalMessageUInt64(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.RecommendedWorkingSet]);
end;

function PasLLMMetalMaxBufferLength(const aObject:Pointer):TPasLLMNativeUInt;
begin
 result:=TPasLLMMetalMessageUInt(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.MaxBufferLength]);
end;

function PasLLMMetalNewBuffer(const aObject:Pointer;const aLength:TPasLLMNativeUInt;const aOptions:TPasLLMNativeUInt):Pointer;
begin
 result:=TPasLLMMetalMessageNewBuffer(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.NewBuffer],aLength,aOptions);
end;

function PasLLMMetalNewBufferNoCopy(const aObject:Pointer;const aBytes:Pointer;const aLength:TPasLLMNativeUInt;const aOptions:TPasLLMNativeUInt;const aDeallocator:Pointer):Pointer;
begin
 result:=TPasLLMMetalMessageNewBufferNoCopy(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.NewBufferNoCopy],aBytes,aLength,aOptions,aDeallocator);
end;

function PasLLMMetalContents(const aObject:Pointer):Pointer;
begin
 result:=TPasLLMMetalMessageObject(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.Contents]);
end;

function PasLLMMetalCommandBuffer(const aObject:Pointer):Pointer;
begin
 result:=TPasLLMMetalMessageObject(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.CommandBuffer]);
end;

function PasLLMMetalComputeEncoder(const aObject:Pointer):Pointer;
begin
 result:=TPasLLMMetalMessageObject(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.ComputeEncoder]);
end;

function PasLLMMetalBlitEncoder(const aObject:Pointer):Pointer;
begin
 result:=TPasLLMMetalMessageObject(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.BlitEncoder]);
end;

procedure PasLLMMetalCopyBuffer(const aEncoder,aSource:Pointer;const aSourceOffset:TPasLLMNativeUInt;const aDestination:Pointer;const aDestinationOffset,aSize:TPasLLMNativeUInt);
begin
 TPasLLMMetalMessageCopy(@objc_msgSend)(aEncoder,Selectors[TPasLLMMetalSelector.CopyBuffer],aSource,aSourceOffset,aDestination,aDestinationOffset,aSize);
end;

procedure PasLLMMetalSetPipeline(const aObject:Pointer;const aPipeline:Pointer);
begin
 TPasLLMMetalMessageSetObject(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.SetPipeline],aPipeline);
end;

procedure PasLLMMetalSetBuffer(const aObject:Pointer;const aBuffer:Pointer;const aOffset:TPasLLMNativeUInt;const aIndex:TPasLLMNativeUInt);
begin
 TPasLLMMetalMessageSetPointerAndIndices(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.SetBuffer],aBuffer,aOffset,aIndex);
end;

procedure PasLLMMetalSetBytes(const aObject:Pointer;const aBytes:Pointer;const aLength:TPasLLMNativeUInt;const aIndex:TPasLLMNativeUInt);
begin
 TPasLLMMetalMessageSetPointerAndIndices(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.SetBytes],aBytes,aLength,aIndex);
end;

procedure PasLLMMetalSetSharedMemory(const aObject:Pointer;const aLength:TPasLLMNativeUInt;const aIndex:TPasLLMNativeUInt);
begin
 TPasLLMMetalMessageSetLengthAtIndex(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.SetSharedMemory],aLength,aIndex);
end;

procedure PasLLMMetalDispatch(const aObject:Pointer;const aGroups:TPasLLMMetalSize;const aThreads:TPasLLMMetalSize);
begin
 TPasLLMMetalMessageDispatch(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.Dispatch],aGroups,aThreads);
end;

procedure PasLLMMetalBarrier(const aObject:Pointer;const aScope:TPasLLMNativeUInt);
begin
 TPasLLMMetalMessageSetUInt(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.Barrier],aScope);
end;

procedure PasLLMMetalEndEncoding(const aObject:Pointer);
begin
 TPasLLMMetalMessageVoid(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.EndEncoding]);
end;

procedure PasLLMMetalCommit(const aObject:Pointer);
begin
 TPasLLMMetalMessageVoid(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.Commit]);
end;

procedure PasLLMMetalWait(const aObject:Pointer);
begin
 TPasLLMMetalMessageVoid(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.Wait]);
end;

function PasLLMMetalStatus(const aObject:Pointer):TPasLLMNativeUInt;
begin
 result:=TPasLLMMetalMessageUInt(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.Status]);
end;

function PasLLMMetalError(const aObject:Pointer):Pointer;
begin
 result:=TPasLLMMetalMessageObject(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.Error]);
end;

function PasLLMMetalGPUStartTime(const aObject:Pointer):TPasLLMDouble;
begin
 result:=TPasLLMMetalMessageTime(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.GPUStartTime]);
end;

function PasLLMMetalGPUEndTime(const aObject:Pointer):TPasLLMDouble;
begin
 result:=TPasLLMMetalMessageTime(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.GPUEndTime]);
end;

function PasLLMMetalThreadExecutionWidth(const aObject:Pointer):TPasLLMNativeUInt;
begin
 result:=TPasLLMMetalMessageUInt(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.ThreadExecutionWidth]);
end;

function PasLLMMetalMaxPipelineThreads(const aObject:Pointer):TPasLLMNativeUInt;
begin
 result:=TPasLLMMetalMessageUInt(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.MaxPipelineThreads]);
end;

procedure PasLLMMetalSetFunctionConstant(const aObject:Pointer;const aValue:Pointer;const aDataType:TPasLLMNativeUInt;const aIndex:TPasLLMNativeUInt);
begin
 TPasLLMMetalMessageSetPointerAndIndices(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.SetFunctionConstant],aValue,aDataType,aIndex);
end;

function PasLLMMetalNewPipeline(const aObject,aFunction:Pointer;out aError:Pointer):Pointer;
begin
 aError:=nil;
 result:=TPasLLMMetalMessageObjectWithTwoPointers(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.NewPipeline],aFunction,@aError);
end;

function PasLLMMetalNewObject(const aObject:Pointer):Pointer;
begin
 result:=TPasLLMMetalMessageObject(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.NewObject]);
end;

function PasLLMMetalReadName(const aObject:Pointer):Pointer;
begin
 result:=TPasLLMMetalMessageObject(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.ReadName]);
end;

function PasLLMMetalUTF8String(const aObject:Pointer):Pointer;
begin
 result:=TPasLLMMetalMessageObject(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.UTF8String]);
end;

function PasLLMMetalStringWithUTF8(const aObject:Pointer;const aText:Pointer):Pointer;
begin
 result:=TPasLLMMetalMessageObjectWithPointer(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.StringWithUTF8],aText);
end;

function PasLLMMetalErrorDescription(const aObject:Pointer):Pointer;
begin
 result:=TPasLLMMetalMessageObject(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.ErrorDescription]);
end;

procedure PasLLMMetalSetLanguage(const aObject:Pointer;const aVersion:TPasLLMNativeUInt);
begin
 TPasLLMMetalMessageSetUInt(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.SetLanguage],aVersion);
end;

procedure PasLLMMetalSetFastMath(const aObject:Pointer;const aEnabled:TPasLLMUInt8);
begin
 TPasLLMMetalMessageSetBool(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.SetFastMath],aEnabled);
end;

function PasLLMMetalLibraryFromString(const aObject:Pointer;const aSource:Pointer;const aOptions:Pointer;const aError:Pointer):Pointer;
begin
 result:=TPasLLMMetalMessageObjectWithThreePointers(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.LibraryFromString],aSource,aOptions,aError);
end;

function PasLLMMetalSpecializedFunction(const aObject:Pointer;const aName:Pointer;const aConstants:Pointer;const aError:Pointer):Pointer;
begin
 result:=TPasLLMMetalMessageObjectWithThreePointers(@objc_msgSend)(aObject,Selectors[TPasLLMMetalSelector.SpecializedFunction],aName,aConstants,aError);
end;

function PasLLMMetalCreateDevice:Pointer;
var Mask:TFPUExceptionMask;
begin
 // The Metal driver initializes floating-point tables with the C runtime's masked exceptions.
 Mask:=SetExceptionMask([exInvalidOp,exDenormalized,exZeroDivide,exOverflow,exUnderflow,exPrecision]);
 try
  result:=MTLCreateSystemDefaultDevice;
 finally
  SetExceptionMask(Mask);
 end;
end;

function PasLLMMetalNewPool:Pointer;
begin
 result:=PasLLMMetalNewObject(objc_getClass('NSAutoreleasePool'));
end;

function PasLLMMetalDeviceName(const aDevice:Pointer):TPasLLMUTF8String;
begin
 result:=TPasLLMUTF8String(PAnsiChar(PasLLMMetalUTF8String(PasLLMMetalReadName(aDevice))));
end;

function PasLLMMetalErrorText(const aError:Pointer):TPasLLMUTF8String;
begin
 result:=TPasLLMUTF8String(PAnsiChar(PasLLMMetalUTF8String(PasLLMMetalErrorDescription(aError))));
end;

function PasLLMMetalNewCompileOptions:Pointer;
begin
 result:=PasLLMMetalNewObject(objc_getClass('MTLCompileOptions'));
 PasLLMMetalSetLanguage(result,3 shl 16);
 PasLLMMetalSetFastMath(result,0);
end;

function PasLLMMetalNewConstants:Pointer;
begin
 result:=PasLLMMetalNewObject(objc_getClass('MTLFunctionConstantValues'));
end;

function PasLLMMetalNewLibrary(const aDevice:Pointer;const aSource:TPasLLMUTF8String;const aOptions:Pointer;out aError:Pointer):Pointer;
var Source:Pointer;
begin
 aError:=nil;
 Source:=PasLLMMetalStringWithUTF8(objc_getClass('NSString'),PAnsiChar(aSource));
 result:=PasLLMMetalLibraryFromString(aDevice,Source,aOptions,@aError);
end;

function PasLLMMetalNewFunction(const aLibrary:Pointer;const aName:TPasLLMUTF8String;const aConstants:Pointer;out aError:Pointer):Pointer;
var Name:Pointer;
begin
 aError:=nil;
 Name:=PasLLMMetalStringWithUTF8(objc_getClass('NSString'),PAnsiChar(aName));
 result:=PasLLMMetalSpecializedFunction(aLibrary,Name,aConstants,@aError);
end;

procedure RegisterSelectors;
var Selector:TPasLLMMetalSelector;
begin
 for Selector:=low(TPasLLMMetalSelector) to high(TPasLLMMetalSelector) do begin
  Selectors[Selector]:=sel_registerName(SelectorNames[Selector]);
 end;
end;

initialization
 RegisterSelectors;
{$endif}
end.
