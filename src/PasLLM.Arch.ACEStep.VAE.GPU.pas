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
unit PasLLM.Arch.ACEStep.VAE.GPU;
{$i PasLLM.inc}

interface

uses SysUtils,Classes,PasMP,PasLLM.Types,PasLLM.SafeTensors,PasLLM.Backend,PasLLM.Backend.GPU,PasLLM.Arch.ACEStep.VAE.Layers;

// Device storage for a VAE tensor in its actual weight format.
type { TPasLLMVAEDeviceMemory }
     TPasLLMVAEDeviceMemory=class(TPasLLMVAEMemory)
      private
       fContext:TPasLLMGPUContext;
       fBuffer:TPasLLMGPUBuffer;
       fCount:TPasLLMSizeInt;
       fFormat:TPasLLMSafeTensorsDataType;
       fCacheRead:boolean;
       fHost:TPasLLMFloatDynamicArray;
      public
       constructor Create(const aContext:TPasLLMGPUContext;const aCount:TPasLLMSizeInt;const aFormat:TPasLLMSafeTensorsDataType);
       destructor Destroy; override;
       function Download:TPasLLMFloatDynamicArray; override;
     end;

     // Records VAE operations and transfers on the compute backend.
     { TPasLLMVAELayersGPU }
     TPasLLMVAELayersGPU=class(TPasLLMVAELayers)
      private
       fBackend:TPasLLMBackendGPU;
       fContext:TPasLLMGPUContext;
       fTemps:TList;
       fCompare:boolean;
       function Memory(const aCount:TPasLLMSizeInt;const aFormat:TPasLLMSafeTensorsDataType):TPasLLMVAEDeviceMemory;
       function Signal(const aPlane:TPasLLMVAEPlane):TPasLLMGPUBuffer;
       function Weights(const aValues:TPasLLMVAEStorage):TPasLLMGPUBuffer;
       function Vector(const aValues:TPasLLMFloatDynamicArray):TPasLLMGPUBuffer;
       procedure Finish(const aMemory:TPasLLMVAEDeviceMemory;var aOutput:TPasLLMVAEPlane);
       procedure Check(const aName:string;const aExpected,aActual:TPasLLMVAEPlane);
      protected
       procedure CalculateConv(const aName:string;const aLayer:TPasLLMVAELayer;const aInput:TPasLLMVAEPlane;
                               var aOutput:TPasLLMVAEPlane); override;
       procedure CalculatePoint(const aName:string;const aLayer:TPasLLMVAELayer;const aInput,aSkip:TPasLLMVAEPlane;
                                var aOutput:TPasLLMVAEPlane); override;
      public
       // The caller retains ownership of the backend, its context and the optional worker pool.
       constructor Create(const aFileName:string;const aPrecision:TPasLLMVAEPrecision;const aPool:TPasMP;
                          const aBackend:TPasLLMBackendGPU;const aCompare:boolean=false;
                          const aDeviceStages:TPasLLMInt32=TPasLLMOffload.AllLayers;
                          const aLayout:TPasLLMVAELayout=TPasLLMVAELayout.ACEStep); reintroduce;
       destructor Destroy; override;
       procedure Keep(const aValue,aSkip:TPasLLMVAEMemory); override;
     end;

implementation

uses Math;

function ShaderFormat(const aFormat:TPasLLMSafeTensorsDataType):TPasLLMUInt32;
begin
 case aFormat of
  TPasLLMSafeTensorsDataType.F32:begin
   result:=0;
  end;
  TPasLLMSafeTensorsDataType.BF16:begin
   result:=1;
  end;
  TPasLLMSafeTensorsDataType.F16:begin
   result:=2;
  end;
  else begin
   raise EArgumentException.Create('Invalid VAE storage format');
  end;
 end;
end;

function Groups(const aCount:TPasLLMSizeInt):TPasLLMUInt32;
begin
 result:=min(65535,(aCount+255) div 256);
end;

{ TPasLLMVAEDeviceMemory }

// Allocate device storage in the requested VAE weight format.
constructor TPasLLMVAEDeviceMemory.Create(const aContext:TPasLLMGPUContext;const aCount:TPasLLMSizeInt;const aFormat:TPasLLMSafeTensorsDataType);
var Bytes:TPasLLMSizeInt;
begin

 inherited Create;
 fContext:=aContext;
 fCount:=aCount;
 fFormat:=aFormat;
 Bytes:=aCount*SizeOf(TPasLLMFloat);

 if aFormat<>TPasLLMSafeTensorsDataType.F32 then begin
  Bytes:=((aCount+1) div 2)*SizeOf(TPasLLMUInt32);
 end;

 fBuffer:=fContext.AllocateBuffer(Bytes,TPasLLMGPUBufferUsage.DeviceLocal);

end;

destructor TPasLLMVAEDeviceMemory.Destroy;
begin
 FreeAndNil(fBuffer);
 inherited Destroy;
end;

// Read the device tensor back into its host representation.
function TPasLLMVAEDeviceMemory.Download:TPasLLMFloatDynamicArray;
var Host:TPasLLMVAEStorage;
begin

 if assigned(fHost) then begin
  result:=fHost;
  exit;
 end;

 // Materialize the device allocation in its recorded host precision.
 Host:=Default(TPasLLMVAEStorage);
 Host.Format:=fFormat;
 fContext.Lock.Acquire;

 try
  if fFormat=TPasLLMSafeTensorsDataType.F32 then begin
   SetLength(Host.Floats,fCount);
   fContext.ReadBuffer(fBuffer,0,@Host.Floats[0],fCount*SizeOf(TPasLLMFloat));
  end else begin
   SetLength(Host.Words,fCount);
   fContext.ReadBuffer(fBuffer,0,@Host.Words[0],fCount*SizeOf(TPasLLMUInt16));
  end;
 finally
  fContext.Lock.Release;
 end;

 result:=Host.Expand;

 if fCacheRead then begin
  fHost:=result;
 end;

end;

{ TPasLLMVAELayersGPU }

constructor TPasLLMVAELayersGPU.Create(const aFileName:string;const aPrecision:TPasLLMVAEPrecision;const aPool:TPasMP;
                                       const aBackend:TPasLLMBackendGPU;const aCompare:boolean;const aDeviceStages:TPasLLMInt32;
                                       const aLayout:TPasLLMVAELayout);
begin
 inherited Create(aFileName,aPrecision,aPool,aDeviceStages,aLayout);
 if not assigned(aBackend) then begin
  raise EArgumentException.Create('Missing VAE GPU backend');
 end;
 fBackend:=aBackend;
 fContext:=aBackend.GPUContext;
 fCompare:=aCompare;
 fTemps:=TList.Create;
end;

destructor TPasLLMVAELayersGPU.Destroy;
begin
 if assigned(fTemps) then begin
  Keep(nil,nil);
 end;
 FreeAndNil(fTemps);
 if assigned(fContext) then begin
  fContext.ReleaseWeights(self);
 end;
 inherited Destroy;
end;

// Retain the device buffer for use by subsequent VAE operations.
procedure TPasLLMVAELayersGPU.Keep(const aValue,aSkip:TPasLLMVAEMemory);
var Index:TPasLLMInt32;
    Item:TPasLLMVAEDeviceMemory;
begin

 fContext.Lock.Acquire;

 try
  for Index:=fTemps.Count-1 downto 0 do begin

   Item:=TPasLLMVAEDeviceMemory(fTemps[Index]);

   if (Item<>aValue) and (Item<>aSkip) then begin
    fTemps.Delete(Index);
    FreeAndNil(Item);
   end;

  end;
 finally
  fContext.Lock.Release;
 end;

end;

// Resolve the device memory backing the VAE tensor.
function TPasLLMVAELayersGPU.Memory(const aCount:TPasLLMSizeInt;const aFormat:TPasLLMSafeTensorsDataType):TPasLLMVAEDeviceMemory;
begin

 result:=TPasLLMVAEDeviceMemory.Create(fContext,aCount,aFormat);

 try

  // Comparison and tracing can read the same immutable activation on consecutive layers.
  result.fCacheRead:=fCompare;
  fTemps.Add(result);
 except
  FreeAndNil(result);
  raise;
 end;

end;

// Construct the device representation of the VAE signal.
function TPasLLMVAELayersGPU.Signal(const aPlane:TPasLLMVAEPlane):TPasLLMGPUBuffer;
var Device:TPasLLMVAEDeviceMemory;
begin

 if assigned(aPlane.Data.Device) then begin
  result:=TPasLLMVAEDeviceMemory(aPlane.Data.Device).fBuffer;
 end else begin

  Device:=Memory(TPasLLMSizeInt(aPlane.Channels)*aPlane.Frames,Format);
  result:=Device.fBuffer;

  if Format=TPasLLMSafeTensorsDataType.F32 then begin
   fContext.WriteBuffer(result,0,@aPlane.Data.Floats[0],Device.fCount*SizeOf(TPasLLMFloat));
  end else begin
   fContext.WriteBuffer(result,0,@aPlane.Data.Words[0],Device.fCount*SizeOf(TPasLLMUInt16));
  end;

 end;

end;

function TPasLLMVAELayersGPU.Vector(const aValues:TPasLLMFloatDynamicArray):TPasLLMGPUBuffer;
begin
 result:=fContext.GetWeight(@aValues[0],length(aValues)*SizeOf(TPasLLMFloat),self);
end;

function TPasLLMVAELayersGPU.Weights(const aValues:TPasLLMVAEStorage):TPasLLMGPUBuffer;
begin
 if aValues.Format=TPasLLMSafeTensorsDataType.F32 then begin
  result:=Vector(aValues.Floats);
 end else begin
  result:=fContext.GetWeight(@aValues.Words[0],length(aValues.Words)*SizeOf(TPasLLMUInt16),self);
 end;
end;

// Complete the pending VAE operations and release temporary buffers.
procedure TPasLLMVAELayersGPU.Finish(const aMemory:TPasLLMVAEDeviceMemory;var aOutput:TPasLLMVAEPlane);
var PackedMemory:TPasLLMVAEDeviceMemory;
    Pairs:TPasLLMSizeInt;
begin

 aOutput.Data.Format:=Format;

 if Format=TPasLLMSafeTensorsDataType.F32 then begin
  aOutput.Data.Device:=aMemory;
 end else begin

  // All Oobleck feature maps have an even channel count.
  Pairs:=aMemory.fCount div 2;
  PackedMemory:=Memory(aMemory.fCount,Format);
  fBackend.DispatchKernel('vaepack',[aMemory.fBuffer,PackedMemory.fBuffer],['pairs','format'],
                          [Pairs,ShaderFormat(Format)],Groups(Pairs));
  aOutput.Data.Device:=PackedMemory;
 end;

end;

// Compare the downloaded VAE signal with the CPU result.
procedure TPasLLMVAELayersGPU.Check(const aName:string;const aExpected,aActual:TPasLLMVAEPlane);
var Expected,Actual:TPasLLMFloatDynamicArray;
    Index:TPasLLMSizeInt;
    Energy,Error,Peak,MaxError,Delta,Limit:TPasLLMDouble;
begin

 Expected:=aExpected.Data.Expand;
 Actual:=aActual.Data.Expand;
 Energy:=0.0;
 Error:=0.0;
 Peak:=0.0;
 MaxError:=0.0;

 for Index:=0 to length(Actual)-1 do begin

  Delta:=TPasLLMDouble(Actual[Index])-Expected[Index];

  if IsNan(Delta) or IsInfinite(Delta) then begin
   raise EPasLLMBackendGPU.Create('Nonfinite VAE value at '+aName);
  end;

  MaxError:=max(MaxError,abs(Delta));
  Peak:=max(Peak,abs(Expected[Index]));
  Error:=Error+sqr(Delta);
  Energy:=Energy+sqr(TPasLLMDouble(Expected[Index]));

 end;

 // Select the comparison tolerance for the stored precision.
 Limit:=1e-4;

 if Format=TPasLLMSafeTensorsDataType.BF16 then begin
  Limit:=1.0/128.0;
 end else if Format=TPasLLMSafeTensorsDataType.F16 then begin
  Limit:=1.0/1024.0;
 end;

 if (MaxError>((1.0+Peak)*Limit)) or (Error>(sqr(Limit)*max(Energy,1e-12))) then begin
  raise EPasLLMBackendGPU.CreateFmt('VAE layer %s differs: max abs %.8g, relative RMS %.8g',
                                    [aName,MaxError,sqrt(Error/max(Energy,1e-12))]);
 end;

end;

// Dispatch the convolution over output channels and time samples.
procedure TPasLLMVAELayersGPU.CalculateConv(const aName:string;const aLayer:TPasLLMVAELayer;const aInput:TPasLLMVAEPlane;
                                            var aOutput:TPasLLMVAEPlane);
var Output:TPasLLMVAEDeviceMemory;
    Expected:TPasLLMVAEPlane;
    Input,Weight,Bias:TPasLLMGPUBuffer;
    Position,Positions,CountGroups:TPasLLMInt32;
begin

 // The host convolution expands device input only at the boundary between stages.
 if not StageOnDevice then begin
  inherited CalculateConv(aName,aLayer,aInput,aOutput);
  exit;
 end;

 // Keep this stage's convolution weights and signal on the device.
 fContext.Lock.Acquire;

 try

  Output:=Memory(TPasLLMSizeInt(aOutput.Channels)*aOutput.Frames,TPasLLMSafeTensorsDataType.F32);
  Input:=Signal(aInput);
  Weight:=Weights(aLayer.Weights);
  Bias:=Vector(aLayer.Bias);
  Position:=0;
  Positions:=((aOutput.Frames-1) div aLayer.Phases)+1;

  while Position<Positions do begin
   CountGroups:=min(65535,((Positions-Position)+63) div 64);
   fBackend.DispatchKernel('vaeconv',[Input,Weight,Bias,Output.fBuffer],
                           ['inFrames','outFrames','rows','depth','taps','stride','dilation','padding','phases','format','firstPosition'],
                           [aInput.Frames,aOutput.Frames,aOutput.Channels,aLayer.Inputs*aLayer.Taps,aLayer.Taps,
                            aLayer.Stride,aLayer.Dilation,aLayer.Padding,aLayer.Phases,ShaderFormat(Format),Position],
                           CountGroups,(aOutput.Channels+31) div 32,aLayer.Phases);
   inc(Position,CountGroups*64);
  end;

  Finish(Output,aOutput);

 finally
  fContext.Lock.Release;
 end;

 if fCompare then begin
  Expected.Channels:=aOutput.Channels;
  Expected.Frames:=aOutput.Frames;
  inherited CalculateConv(aName,aLayer,aInput,Expected);
  Check(aName,Expected,aOutput);
 end;

end;

// Dispatch the element-wise VAE operation over the input tensor.
procedure TPasLLMVAELayersGPU.CalculatePoint(const aName:string;const aLayer:TPasLLMVAELayer;const aInput,aSkip:TPasLLMVAEPlane;
                                             var aOutput:TPasLLMVAEPlane);
var Input,Skip,Alpha,InvBeta:TPasLLMGPUBuffer;
    Output:TPasLLMVAEDeviceMemory;
    Expected:TPasLLMVAEPlane;
begin

 // Pointwise operations follow the placement of their residual stage.
 if not StageOnDevice then begin
  inherited CalculatePoint(aName,aLayer,aInput,aSkip,aOutput);
  exit;
 end;

 // Dispatch the activation or residual sum in the checkpoint precision.
 fContext.Lock.Acquire;

 try

  Input:=Signal(aInput);
  Skip:=Input;
  Alpha:=Input;
  InvBeta:=Input;

  if assigned(aLayer) then begin
   Alpha:=Vector(aLayer.Alpha);
   InvBeta:=Vector(aLayer.InvBeta);
  end else begin
   Skip:=Signal(aSkip);
  end;

  Output:=Memory(TPasLLMSizeInt(aOutput.Channels)*aOutput.Frames,TPasLLMSafeTensorsDataType.F32);
  fBackend.DispatchKernel('vaepoint',[Input,Skip,Alpha,InvBeta,Output.fBuffer],['count','frames','format','residual'],
                          [Output.fCount,aOutput.Frames,ShaderFormat(Format),ord(not assigned(aLayer))],Groups(Output.fCount));
  Finish(Output,aOutput);

 finally
  fContext.Lock.Release;
 end;

 if fCompare then begin
  Expected.Channels:=aOutput.Channels;
  Expected.Frames:=aOutput.Frames;
  inherited CalculatePoint(aName,aLayer,aInput,aSkip,Expected);
  Check(aName,Expected,aOutput);
 end;

end;

end.
