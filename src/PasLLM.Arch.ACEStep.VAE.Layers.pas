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
unit PasLLM.Arch.ACEStep.VAE.Layers;
{$i PasLLM.inc}

interface

uses SysUtils,Classes,PasMP,PasLLM.Types,PasLLM.SafeTensors,PasLLM.Backend;

type TPasLLMVAEPrecision=(Checkpoint,ReferenceFP32);
     TPasLLMVAELayout=(ACEStep,YuE2,MiniMaxMusic3);
     TPasLLMVAEWords=array of TPasLLMUInt16;

     // Backing memory for the samples of a VAE tensor.
     { TPasLLMVAEMemory }
     TPasLLMVAEMemory=class
      public
       constructor Create;
       destructor Destroy; override;
       function Download:TPasLLMFloatDynamicArray; virtual; abstract;
     end;

     // Holds VAE samples in the chosen storage precision.
     TPasLLMVAEStorage=record
      Floats:TPasLLMFloatDynamicArray;
      Words:TPasLLMVAEWords;
      Device:TPasLLMVAEMemory;
      Format:TPasLLMSafeTensorsDataType;
      procedure Store(const aValues:TPasLLMFloatDynamicArray;const aFormat:TPasLLMSafeTensorsDataType);
      function Expand:TPasLLMFloatDynamicArray;
     end;

     TPasLLMVAEPlane=record
      Data:TPasLLMVAEStorage;
      Channels:TPasLLMInt32;
      Frames:TPasLLMInt32;
     end;

     // Weights and activation parameters for a VAE layer.
     { TPasLLMVAELayer }
     TPasLLMVAELayer=class
      private
       fWeights:TPasLLMVAEStorage;
       fBias:TPasLLMFloatDynamicArray;
       fAlpha:TPasLLMFloatDynamicArray;
       fInvBeta:TPasLLMFloatDynamicArray;
       fInputs:TPasLLMInt32;
       fOutputs:TPasLLMInt32;
       fTaps:TPasLLMInt32;
       fStride:TPasLLMInt32;
       fDilation:TPasLLMInt32;
       fPadding:TPasLLMInt32;
       fPhases:TPasLLMInt32;
      public
       constructor Create;
       destructor Destroy; override;
       property Weights:TPasLLMVAEStorage read fWeights;
       property Bias:TPasLLMFloatDynamicArray read fBias;
       property Alpha:TPasLLMFloatDynamicArray read fAlpha;
       property InvBeta:TPasLLMFloatDynamicArray read fInvBeta;
       property Inputs:TPasLLMInt32 read fInputs;
       property Outputs:TPasLLMInt32 read fOutputs;
       property Taps:TPasLLMInt32 read fTaps;
       property Stride:TPasLLMInt32 read fStride;
       property Dilation:TPasLLMInt32 read fDilation;
       property Padding:TPasLLMInt32 read fPadding;
       property Phases:TPasLLMInt32 read fPhases;
     end;

     // Loads and executes the VAE convolutions and pointwise operations.
     { TPasLLMVAELayers }
     TPasLLMVAELayers=class
      private
       fFile:TPasLLMSafeTensors;
       fCache:TStringList;
       fPool:TPasMP;
       fFormat:TPasLLMSafeTensorsDataType;
       fLayout:TPasLLMVAELayout;
       fDeviceStages:TPasLLMInt32;
       fStageOnDevice:boolean;
       function Parameter(const aName:string;const aShape:array of TPasLLMInt64):TPasLLMFloatDynamicArray;
       function ConvWeights(const aName:string;const aInputs,aOutputs,aKernel,aStride,aDilation:TPasLLMInt32;
                            const aTranspose:boolean):TPasLLMVAELayer;
       function SnakeWeights(const aName:string;const aChannels:TPasLLMInt32):TPasLLMVAELayer;
       procedure ConvJob(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;const aFromIndex,aToIndex:TPasMPNativeInt);
       procedure PointJob(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;const aFromIndex,aToIndex:TPasMPNativeInt);
       procedure Parallel(const aData:pointer;const aCount:TPasLLMSizeInt;const aMethod:TPasMPParallelForMethod);
      protected
       property StageOnDevice:boolean read fStageOnDevice;
       procedure CalculateConv(const aName:string;const aLayer:TPasLLMVAELayer;const aInput:TPasLLMVAEPlane;
                               var aOutput:TPasLLMVAEPlane); virtual;
       procedure CalculatePoint(const aName:string;const aLayer:TPasLLMVAELayer;const aInput,aSkip:TPasLLMVAEPlane;
                                var aOutput:TPasLLMVAEPlane); virtual;
      public
       constructor Create(const aFileName:string;const aPrecision:TPasLLMVAEPrecision;const aPool:TPasMP;
                          const aDeviceStages:TPasLLMInt32=TPasLLMOffload.AllLayers;
                          const aLayout:TPasLLMVAELayout=TPasLLMVAELayout.ACEStep);
       destructor Destroy; override;
       procedure Keep(const aValue,aSkip:TPasLLMVAEMemory); virtual;
       procedure SelectStage(const aStage,aCount:TPasLLMInt32);
       function Plane(const aData:TPasLLMFloatDynamicArray;const aChannels:TPasLLMInt32):TPasLLMVAEPlane;
       function Conv(const aName:string;const aInput:TPasLLMVAEPlane;const aOutputs,aKernel,aStride,aDilation:TPasLLMInt32;
                     const aTranspose:boolean=false):TPasLLMVAEPlane;
       function Snake(const aName:string;const aInput:TPasLLMVAEPlane):TPasLLMVAEPlane;
       function Add(const aName:string;const aInput,aSkip:TPasLLMVAEPlane):TPasLLMVAEPlane;
       property Format:TPasLLMSafeTensorsDataType read fFormat;
     end;

function VAEFrameCount(const aElements:TPasLLMInt64;const aChannels:TPasLLMInt32):TPasLLMInt32;

implementation

uses Math,PasLLM.Tensor,PasLLM.Loader.Native,PasLLM.Arch.HTDemucs.Matrix;

// Number of sample frames processed by one convolution tile.
const TileFrames=256;
      TileRows=128;

type TPasLLMVAEJob=record
      Layer:TPasLLMVAELayer;
      Input:TPasLLMFloatDynamicArray;
      Weight:TPasLLMFloatDynamicArray;
      Output:TPasLLMFloatDynamicArray;
      Skip:TPasLLMFloatDynamicArray;
      InFrames:TPasLLMInt32;
      OutFrames:TPasLLMInt32;
      TimeTiles:TPasLLMInt32;
      RowTiles:TPasLLMInt32;
     end;
     PPasLLMVAEJob=^TPasLLMVAEJob;

// Calculate the frame count and check that it fits the tensor representation.
function VAEFrameCount(const aElements:TPasLLMInt64;const aChannels:TPasLLMInt32):TPasLLMInt32;
begin
 if (((aChannels<=0) or (aElements<=0)) or ((aElements mod aChannels)<>0)) or ((aElements div aChannels)>High(TPasLLMInt32)) then begin
  raise EArgumentException.Create('Invalid channel-first VAE input');
 end;
 result:=aElements div aChannels;
end;

{ TPasLLMVAEMemory }

constructor TPasLLMVAEMemory.Create;
begin
 inherited Create;
end;

destructor TPasLLMVAEMemory.Destroy;
begin
 inherited Destroy;
end;

// Store the supplied samples in the tensor's backing buffer.
procedure TPasLLMVAEStorage.Store(const aValues:TPasLLMFloatDynamicArray;const aFormat:TPasLLMSafeTensorsDataType);
var Index:TPasLLMSizeInt;
    Bits:TPasLLMUInt32;
begin

 Device:=nil;
 Format:=aFormat;

 if Format=TPasLLMSafeTensorsDataType.F32 then begin
  Words:=nil;
  Floats:=aValues;
 end else begin

  SetLength(Words,length(aValues));

  for Index:=0 to length(aValues)-1 do begin
   if Format=TPasLLMSafeTensorsDataType.BF16 then begin
    Bits:=PPasLLMUInt32(@aValues[Index])^;
    Words[Index]:=(Bits+($7fff+((Bits shr 16) and 1))) shr 16;
   end else begin
    Words[Index]:=ConvertSingleToHalfRoundToNearestEven(aValues[Index]);
   end;
  end;

  Floats:=nil;

 end;

end;

// Expand the packed values into the layout required by the next layer.
function TPasLLMVAEStorage.Expand:TPasLLMFloatDynamicArray;
var Index:TPasLLMSizeInt;
begin

 if assigned(Device) then begin
  result:=Device.Download;
  exit;
 end;

 result:=Floats;

 if length(Words)>0 then begin

  SetLength(result,length(Words));

  if Format=TPasLLMSafeTensorsDataType.BF16 then begin
   for Index:=0 to length(Words)-1 do begin
    result[Index]:=ConvertBFloat16ToFloat32(Words[Index]);
   end;
  end else begin
   for Index:=0 to length(Words)-1 do begin
    result[Index]:=ConvertFloat16ToFloat32(Words[Index]);
   end;
  end;

 end;

end;

{ TPasLLMVAELayer }

constructor TPasLLMVAELayer.Create;
begin
 inherited Create;
end;

destructor TPasLLMVAELayer.Destroy;
begin
 inherited Destroy;
end;

{ TPasLLMVAELayers }

// Open the VAE weights with the requested precision and stage placement.
constructor TPasLLMVAELayers.Create(const aFileName:string;const aPrecision:TPasLLMVAEPrecision;const aPool:TPasMP;
                                   const aDeviceStages:TPasLLMInt32;const aLayout:TPasLLMVAELayout);
var Tensor:TPasLLMSafeTensorsTensor;
begin

 inherited Create;
 fLayout:=aLayout;
 fDeviceStages:=aDeviceStages;
 fStageOnDevice:=aDeviceStages<>0;

 // Select the worker pool for the host convolution kernels.
 {$if defined(fpc) and defined(linux) and defined(cpu386)}

 // Use the serial kernel on i386 Linux, where parallel job allocation can fault.
 fPool:=nil;
 {$else}
 fPool:=aPool;
 {$ifend}
 fCache:=TStringList.Create;
 fCache.Sorted:=true;
 fCache.CaseSensitive:=true;
 fCache.OwnsObjects:=true;
 fFile:=TPasLLMSafeTensors.Create;
 fFile.LoadFromFile(aFileName);

 if fLayout=TPasLLMVAELayout.MiniMaxMusic3 then begin
  Tensor:=fFile.Find('dec_in_proj.weight');

  if (not assigned(Tensor)) or (Tensor.DataType<>TPasLLMSafeTensorsDataType.F32) then begin
   raise EConvertError.Create('Expected a float32 MiniMax Music 3 vocoder checkpoint');
  end;
 end else if fLayout=TPasLLMVAELayout.YuE2 then begin
  Tensor:=fFile.Find('decoder.layers.0.weight_v');

  if (not assigned(Tensor)) or (Tensor.DataType<>TPasLLMSafeTensorsDataType.F32) then begin
   raise EConvertError.Create('Expected a float32 YuE2 VAE checkpoint');
  end;
 end else begin
  Tensor:=fFile.Find('encoder.conv1.weight_v');

  if (not assigned(Tensor)) or (not (Tensor.DataType in [TPasLLMSafeTensorsDataType.BF16,TPasLLMSafeTensorsDataType.F16])) then begin
   raise EConvertError.Create('Expected a BF16 or FP16 ACE-Step VAE checkpoint');
  end;
 end;

 if aPrecision=TPasLLMVAEPrecision.ReferenceFP32 then begin
  fFormat:=TPasLLMSafeTensorsDataType.F32;
 end else begin
  fFormat:=Tensor.DataType;
 end;

end;

destructor TPasLLMVAELayers.Destroy;
begin
 FreeAndNil(fCache);
 FreeAndNil(fFile);
 inherited Destroy;
end;

// Keep a complete residual stage and its skip connection on the same backend for every tile.
procedure TPasLLMVAELayers.SelectStage(const aStage,aCount:TPasLLMInt32);
begin
 fStageOnDevice:=TPasLLMOffload.UsesDevice(aStage,aCount,fDeviceStages);
end;

procedure TPasLLMVAELayers.Keep(const aValue,aSkip:TPasLLMVAEMemory);
begin
 // Host planes are managed arrays.
end;

// Find the checkpoint parameter and verify its expected dimensions.
function TPasLLMVAELayers.Parameter(const aName:string;const aShape:array of TPasLLMInt64):TPasLLMFloatDynamicArray;
var Tensor:TPasLLMSafeTensorsTensor;
    Index:TPasLLMInt32;
begin

 Tensor:=fFile.Find(aName);

 if ((not assigned(Tensor)) or (length(Tensor.Shape)<>length(aShape))) or
    (not (Tensor.DataType in [TPasLLMSafeTensorsDataType.F16,TPasLLMSafeTensorsDataType.BF16,TPasLLMSafeTensorsDataType.F32])) then begin
  raise EConvertError.Create('Invalid VAE parameter '+aName);
 end;

 // Check the checkpoint dimensions against the convolution layout.
 for Index:=0 to length(aShape)-1 do begin
  if Tensor.Shape[Index]<>aShape[Index] then begin
   raise EConvertError.Create('Invalid VAE parameter shape '+aName);
  end;
 end;

 result:=Tensor.ReadAsFloats;

end;

// Read and prepare the convolution weights for repeated inference.
function TPasLLMVAELayers.ConvWeights(const aName:string;const aInputs,aOutputs,aKernel,aStride,aDilation:TPasLLMInt32;
                                      const aTranspose:boolean):TPasLLMVAELayer;
var Index,Row,Column,Tap,Phase,Count,Rows,Slice,First:TPasLLMInt32;
    Values,Gains,Ordered:TPasLLMFloatDynamicArray;
    Energy:TPasLLMDouble;
    Scale:TPasLLMFloat;
    Plain:boolean;
begin

 Index:=fCache.IndexOf(aName);

 if Index>=0 then begin
  result:=TPasLLMVAELayer(fCache.Objects[Index]);
  exit;
 end;

 // Create and cache the convolution parameters on first use.
 result:=TPasLLMVAELayer.Create;

 try

  result.fInputs:=aInputs;
  result.fOutputs:=aOutputs;
  result.fStride:=aStride;
  result.fDilation:=aDilation;
  result.fPhases:=1;
  result.fPadding:=((aKernel-1)*aDilation) div 2;

  if aStride>1 then begin
   result.fPadding:=(aStride+1) div 2;
  end;

  Rows:=aOutputs;
  Slice:=aInputs*aKernel;
  Plain:=(fLayout=TPasLLMVAELayout.MiniMaxMusic3) and (aName='dec_in_proj');

  if Plain then begin
   Values:=Parameter(aName+'.weight',[aOutputs,aInputs,aKernel]);
  end else if aTranspose then begin
   Rows:=aInputs;
   Slice:=aOutputs*aKernel;
   result.fPhases:=aStride;
   Values:=Parameter(aName+'.weight_v',[aInputs,aOutputs,aKernel]);
  end else begin
   Values:=Parameter(aName+'.weight_v',[aOutputs,aInputs,aKernel]);
  end;

  result.fTaps:=aKernel div result.fPhases;

  // Normalize along all dimensions except the first checkpoint axis.
  if not Plain then begin

   Gains:=Parameter(aName+'.weight_g',[Rows,1,1]);

   for Row:=0 to Rows-1 do begin

    First:=Row*Slice;
    Energy:=0.0;

    for Index:=First to (First+Slice)-1 do begin
     Energy:=Energy+sqr(TPasLLMDouble(Values[Index]));
    end;

    if Energy<=0.0 then begin
     raise EConvertError.Create('Zero weight norm in '+aName);
    end;

    Scale:=Gains[Row]/sqrt(Energy);

    for Index:=First to (First+Slice)-1 do begin
     Values[Index]:=Values[Index]*Scale;
    end;

   end;

  end;

  // Group transpose taps by output phase. Each phase has only two input taps.
  if aTranspose then begin

   SetLength(Ordered,length(Values));
   Count:=0;

   for Phase:=0 to aStride-1 do begin

    First:=(Phase+result.fPadding) mod aStride;

    for Row:=0 to aOutputs-1 do begin
     for Column:=0 to aInputs-1 do begin
      for Tap:=0 to result.fTaps-1 do begin
       Ordered[Count]:=Values[(((Column*aOutputs)+Row)*aKernel)+(First+(Tap*aStride))];
       inc(Count);
      end;
     end;
    end;

   end;

   Values:=Ordered;

  end;

  result.fWeights.Store(Values,fFormat);

  if (aName='decoder.conv2') or (aName='decoder.layers.8') then begin
   SetLength(result.fBias,aOutputs);
  end else begin
   result.fBias:=Parameter(aName+'.bias',[aOutputs]);
  end;

  fCache.AddObject(aName,result);

 except
  FreeAndNil(result);
  raise;
 end;

end;

// Prepare the learned per-channel parameters for the Snake activation.
function TPasLLMVAELayers.SnakeWeights(const aName:string;const aChannels:TPasLLMInt32):TPasLLMVAELayer;
// Numerical floor used by this layer.
const Epsilon:TPasLLMFloat=1e-9;
var Index:TPasLLMInt32;
begin

 Index:=fCache.IndexOf(aName);

 if Index>=0 then begin
  result:=TPasLLMVAELayer(fCache.Objects[Index]);
  exit;
 end;

 result:=TPasLLMVAELayer.Create;

 try

  if fLayout=TPasLLMVAELayout.MiniMaxMusic3 then begin
   // Snake1d stores its frequency directly and uses the same parameter for its gain.
   result.fAlpha:=Parameter(aName+'.alpha',[1,aChannels,1]);
   SetLength(result.fInvBeta,aChannels);
   for Index:=0 to aChannels-1 do begin
    result.fInvBeta[Index]:=1.0/(result.fAlpha[Index]+Epsilon);
   end;
  end else begin

   // SnakeBeta stores the logarithms of its frequency and gain.
   if fLayout=TPasLLMVAELayout.YuE2 then begin
    result.fAlpha:=Parameter(aName+'.alpha',[aChannels]);
    result.fInvBeta:=Parameter(aName+'.beta',[aChannels]);
   end else begin
    result.fAlpha:=Parameter(aName+'.alpha',[1,aChannels,1]);
    result.fInvBeta:=Parameter(aName+'.beta',[1,aChannels,1]);
   end;

   for Index:=0 to aChannels-1 do begin
    result.fAlpha[Index]:=exp(result.fAlpha[Index]);
    result.fInvBeta[Index]:=1.0/(TPasLLMFloat(exp(result.fInvBeta[Index]))+Epsilon);
   end;

  end;

  fCache.AddObject(aName,result);

 except
  FreeAndNil(result);
  raise;
 end;

end;

procedure TPasLLMVAELayers.Parallel(const aData:pointer;const aCount:TPasLLMSizeInt;const aMethod:TPasMPParallelForMethod);
var Granularity:TPasLLMSizeInt;
begin
 if assigned(fPool) and (aCount>1) then begin
  // Channel and time blocks have equal cost. Give each worker a contiguous range.
  Granularity:=max(1,aCount div max(1,fPool.CountJobWorkerThreads));
  fPool.Invoke(fPool.ParallelFor(aData,0,aCount-1,aMethod,Granularity,PasMPDefaultDepth,nil,0,0,0,false));
 end else begin
  aMethod(nil,0,aData,0,aCount-1);
 end;
end;

// Compute the worker's range of convolution outputs.
procedure TPasLLMVAELayers.ConvJob(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;
                                   const aFromIndex,aToIndex:TPasMPNativeInt);
var Job:PPasLLMVAEJob;
    Layer:TPasLLMVAELayer;
    Block,Phase,Start,Count,Row,Rows,Channel,Tap,Index,Frame,Step,Depth,Offset,First,Last,Position:TPasLLMInt32;
    Gathered,Product:TPasLLMFloatDynamicArray;
begin

 Job:=aData;
 Layer:=Job^.Layer;
 Depth:=Layer.fInputs*Layer.fTaps;

 SetLength(Gathered,Depth*TileFrames);
 SetLength(Product,TileRows*TileFrames);

 for Block:=aFromIndex to aToIndex do begin

  Start:=(Block mod Job^.TimeTiles)*TileFrames;
  Row:=((Block div Job^.TimeTiles) mod Job^.RowTiles)*TileRows;
  Phase:=(Block div Job^.TimeTiles) div Job^.RowTiles;
  Count:=min(TileFrames,((((Job^.OutFrames-1)-Phase) div Layer.fPhases)+1)-Start);

  if Count<=0 then begin
   continue;
  end;

  Rows:=min(TileRows,Layer.fOutputs-Row);

  // Gather consecutive columns, explicitly zeroing the two clipped edges.
  for Channel:=0 to Layer.fInputs-1 do begin
   for Tap:=0 to Layer.fTaps-1 do begin

    Offset:=((Channel*Layer.fTaps)+Tap)*Count;

    if Layer.fPhases>1 then begin
     Frame:=(Start+((Phase+Layer.fPadding) div Layer.fStride))-Tap;
     Step:=1;
    end else begin
     Frame:=((Start*Layer.fStride)+(Tap*Layer.fDilation))-Layer.fPadding;
     Step:=Layer.fStride;
    end;

    First:=min(Count,max(0,(((-Frame)+Step)-1) div Step));
    Last:=max(First,min(Count,(((Job^.InFrames-Frame)+Step)-1) div Step));
    FillChar(Gathered[Offset],First*SizeOf(TPasLLMFloat),0);

    if Last>First then begin

     Position:=((Channel*Job^.InFrames)+Frame)+(First*Step);

     if Step=1 then begin
      Move(Job^.Input[Position],Gathered[Offset+First],(Last-First)*SizeOf(TPasLLMFloat));
     end else begin
      for Index:=First to Last-1 do begin
       Gathered[Offset+Index]:=Job^.Input[Position];
       inc(Position,Step);
      end;
     end;

    end;

    if Last<Count then begin
     FillChar(Gathered[Offset+Last],(Count-Last)*SizeOf(TPasLLMFloat),0);
    end;

   end;
  end;

  // Matrix rows cover independent output channels, columns cover consecutive phase positions.
  HTDemucsMultiply(Rows,Count,Depth,@Job^.Weight[((Phase*Layer.fOutputs)+Row)*Depth],Depth,
                   @Gathered[0],Count,@Product[0],Count,false,false);

  for Channel:=0 to Rows-1 do begin

   Position:=(((Row+Channel)*Job^.OutFrames)+(Start*Layer.fPhases))+Phase;

   for Index:=0 to Count-1 do begin
    Job^.Output[Position]:=Product[(Channel*Count)+Index]+Layer.fBias[Row+Channel];
    inc(Position,Layer.fPhases);
   end;

  end;

 end;

end;

procedure TPasLLMVAELayers.CalculateConv(const aName:string;const aLayer:TPasLLMVAELayer;const aInput:TPasLLMVAEPlane;
                                         var aOutput:TPasLLMVAEPlane);
var Job:TPasLLMVAEJob;
begin
 Job.Layer:=aLayer;
 Job.Input:=aInput.Data.Expand;
 Job.Weight:=aLayer.fWeights.Expand;
 Job.InFrames:=aInput.Frames;
 Job.OutFrames:=aOutput.Frames;
 Job.TimeTiles:=(((Job.OutFrames-1) div aLayer.fPhases) div TileFrames)+1;
 Job.RowTiles:=((aLayer.fOutputs+TileRows)-1) div TileRows;
 SetLength(Job.Output,TPasLLMSizeInt(aLayer.fOutputs)*Job.OutFrames);
 Parallel(@Job,(Job.TimeTiles*Job.RowTiles)*aLayer.fPhases,ConvJob);
 aOutput.Data.Store(Job.Output,fFormat);
end;

// Apply the pointwise operation to the worker's range of samples.
procedure TPasLLMVAELayers.PointJob(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;
                                    const aFromIndex,aToIndex:TPasMPNativeInt);
var Job:PPasLLMVAEJob;
    Channel,Index,Offset:TPasLLMInt32;
    Value,Wave,Alpha,InvBeta:TPasLLMFloat;
begin

 Job:=aData;

 for Channel:=aFromIndex to aToIndex do begin

  Offset:=Channel*Job^.InFrames;

  if assigned(Job^.Layer) then begin

   Alpha:=Job^.Layer.fAlpha[Channel];
   InvBeta:=Job^.Layer.fInvBeta[Channel];

   for Index:=Offset to (Offset+Job^.InFrames)-1 do begin
    Value:=Job^.Input[Index];
    Wave:=sin(Alpha*Value);
    Job^.Output[Index]:=Value+(InvBeta*sqr(Wave));
   end;

  end else begin
   for Index:=Offset to (Offset+Job^.InFrames)-1 do begin
    Job^.Output[Index]:=Job^.Input[Index]+Job^.Skip[Index];
   end;
  end;

 end;

end;

procedure TPasLLMVAELayers.CalculatePoint(const aName:string;const aLayer:TPasLLMVAELayer;const aInput,aSkip:TPasLLMVAEPlane;
                                          var aOutput:TPasLLMVAEPlane);
var Job:TPasLLMVAEJob;
begin
 Job.Layer:=aLayer;
 Job.Input:=aInput.Data.Expand;
 Job.Skip:=aSkip.Data.Expand;
 Job.InFrames:=aInput.Frames;
 SetLength(Job.Output,length(Job.Input));
 Parallel(@Job,aInput.Channels,PointJob);
 aOutput.Data.Store(Job.Output,fFormat);
end;

function TPasLLMVAELayers.Plane(const aData:TPasLLMFloatDynamicArray;const aChannels:TPasLLMInt32):TPasLLMVAEPlane;
begin
 result.Channels:=aChannels;
 result.Frames:=VAEFrameCount(length(aData),aChannels);
 result.Data.Store(aData,fFormat);
end;

// Apply the convolution with the requested stride, dilation and padding.
function TPasLLMVAELayers.Conv(const aName:string;const aInput:TPasLLMVAEPlane;const aOutputs,aKernel,aStride,aDilation:TPasLLMInt32;
                               const aTranspose:boolean):TPasLLMVAEPlane;
var Layer:TPasLLMVAELayer;
    Output:TPasLLMVAEPlane;
begin

 Layer:=ConvWeights(aName,aInput.Channels,aOutputs,aKernel,aStride,aDilation,aTranspose);
 Output.Channels:=aOutputs;

 if aTranspose then begin
  if aInput.Frames>(High(TPasLLMInt32) div aStride) then begin
   raise EArgumentException.Create('VAE transpose convolution exceeds the supported frame count');
  end;

  Output.Frames:=(aInput.Frames*aStride)-(aStride mod 2);
 end else begin
  Output.Frames:=aInput.Frames div aStride;
 end;

 if Output.Frames<1 then begin
  raise EArgumentException.Create('Audio is too short for the VAE');
 end;

 if (TPasLLMInt64(Output.Frames)*aOutputs)>min(TPasLLMInt64(High(TPasLLMInt32)),TPasLLMInt64(High(TPasLLMSizeInt) div SizeOf(TPasLLMFloat))) then begin
  raise EArgumentException.Create('VAE feature map exceeds the supported size');
 end;

 CalculateConv(aName,Layer,aInput,Output);
 result:=Output;

end;

function TPasLLMVAELayers.Snake(const aName:string;const aInput:TPasLLMVAEPlane):TPasLLMVAEPlane;
var Empty,Output:TPasLLMVAEPlane;
begin
 Empty:=Default(TPasLLMVAEPlane);
 Output.Channels:=aInput.Channels;
 Output.Frames:=aInput.Frames;
 CalculatePoint(aName,SnakeWeights(aName,aInput.Channels),aInput,Empty,Output);
 result:=Output;
end;

function TPasLLMVAELayers.Add(const aName:string;const aInput,aSkip:TPasLLMVAEPlane):TPasLLMVAEPlane;
var Output:TPasLLMVAEPlane;
begin
 Output.Channels:=aInput.Channels;
 Output.Frames:=aInput.Frames;
 CalculatePoint(aName,nil,aInput,aSkip,Output);
 result:=Output;
end;

end.
