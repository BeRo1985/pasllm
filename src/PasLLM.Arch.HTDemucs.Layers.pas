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
unit PasLLM.Arch.HTDemucs.Layers;
{$i PasLLM.inc}

interface

uses SysUtils,PasLLM.Types,PasLLM.SafeTensors;

type TPasLLMDemucsTensor=record
      Channels:TPasLLMSizeInt;
      Bins:TPasLLMSizeInt;
      Frames:TPasLLMSizeInt;
      Data:TPasLLMFloatDynamicArray;
     end;

     TPasLLMDemucsWeight=record
      Shape:TPasLLMSafeTensorsShape;
      Data:TPasLLMFloatDynamicArray;
     end;
     TPasLLMDemucsWeights=array of TPasLLMDemucsWeight;

     // Loads the separator weights and applies its CPU layers.
     { TPasLLMDemucsLayers }
     TPasLLMDemucsLayers=class
      private
       fFile:TPasLLMSafeTensors;
       fWeights:TPasLLMDemucsWeights;
       function Convolve(const aInput:TPasLLMDemucsTensor;const aName:string;const aFrequency:boolean;
                         const aStride,aDilation:TPasLLMSizeInt):TPasLLMDemucsTensor;
       function Expand(const aInput:TPasLLMDemucsTensor;const aName:string;const aFrequency:boolean;
                       const aLength:TPasLLMSizeInt):TPasLLMDemucsTensor;
       procedure GroupNorm(var aInput:TPasLLMDemucsTensor;const aName:string);
       procedure Residual(var aInput:TPasLLMDemucsTensor;const aName:string);
       function Attention(const aQuery,aMemory:TPasLLMDemucsTensor;const aName:string):TPasLLMDemucsTensor;
      public
       constructor Create(const aPath:string);
       destructor Destroy; override;
       function Weight(const aName:string):TPasLLMDemucsWeight;
       function Linear(const aInput:TPasLLMDemucsTensor;const aName:string):TPasLLMDemucsTensor;
       function Encode(const aInput:TPasLLMDemucsTensor;const aName:string;const aFrequency:boolean):TPasLLMDemucsTensor;
       function Decode(const aInput,aSkip:TPasLLMDemucsTensor;const aName:string;const aFrequency,aLast:boolean;
                       const aLength:TPasLLMSizeInt;out aPre:TPasLLMDemucsTensor):TPasLLMDemucsTensor;
       function LayerNorm(const aInput:TPasLLMDemucsTensor;const aName:string):TPasLLMDemucsTensor;
       function Transformer(const aInput,aMemory:TPasLLMDemucsTensor;const aName:string;const aCross:boolean):TPasLLMDemucsTensor;
     end;

function HTDemucsTensor(const aChannels,aBins,aFrames:TPasLLMSizeInt):TPasLLMDemucsTensor;
procedure HTDemucsMoments(const aData:TPasLLMFloatDynamicArray;out aMean,aStd:TPasLLMFloat);

implementation

uses Math,PasLLM.Arch.HTDemucs.Matrix;

// Variance floor used during normalization.
const NormEpsilon:TPasLLMFloat=1e-5;
      TileSize=2048;
      ActivationResolution=2048;
      ActivationLimit=12;
      ActivationCount=2*ActivationLimit*ActivationResolution;

type TPasLLMDemucsLookup=array[0..ActivationCount] of TPasLLMFloat;
     TPasLLMDemucsDoubles=array of TPasLLMDouble;

var GELUTable:TPasLLMDemucsLookup;
    SigmoidTable:TPasLLMDemucsLookup;

// Tabulate the smooth nonlinearities once. Linear interpolation is accurate to FP32.
procedure InitializeActivations;
var Index:TPasLLMSizeInt;
    Value,Ratio,Polynomial,ErrorFunction:TPasLLMDouble;
begin

 for Index:=0 to ActivationCount do begin

  Value:=(TPasLLMDouble(Index)/ActivationResolution)-ActivationLimit;
  Ratio:=1.0/(1.0+((0.3275911/sqrt(2.0))*abs(Value)));
  Polynomial:=(1.061405429*Ratio)-1.453152027;
  Polynomial:=(Polynomial*Ratio)+1.421413741;
  Polynomial:=(Polynomial*Ratio)-0.284496736;
  Polynomial:=(Polynomial*Ratio)+0.254829592;
  ErrorFunction:=1.0-((Polynomial*Ratio)*exp((-0.5)*sqr(Value)));

  if Value<0 then begin
   ErrorFunction:=-ErrorFunction;
  end;

  GELUTable[Index]:=(0.5*Value)*(1.0+ErrorFunction);
  SigmoidTable[Index]:=1.0/(1.0+exp(-Value));

 end;

end;

function HTDemucsTensor(const aChannels,aBins,aFrames:TPasLLMSizeInt):TPasLLMDemucsTensor;
begin
 result.Data:=nil;
 result.Channels:=aChannels;
 result.Bins:=aBins;
 result.Frames:=aFrames;
 SetLength(result.Data,(aChannels*aBins)*aFrames);
end;

// Accumulate the mean and variance of the samples.
procedure HTDemucsMoments(const aData:TPasLLMFloatDynamicArray;out aMean,aStd:TPasLLMFloat);
var Index:TPasLLMSizeInt;
    Sum,Mean,Delta:TPasLLMDouble;
begin

 if length(aData)<2 then begin
  raise EArgumentException.Create('At least two samples required for sample variance');
 end;

 // Accumulate the waveform statistics in double precision.
 Sum:=0.0;

 for Index:=0 to length(aData)-1 do begin
  Sum:=Sum+aData[Index];
 end;

 Mean:=Sum/length(aData);
 aMean:=Mean;
 Sum:=0.0;

 for Index:=0 to length(aData)-1 do begin
  Delta:=aData[Index]-Mean;
  Sum:=Sum+sqr(Delta);
 end;

 aStd:=sqrt(Sum/(length(aData)-1));

end;

// Interpolate between adjacent entries using a positive grid coordinate.
function Lookup(const aTable:TPasLLMDemucsLookup;const aValue:TPasLLMFloat):TPasLLMFloat; inline;
var Index:TPasLLMSizeInt;
    Fraction:TPasLLMFloat;
begin
 Fraction:=aValue*ActivationResolution;
 Index:=floor(Fraction);
 Fraction:=Fraction-Index;
 inc(Index,ActivationLimit*ActivationResolution);
 result:=aTable[Index]+(Fraction*(aTable[Index+1]-aTable[Index]));
end;

// Apply the activation function to the feature values.
procedure Activate(var aTensor:TPasLLMDemucsTensor);
var Index:TPasLLMSizeInt;
    Value:TPasLLMFloat;
begin
 for Index:=0 to length(aTensor.Data)-1 do begin
  Value:=aTensor.Data[Index];
  if Value<=(-ActivationLimit) then begin
   aTensor.Data[Index]:=0.0;
  end else if Value<ActivationLimit then begin
   aTensor.Data[Index]:=Lookup(GELUTable,Value);
  end;
 end;
end;

// Apply the learned gate to the corresponding feature channels.
procedure Gate(var aTensor:TPasLLMDemucsTensor);
var Index,Count:TPasLLMSizeInt;
    Value,Scale:TPasLLMFloat;
begin

 Count:=length(aTensor.Data) div 2;

 for Index:=0 to Count-1 do begin

  Value:=aTensor.Data[Count+Index];

  if abs(Value)>=ActivationLimit then begin
   if Value>=0 then begin
    Scale:=1.0/(1.0+exp(-Value));
   end else begin
    Scale:=exp(Value);
    Scale:=Scale/(1.0+Scale);
   end;
  end else begin
   Scale:=Lookup(SigmoidTable,Value);
  end;

  aTensor.Data[Index]:=aTensor.Data[Index]*Scale;

 end;

 aTensor.Channels:=aTensor.Channels div 2;
 SetLength(aTensor.Data,Count);

end;

{ TPasLLMDemucsLayers }

constructor TPasLLMDemucsLayers.Create(const aPath:string);
begin
 inherited Create;
 fFile:=TPasLLMSafeTensors.Create;
 fFile.LoadFromFile(aPath);
 if fFile.GetMetaData('klass')<>'demucs.htdemucs.HTDemucs' then begin
  raise EArgumentException.Create('Expected an HTDemucs checkpoint');
 end;
 SetLength(fWeights,fFile.Count);
end;

destructor TPasLLMDemucsLayers.Destroy;
begin
 FreeAndNil(fFile);
 inherited Destroy;
end;

// Look up the named weight tensor in the checkpoint.
function TPasLLMDemucsLayers.Weight(const aName:string):TPasLLMDemucsWeight;
var Index,Dimension:TPasLLMSizeInt;
    Elements:TPasLLMInt64;
    Tensor:TPasLLMSafeTensorsTensor;
begin

 Index:=fFile.IndexOf(aName);

 if Index<0 then begin
  raise EArgumentException.Create('Missing HTDemucs weight '+aName);
 end;

 // Expand a checkpoint tensor on its first use.
 if not assigned(fWeights[Index].Data) then begin

  Tensor:=fFile[Index];
  Elements:=1;

  if ((Tensor.DataType<>TPasLLMSafeTensorsDataType.F16) or (length(Tensor.Shape)<1)) or (length(Tensor.Shape)>4) then begin
   raise EArgumentException.Create('Expected an FP16 HTDemucs weight '+aName);
  end;

  // Validate each weight dimension before allocating its expanded representation.
  for Dimension:=0 to length(Tensor.Shape)-1 do begin
   if (Tensor.Shape[Dimension]<1) or (Tensor.Shape[Dimension]>2048) then begin
    raise EArgumentException.Create('Invalid HTDemucs weight dimensions '+aName);
   end;

   Elements:=Elements*Tensor.Shape[Dimension];
  end;

  if ((Elements*2)<>Tensor.DataSize) or (Elements>(high(TPasLLMSizeInt) div SizeOf(TPasLLMFloat))) then begin
   raise EArgumentException.Create('Invalid HTDemucs weight extent '+aName);
  end;

  fWeights[Index].Shape:=Tensor.Shape;
  fWeights[Index].Data:=Tensor.ReadAsFloats;

 end;

 result:=fWeights[Index];

end;

// Add the learned bias to each output channel.
procedure AddBias(var aTensor:TPasLLMDemucsTensor;const aBias:TPasLLMFloatDynamicArray);
var Channel,Index,Plane,Offset:TPasLLMSizeInt;
    Bias:TPasLLMFloat;
begin

 Plane:=aTensor.Bins*aTensor.Frames;

 if length(aBias)<>aTensor.Channels then begin
  raise EArgumentException.Create('Incompatible projection bias');
 end;

 // Broadcast each bias over the corresponding channel plane.
 for Channel:=0 to aTensor.Channels-1 do begin

  Bias:=aBias[Channel];
  Offset:=Channel*Plane;

  for Index:=Offset to (Offset+Plane)-1 do begin
   aTensor.Data[Index]:=aTensor.Data[Index]+Bias;
  end;

 end;

end;

// Project the channels through the learned weights.
function Project(const aInput:TPasLLMDemucsTensor;const aMatrix,aBias:TPasLLMDemucsWeight;
                 const aFirst,aCount:TPasLLMSizeInt):TPasLLMDemucsTensor;
var Plane:TPasLLMSizeInt;
begin

 Plane:=aInput.Bins*aInput.Frames;

 if ((((length(aMatrix.Shape)<2) or (aMatrix.Shape[1]<>aInput.Channels)) or (aMatrix.Shape[0]<>length(aBias.Data))) or
    ((aFirst+aCount)>aMatrix.Shape[0])) or
    (length(aMatrix.Data)<>(length(aBias.Data)*aInput.Channels)) then begin
  raise EArgumentException.Create('Incompatible HTDemucs projection');
 end;

 result:=HTDemucsTensor(aCount,aInput.Bins,aInput.Frames);
 HTDemucsMultiply(aCount,Plane,aInput.Channels,@aMatrix.Data[aFirst*aInput.Channels],aInput.Channels,@aInput.Data[0],Plane,
          @result.Data[0],Plane,false,false);
 AddBias(result,copy(aBias.Data,aFirst,aCount));

end;

function TPasLLMDemucsLayers.Linear(const aInput:TPasLLMDemucsTensor;const aName:string):TPasLLMDemucsTensor;
var Bias:TPasLLMDemucsWeight;
begin
 Bias:=Weight(aName+'.bias');
 result:=Project(aInput,Weight(aName+'.weight'),Bias,0,length(Bias.Data));
end;

// Gather a tile of a zero-padded receptor field. Contiguous stretches use a single copy.
procedure Gather(const aInput:TPasLLMDemucsTensor;const aStart,aCount,aFrames,aKernelBins,aKernelFrames,
                 aStrideBins,aStrideFrames,aPadBins,aPadFrames,aDilation:TPasLLMSizeInt;var aTile:TPasLLMFloatDynamicArray);
var Channel,BinTap,FrameTap,Position,Dest,Index,Bin,Frame,Run,Source,Skip,Valid:TPasLLMSizeInt;
begin

 Dest:=0;

 for Channel:=0 to aInput.Channels-1 do begin
  for BinTap:=0 to aKernelBins-1 do begin
   for FrameTap:=0 to aKernelFrames-1 do begin

    Position:=aStart;

    while Position<(aStart+aCount) do begin

     // Keep each run within one output frequency bin.
     Bin:=(((Position div aFrames)*aStrideBins)+BinTap)-aPadBins;
     Frame:=Position mod aFrames;
     Run:=min(aFrames-Frame,(aStart+aCount)-Position);
     Frame:=((Frame*aStrideFrames)+(FrameTap*aDilation))-aPadFrames;

     if (Bin<0) or (Bin>=aInput.Bins) then begin
      FillChar(aTile[Dest],Run*SizeOf(TPasLLMFloat),0);
     end else begin

      Source:=((Channel*aInput.Bins)+Bin)*aInput.Frames;

      if aStrideFrames=1 then begin

       // Split a contiguous input run into left padding, valid samples and right padding.
       Skip:=min(Run,max(0,-Frame));
       Valid:=max(0,min(Run-Skip,(aInput.Frames-Frame)-Skip));

       if Skip>0 then begin
        FillChar(aTile[Dest],Skip*SizeOf(TPasLLMFloat),0);
       end;

       if Valid>0 then begin
        Move(aInput.Data[(Source+Frame)+Skip],aTile[Dest+Skip],Valid*SizeOf(TPasLLMFloat));
       end;

       if (Skip+Valid)<Run then begin
        FillChar(aTile[(Dest+Skip)+Valid],((Run-Skip)-Valid)*SizeOf(TPasLLMFloat),0);
       end;

      end else begin

       // Gather strided frames individually and zero samples outside the input.
       for Index:=0 to Run-1 do begin
        if (Frame>=0) and (Frame<aInput.Frames) then begin
         aTile[Dest+Index]:=aInput.Data[Source+Frame];
        end else begin
         aTile[Dest+Index]:=0.0;
        end;

        inc(Frame,aStrideFrames);
       end;
      end;

     end;

     inc(Position,Run);
     inc(Dest,Run);

    end;

   end;
  end;
 end;

end;

// Apply the convolution over the channel and sample dimensions.
function TPasLLMDemucsLayers.Convolve(const aInput:TPasLLMDemucsTensor;const aName:string;const aFrequency:boolean;
                                      const aStride,aDilation:TPasLLMSizeInt):TPasLLMDemucsTensor;
var Matrix,Bias:TPasLLMDemucsWeight;
    KernelBins,KernelFrames,StrideBins,StrideFrames,PadBins,PadFrames,Plane,Inner,Start,Count:TPasLLMSizeInt;
    Tile:TPasLLMFloatDynamicArray;
begin

 Matrix:=Weight(aName+'.weight');
 Bias:=Weight(aName+'.bias');

 if (length(Matrix.Shape)<3) or (Matrix.Shape[0]<>length(Bias.Data)) then begin
  raise EArgumentException.Create('Incompatible convolution shape '+aName);
 end;

 KernelBins:=1;

 if length(Matrix.Shape)=4 then begin
  KernelBins:=Matrix.Shape[2];
 end;

 KernelFrames:=Matrix.Shape[length(Matrix.Shape)-1];

 if (aStride=1) and ((KernelBins*KernelFrames)=1) then begin
  result:=Project(aInput,Matrix,Bias,0,length(Bias.Data));
  exit;
 end;

 if aFrequency then begin
  StrideBins:=aStride;
  StrideFrames:=1;
 end else begin
  StrideBins:=1;
  StrideFrames:=aStride;
 end;

 // Derive the padding for the selected stride and kernel size.
 PadBins:=(KernelBins div 2) div max(1,StrideBins div 2);
 PadFrames:=((KernelFrames div 2)*aDilation) div max(1,StrideFrames div 2);
 Inner:=(aInput.Channels*KernelBins)*KernelFrames;

 if (Matrix.Shape[1]<>aInput.Channels) or (length(Matrix.Data)<>(Inner*length(Bias.Data))) then begin
  raise EArgumentException.Create('Incompatible convolution '+aName);
 end;

 result:=HTDemucsTensor(length(Bias.Data),((aInput.Bins+StrideBins)-1) div StrideBins,
                        ((aInput.Frames+StrideFrames)-1) div StrideFrames);
 Plane:=result.Bins*result.Frames;

 // Bound the temporary columns independently of the length of the recording.
 SetLength(Tile,Inner*min(TileSize,Plane));
 Start:=0;

 while Start<Plane do begin
  Count:=min(TileSize,Plane-Start);
  Gather(aInput,Start,Count,result.Frames,KernelBins,KernelFrames,StrideBins,StrideFrames,PadBins,PadFrames,aDilation,Tile);
  HTDemucsMultiply(result.Channels,Count,Inner,@Matrix.Data[0],Inner,@Tile[0],Count,@result.Data[Start],Plane,false,false);
  inc(Start,Count);
 end;

 AddBias(result,Bias.Data);

end;

// The forward window has eight taps, stride four and a crop of two on the left.
function TPasLLMDemucsLayers.Expand(const aInput:TPasLLMDemucsTensor;const aName:string;const aFrequency:boolean;
                                    const aLength:TPasLLMSizeInt):TPasLLMDemucsTensor;
var Matrix,Bias:TPasLLMDemucsWeight;
    Tile:TPasLLMFloatDynamicArray;
    Start,Count,Plane,OutPlane,Channel,Tap,Index,Position,Target,Row,Step,Bin,Frame:TPasLLMSizeInt;
begin

 Matrix:=Weight(aName+'.weight');
 Bias:=Weight(aName+'.bias');

 if (((length(Matrix.Shape)<3) or (Matrix.Shape[0]<>aInput.Channels)) or (Matrix.Shape[1]<>length(Bias.Data))) or
    (length(Matrix.Data)<>((8*aInput.Channels)*length(Bias.Data))) then begin
  raise EArgumentException.Create('Incompatible transposed convolution '+aName);
 end;

 if aFrequency then begin
  result:=HTDemucsTensor(length(Bias.Data),aInput.Bins*4,aInput.Frames);
 end else begin
  result:=HTDemucsTensor(length(Bias.Data),1,aLength);
 end;

 // Allocate the working tile for the transposed convolution.
 Plane:=aInput.Bins*aInput.Frames;
 OutPlane:=result.Bins*result.Frames;
 SetLength(Tile,(result.Channels*8)*min(TileSize,Plane));
 Start:=0;

 while Start<Plane do begin

  Count:=min(TileSize,Plane-Start);
  HTDemucsMultiply(result.Channels*8,Count,aInput.Channels,@Matrix.Data[0],result.Channels*8,@aInput.Data[Start],Plane,
           @Tile[0],Count,true,false);

  for Channel:=0 to result.Channels-1 do begin
   for Tap:=0 to 7 do begin

    Row:=((Channel*8)+Tap)*Count;
    Index:=0;

    while Index<Count do begin

     Position:=Start+Index;

     if aFrequency then begin

      Frame:=Position mod aInput.Frames;
      Bin:=(((Position div aInput.Frames)*4)+Tap)-2;
      Step:=min(Count-Index,aInput.Frames-Frame);

      if (Bin>=0) and (Bin<result.Bins) then begin
       Target:=((Channel*OutPlane)+(Bin*result.Frames))+Frame;

       for Position:=0 to Step-1 do begin
        result.Data[Target+Position]:=result.Data[Target+Position]+Tile[(Row+Index)+Position];
       end;
      end;

      inc(Index,Step);

     end else begin

      Frame:=((Position*4)+Tap)-2;

      if (Frame>=0) and (Frame<aLength) then begin
       Target:=(Channel*OutPlane)+Frame;
       result.Data[Target]:=result.Data[Target]+Tile[Row+Index];
      end;

      inc(Index);

     end;

    end;

   end;
  end;

  inc(Start,Count);

 end;

 AddBias(result,Bias.Data);

end;

// Normalize all channels and samples within each frequency slice.
procedure TPasLLMDemucsLayers.GroupNorm(var aInput:TPasLLMDemucsTensor;const aName:string);
var Scale,Bias:TPasLLMDemucsWeight;
    Bin,Channel,Index,Start,Count:TPasLLMSizeInt;
    Sum,SumSquares,Value,Mean,InvStd:TPasLLMDouble;
    Multiplier,Offset:TPasLLMFloat;
begin

 Scale:=Weight(aName+'.weight');
 Bias:=Weight(aName+'.bias');

 if (length(Scale.Data)<>aInput.Channels) or (length(Bias.Data)<>aInput.Channels) then begin
  raise EArgumentException.Create('Incompatible group normalization '+aName);
 end;

 Count:=aInput.Channels*aInput.Frames;

 for Bin:=0 to aInput.Bins-1 do begin

  Sum:=0.0;
  SumSquares:=0.0;

  for Channel:=0 to aInput.Channels-1 do begin

   Start:=((Channel*aInput.Bins)+Bin)*aInput.Frames;

   for Index:=Start to (Start+aInput.Frames)-1 do begin
    Value:=aInput.Data[Index];
    Sum:=Sum+Value;
    SumSquares:=SumSquares+sqr(Value);
   end;

  end;

  Mean:=Sum/Count;
  InvStd:=1.0/sqrt(max(0.0,(SumSquares/Count)-sqr(Mean))+NormEpsilon);

  for Channel:=0 to aInput.Channels-1 do begin

   Multiplier:=InvStd*Scale.Data[Channel];
   Offset:=Bias.Data[Channel]-(Mean*Multiplier);
   Start:=((Channel*aInput.Bins)+Bin)*aInput.Frames;

   for Index:=Start to (Start+aInput.Frames)-1 do begin
    aInput.Data[Index]:=(aInput.Data[Index]*Multiplier)+Offset;
   end;

  end;

 end;

end;

// Accumulate the source values with the supplied scale.
procedure AddScaled(var aInput:TPasLLMDemucsTensor;const aDelta:TPasLLMDemucsTensor;const aScale:TPasLLMDemucsWeight);
var Channel,Index,Start,Plane:TPasLLMSizeInt;
    Scale:TPasLLMFloat;
begin

 if (length(aInput.Data)<>length(aDelta.Data)) or (aInput.Channels<>length(aScale.Data)) then begin
  raise EArgumentException.Create('Incompatible residual');
 end;

 Plane:=aInput.Bins*aInput.Frames;

 for Channel:=0 to aInput.Channels-1 do begin

  Scale:=aScale.Data[Channel];
  Start:=Channel*Plane;

  for Index:=Start to (Start+Plane)-1 do begin
   aInput.Data[Index]:=aInput.Data[Index]+(aDelta.Data[Index]*Scale);
  end;

 end;

end;

// Apply the residual block and merge its skip connection.
procedure TPasLLMDemucsLayers.Residual(var aInput:TPasLLMDemucsTensor;const aName:string);
var Layer:TPasLLMSizeInt;
    Prefix:string;
    Delta:TPasLLMDemucsTensor;
begin
 for Layer:=0 to 1 do begin
  Prefix:=(aName+'.dconv.layers.')+IntToStr(Layer);
  Delta:=Convolve(aInput,Prefix+'.0',false,1,1 shl Layer);
  GroupNorm(Delta,Prefix+'.1');
  Activate(Delta);
  Delta:=Linear(Delta,Prefix+'.3');
  GroupNorm(Delta,Prefix+'.4');
  Gate(Delta);
  AddScaled(aInput,Delta,Weight(Prefix+'.6.scale'));
 end;
end;

function TPasLLMDemucsLayers.Encode(const aInput:TPasLLMDemucsTensor;const aName:string;const aFrequency:boolean):TPasLLMDemucsTensor;
var Hidden:TPasLLMDemucsTensor;
begin
 Hidden:=Convolve(aInput,aName+'.conv',aFrequency,4,1);
 Activate(Hidden);
 Residual(Hidden,aName);
 result:=Linear(Hidden,aName+'.rewrite');
 Gate(result);
end;

// Decode the model output into the requested audio representation.
function TPasLLMDemucsLayers.Decode(const aInput,aSkip:TPasLLMDemucsTensor;const aName:string;const aFrequency,aLast:boolean;
                                    const aLength:TPasLLMSizeInt;out aPre:TPasLLMDemucsTensor):TPasLLMDemucsTensor;
var Index:TPasLLMSizeInt;
    Hidden:TPasLLMDemucsTensor;
begin

 if ((aInput.Channels<>aSkip.Channels) or (aInput.Bins<>aSkip.Bins)) or (aInput.Frames<>aSkip.Frames) then begin
  raise EArgumentException.Create('Incompatible decoder skip '+aName);
 end;

 Hidden:=HTDemucsTensor(aInput.Channels,aInput.Bins,aInput.Frames);

 for Index:=0 to length(Hidden.Data)-1 do begin
  Hidden.Data[Index]:=aInput.Data[Index]+aSkip.Data[Index];
 end;

 aPre:=Convolve(Hidden,aName+'.rewrite',aFrequency,1,1);
 Gate(aPre);
 Residual(aPre,aName);
 result:=Expand(aPre,aName+'.conv_tr',aFrequency,aLength);

 if not aLast then begin
  Activate(result);
 end;

end;

// Normalize each feature row with the learned scale and bias.
function TPasLLMDemucsLayers.LayerNorm(const aInput:TPasLLMDemucsTensor;const aName:string):TPasLLMDemucsTensor;
var Scale,Bias:TPasLLMDemucsWeight;
    Means,Factors:TPasLLMDemucsDoubles;
    Channel,Index,Start,Plane:TPasLLMSizeInt;
    Value:TPasLLMDouble;
begin

 Scale:=Weight(aName+'.weight');
 Bias:=Weight(aName+'.bias');

 if (length(Scale.Data)<>aInput.Channels) or (length(Bias.Data)<>aInput.Channels) then begin
  raise EArgumentException.Create('Incompatible layer normalization '+aName);
 end;

 result:=HTDemucsTensor(aInput.Channels,aInput.Bins,aInput.Frames);
 Plane:=aInput.Bins*aInput.Frames;

 SetLength(Means,Plane);
 SetLength(Factors,Plane);

 for Channel:=0 to aInput.Channels-1 do begin

  Start:=Channel*Plane;

  for Index:=0 to Plane-1 do begin
   Value:=aInput.Data[Start+Index];
   Means[Index]:=Means[Index]+Value;
   Factors[Index]:=Factors[Index]+sqr(Value);
  end;

 end;

 // Convert accumulated sums and squares into normalization factors.
 for Index:=0 to Plane-1 do begin
  Means[Index]:=Means[Index]/aInput.Channels;
  Factors[Index]:=1.0/sqrt(max(0.0,(Factors[Index]/aInput.Channels)-sqr(Means[Index]))+NormEpsilon);
 end;

 // Normalize each channel with the statistics of its spatial position.
 for Channel:=0 to aInput.Channels-1 do begin

  Start:=Channel*Plane;

  for Index:=0 to Plane-1 do begin
   Value:=(aInput.Data[Start+Index]-Means[Index])*Factors[Index];
   result.Data[Start+Index]:=(Value*Scale.Data[Channel])+Bias.Data[Channel];
  end;

 end;

end;

// Compute eight dense attention heads, bounding score storage by a block of query tokens.
function TPasLLMDemucsLayers.Attention(const aQuery,aMemory:TPasLLMDemucsTensor;const aName:string):TPasLLMDemucsTensor;
// Query rows processed together in an attention tile.
const QueryBlock=128;
var Matrix,Bias:TPasLLMDemucsWeight;
    Query,Key,Value,Joined:TPasLLMDemucsTensor;
    Scores:TPasLLMFloatDynamicArray;
    Head,Width,QueryCount,KeyCount,Start,Count,Row,Index,Offset:TPasLLMSizeInt;
    Maximum,InvWidth:TPasLLMFloat;
    Sum:TPasLLMDouble;
begin

 Matrix:=Weight(aName+'.in_proj_weight');
 Bias:=Weight(aName+'.in_proj_bias');

 if ((aQuery.Channels<>512) or (aMemory.Channels<>512)) or (length(Bias.Data)<>(3*aQuery.Channels)) then begin
  raise EArgumentException.Create('Incompatible HTDemucs attention '+aName);
 end;

 // Project the queries, keys and values before computing attention.
 Query:=Project(aQuery,Matrix,Bias,0,aQuery.Channels);
 Key:=Project(aMemory,Matrix,Bias,aQuery.Channels,aQuery.Channels);
 Value:=Project(aMemory,Matrix,Bias,2*aQuery.Channels,aQuery.Channels);
 Width:=aQuery.Channels div 8;
 QueryCount:=aQuery.Frames;
 KeyCount:=aMemory.Frames;
 InvWidth:=1.0/sqrt(TPasLLMDouble(Width));
 Joined:=HTDemucsTensor(aQuery.Channels,1,QueryCount);
 SetLength(Scores,QueryBlock*KeyCount);

 for Head:=0 to 7 do begin

  Start:=0;

  while Start<QueryCount do begin

   Count:=min(QueryBlock,QueryCount-Start);
   HTDemucsMultiply(Count,KeyCount,Width,@Query.Data[((Head*Width)*QueryCount)+Start],QueryCount,
            @Key.Data[(Head*Width)*KeyCount],KeyCount,@Scores[0],KeyCount,true,false);

   for Row:=0 to Count-1 do begin

    Offset:=Row*KeyCount;
    Maximum:=Scores[Offset];

    for Index:=Offset+1 to (Offset+KeyCount)-1 do begin
     if Scores[Index]>Maximum then begin
      Maximum:=Scores[Index];
     end;
    end;

    Sum:=0.0;

    for Index:=Offset to (Offset+KeyCount)-1 do begin
     Scores[Index]:=exp((Scores[Index]-Maximum)*InvWidth);
     Sum:=Sum+Scores[Index];
    end;

    Sum:=1.0/Sum;

    for Index:=Offset to (Offset+KeyCount)-1 do begin
     Scores[Index]:=Scores[Index]*Sum;
    end;

   end;

   HTDemucsMultiply(Width,Count,KeyCount,@Value.Data[(Head*Width)*KeyCount],KeyCount,@Scores[0],KeyCount,
            @Joined.Data[((Head*Width)*QueryCount)+Start],QueryCount,false,true);
   inc(Start,Count);

  end;

 end;

 // Project the concatenated heads back to the residual width.
 result:=Linear(Joined,aName+'.out_proj');

end;

// Apply the transformer blocks to the time and frequency streams.
function TPasLLMDemucsLayers.Transformer(const aInput,aMemory:TPasLLMDemucsTensor;const aName:string;const aCross:boolean):TPasLLMDemucsTensor;
var Query,Memory,Delta:TPasLLMDemucsTensor;
    FFNorm:string;
begin

 Query:=LayerNorm(aInput,aName+'.norm1');

 if aCross then begin
  Memory:=LayerNorm(aMemory,aName+'.norm2');
  Delta:=Attention(Query,Memory,aName+'.cross_attn');
  FFNorm:=aName+'.norm3';
 end else begin
  Delta:=Attention(Query,Query,aName+'.self_attn');
  FFNorm:=aName+'.norm2';
 end;

 result:=aInput;
 result.Data:=copy(aInput.Data);
 AddScaled(result,Delta,Weight(aName+'.gamma_1.scale'));
 Delta:=LayerNorm(result,FFNorm);
 Delta:=Linear(Delta,aName+'.linear1');
 Activate(Delta);
 Delta:=Linear(Delta,aName+'.linear2');
 AddScaled(result,Delta,Weight(aName+'.gamma_2.scale'));
 GroupNorm(result,aName+'.norm_out');

end;

initialization
 InitializeActivations;
end.
