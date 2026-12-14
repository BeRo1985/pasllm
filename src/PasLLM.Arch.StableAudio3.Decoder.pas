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
unit PasLLM.Arch.StableAudio3.Decoder;
{$i PasLLM.inc}

interface

uses PasMP,PasLLM.Types,PasLLM.Backend.Vulkan;

// Each latent row has 256 features. The result contains both cropped channels in planar order.
function PasLLMStableAudio3Decode(const aRoot:string;const aLatents:TPasLLMFloatDynamicArray;
                                  const aSamples:TPasLLMInt32;const aSeed:TPasLLMUInt64;
                                  const aPool:TPasMP;const aGPU:TPasLLMBackendVulkan;
                                  const aProgress:TPasLLMCountProgress):TPasLLMFloatDynamicArray;

implementation

uses SysUtils,Math,PasLLM.SafeTensors,PasLLM.Backend.GPU,PasLLM.Arch.ACEStep.Condition.Layers,
     PasLLM.Arch.ACEStep.Condition.GPU,PasLLM.Arch.ACEStep.VAE,PasLLM.Arch.HeartMuLa.Transformer;

const LatentWidth=256;
      Stride=16;
      GroupRows=(1+Stride)*2;
      HeadWidth=64;
      RotaryPairs=16;
      BlockCount=6;
      PatchWidth=256;
      PatchChannels=2*PatchWidth;
      SamplesPerLatent=Stride*PatchWidth;
      ChunkSize=128;
      Overlap=32;
      Base='pretransform.model.decoder.layers.';
      Resampler=Base+'3.';
      SoftNoise:TPasLLMFloat=0.001;
      TokenNoise:TPasLLMFloat=0.01;

type TPasLLMStableAudio3DyT=record
      Alpha:TPasLLMFloat;
      Gamma:TPasLLMFloatDynamicArray;
      Beta:TPasLLMFloatDynamicArray;
     end;

     { TPasLLMStableAudio3Decoder }
     TPasLLMStableAudio3Decoder=class
      private
       fWeights:TPasLLMSafeTensorsCheckpoint;
       fOps:TPasLLMCondLayers;
       fBackend:TPasLLMBackendVulkan;
       fWidth:TPasLLMInt32;
       fRandom:TPasLLMUInt64;
       fRunningStd:TPasLLMFloat;
       fProgress:TPasLLMCountProgress;
       fCompleted:TPasLLMInt32;
       fTotal:TPasLLMInt32;
       function Parameter(const aName:string;const aShape:array of TPasLLMInt32):TPasLLMFloatDynamicArray;
       function NormWeights(const aName:string;const aWidth:TPasLLMInt32):TPasLLMStableAudio3DyT;
       function Product(const aInput,aWeight:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function Linear(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aIn,aOut:TPasLLMInt32;
                       const aBiased:boolean):TPasLLMFloatDynamicArray;
       function Attend(const aQuery,aKey,aValue:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
       procedure Block(const aIndex:TPasLLMInt32;var aData:TPasLLMFloatDynamicArray);
       function Patches(const aData:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
       function Chunk(const aLatents:TPasLLMFloatDynamicArray;const aStart,aCount:TPasLLMInt32):TPasLLMFloatDynamicArray;
      public
       constructor Create(const aRoot:string;const aSeed:TPasLLMUInt64;const aPool:TPasMP;const aGPU:TPasLLMBackendVulkan;
                          const aProgress:TPasLLMCountProgress);
       destructor Destroy; override;
       function Decode(const aLatents:TPasLLMFloatDynamicArray;const aSamples:TPasLLMInt32):TPasLLMFloatDynamicArray;
     end;

{ TPasLLMStableAudio3Decoder }

constructor TPasLLMStableAudio3Decoder.Create(const aRoot:string;const aSeed:TPasLLMUInt64;const aPool:TPasMP;
                                              const aGPU:TPasLLMBackendVulkan;const aProgress:TPasLLMCountProgress);
var Tensor:TPasLLMSafeTensorsTensor;
begin

 inherited Create;

 // Only the header is opened here. Each projection releases its weights before the next one.
 fWeights:=TPasLLMSafeTensorsCheckpoint.Create(aRoot);
 Tensor:=fWeights.Find(Base+'1.weight');
 if ((not assigned(Tensor)) or (length(Tensor.Shape)<>2)) or (Tensor.Shape[1]<>LatentWidth) then begin
  raise EConvertError.Create('Missing SAME decoder input projection');
 end;
 if ((Tensor.Shape[0]<=0) or (Tensor.Shape[0]>768)) or ((Tensor.Shape[0] mod HeadWidth)<>0) then begin
  raise EConvertError.Create('Invalid SAME-Small attention width');
 end;
 fWidth:=Tensor.Shape[0];
 fRunningStd:=Parameter('pretransform.model.bottleneck.running_std',[1])[0];

 fRandom:=aSeed;
 fProgress:=aProgress;
 fBackend:=aGPU;
 if assigned(aGPU) then begin
  fOps:=TPasLLMCondLayersGPU.Create(aGPU,aPool);
 end else begin
  fOps:=TPasLLMCondLayers.Create(aPool);
 end;

end;

destructor TPasLLMStableAudio3Decoder.Destroy;
begin
 FreeAndNil(fOps);
 FreeAndNil(fWeights);
 inherited Destroy;
end;

// Validate the released tensor layout before reading its payload.
function TPasLLMStableAudio3Decoder.Parameter(const aName:string;const aShape:array of TPasLLMInt32):TPasLLMFloatDynamicArray;
var Tensor:TPasLLMSafeTensorsTensor;
    Index:TPasLLMInt32;
begin

 Tensor:=fWeights.Find(aName);
 if ((not assigned(Tensor)) or (Tensor.DataType<>TPasLLMSafeTensorsDataType.F32)) or
    (length(Tensor.Shape)<>length(aShape)) then begin
  raise EConvertError.Create('Invalid SAME checkpoint parameter '+aName);
 end;

 for Index:=0 to length(aShape)-1 do begin
  if Tensor.Shape[Index]<>aShape[Index] then begin
   raise EConvertError.Create('Invalid SAME checkpoint shape '+aName);
  end;
 end;

 result:=Tensor.ReadAsFloats;

end;

function TPasLLMStableAudio3Decoder.NormWeights(const aName:string;const aWidth:TPasLLMInt32):TPasLLMStableAudio3DyT;
begin
 result.Alpha:=Parameter(aName+'.alpha',[1])[0];
 result.Gamma:=Parameter(aName+'.gamma',[aWidth]);
 result.Beta:=Parameter(aName+'.beta',[aWidth]);
end;

// Dynamic tanh uses learned per-feature affine parameters after the shared saturating nonlinearity.
function DynamicTanh(const aInput:TPasLLMFloatDynamicArray;const aNorm:TPasLLMStableAudio3DyT):TPasLLMFloatDynamicArray;
var Index,Column,Width:TPasLLMInt32;
begin

 result:=nil;
 SetLength(result,length(aInput));
 Width:=length(aNorm.Gamma);
 Column:=0;

 for Index:=0 to length(aInput)-1 do begin
  result[Index]:=(aNorm.Gamma[Column]*tanh(aNorm.Alpha*aInput[Index]))+aNorm.Beta[Column];
  inc(Column);
  if Column=Width then begin
   Column:=0;
  end;
 end;

end;

// A projection owns its device buffers for the duration of this single operation.
function TPasLLMStableAudio3Decoder.Product(const aInput,aWeight:TPasLLMFloatDynamicArray;
                                            const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Input,Weight:TPasLLMCondTensor;
begin

 fOps.BeginLayer;
 try
  Input:=fOps.Load(aInput,aWidth);
  Weight:=fOps.Load(aWeight,aWidth);
  result:=fOps.Read(fOps.Project(Input,Weight));
 finally
  fOps.EndLayer;
 end;

end;

function TPasLLMStableAudio3Decoder.Linear(const aName:string;const aInput:TPasLLMFloatDynamicArray;
                                           const aIn,aOut:TPasLLMInt32;const aBiased:boolean):TPasLLMFloatDynamicArray;
var Bias:TPasLLMFloatDynamicArray;
    Row,Column:TPasLLMInt32;
    Element:PPasLLMFloat;
begin

 result:=Product(aInput,Parameter(aName+'.weight',[aOut,aIn]),aIn);
 if aBiased then begin
  Bias:=Parameter(aName+'.bias',[aOut]);
  for Row:=0 to (length(result) div aOut)-1 do begin
   for Column:=0 to aOut-1 do begin
    Element:=@result[(Row*aOut)+Column];
    Element^:=Element^+Bias[Column];
   end;
  end;
 end;

end;

// Each 34-row group has twelve independent 64-wide attention heads in the released model.
function TPasLLMStableAudio3Decoder.Attend(const aQuery,aKey,aValue:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var Query,Key,Value,Output:TPasLLMCondTensor;
begin

 if not assigned(fBackend) then begin
  result:=HeartAttention(aQuery,aKey,aValue,fWidth,fWidth,HeadWidth,GroupRows,0,false);
  exit;
 end;

 fOps.BeginLayer;
 try
  Query:=fOps.Load(aQuery,fWidth);
  Key:=fOps.Load(aKey,fWidth);
  Value:=fOps.Load(aValue,fWidth);
  Output:=fOps.Load(aQuery,fWidth);
  fBackend.DispatchKernel('attention',[TPasLLMGPUBuffer(Query.Buffer),TPasLLMGPUBuffer(Key.Buffer),
                                       TPasLLMGPUBuffer(Value.Buffer),TPasLLMGPUBuffer(Output.Buffer)],
                          ['headDim','queryHeads','keyValueHeads','maximumSequenceLength','columns',
                           'qStride','kStride','vStride','yStride'],
                          [HeadWidth,fWidth div HeadWidth,fWidth div HeadWidth,GroupRows,GroupRows,
                           fWidth,fWidth,fWidth,fWidth],fWidth div HeadWidth,GroupRows);
  result:=fOps.Read(Output);
 finally
  fOps.EndLayer;
 end;

end;

// Apply split-half rotary embeddings to the leading half of each head and retain its other 32 coordinates.
procedure Rotate(var aData:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32;const aTable:TPasLLMFloatDynamicArray);
var Row,Head,Column,Index,Angle:TPasLLMInt32;
    Left,Right:PPasLLMFloat;
    X,Y,C,S:TPasLLMFloat;
begin

 for Row:=0 to GroupRows-1 do begin
  for Head:=0 to (aWidth div HeadWidth)-1 do begin
   for Column:=0 to RotaryPairs-1 do begin
    Index:=((Row*aWidth)+(Head*HeadWidth))+Column;
    Angle:=((Row*RotaryPairs)+Column)*2;
    Left:=@aData[Index];
    Right:=@aData[Index+RotaryPairs];
    X:=Left^;
    Y:=Right^;
    C:=aTable[Angle];
    S:=aTable[Angle+1];
    Left^:=(X*C)-(Y*S);
    Right^:=(Y*C)+(X*S);
   end;
  end;
 end;

end;

procedure TPasLLMStableAudio3Decoder.Block(const aIndex:TPasLLMInt32;var aData:TPasLLMFloatDynamicArray);
var Prefix:string;
    QueryNorm,KeyNorm:TPasLLMStableAudio3DyT;
    Combined,Attention,Query,Key,Value,Part,Branch,Gate,Frequency,Angles:TPasLLMFloatDynamicArray;
    Group,Row,Column,Offset,Source,Slot,Index,Inner:TPasLLMInt32;
    Target:PPasLLMFloat;
    GateValue,Phase:TPasLLMFloat;
begin

 Prefix:=(Resampler+'transformers.')+IntToStr(aIndex);
 QueryNorm:=NormWeights(Prefix+'.self_attn.q_norm',HeadWidth);
 KeyNorm:=NormWeights(Prefix+'.self_attn.k_norm',HeadWidth);
 Frequency:=Parameter(Prefix+'.rope.inv_freq',[RotaryPairs]);
 SetLength(Angles,(GroupRows*RotaryPairs)*2);
 for Row:=0 to GroupRows-1 do begin
  for Column:=0 to RotaryPairs-1 do begin
   Phase:=Row*Frequency[Column];
   Offset:=((Row*RotaryPairs)+Column)*2;
   Angles[Offset]:=cos(Phase);
   Angles[Offset+1]:=sin(Phase);
  end;
 end;

 // Split the packed Q,K,V,Q',K' projection only for the group being attended.
 Combined:=Linear(Prefix+'.self_attn.to_qkv',DynamicTanh(aData,NormWeights(Prefix+'.pre_norm',fWidth)),fWidth,5*fWidth,false);
 SetLength(Attention,length(aData));
 SetLength(Value,GroupRows*fWidth);
 for Group:=0 to (length(aData) div (GroupRows*fWidth))-1 do begin

  Offset:=(Group*GroupRows)*fWidth;
  for Slot:=0 to 1 do begin
   SetLength(Query,GroupRows*fWidth);
   SetLength(Key,GroupRows*fWidth);

   for Row:=0 to GroupRows-1 do begin
    Source:=((Offset+(Row*fWidth))*5)+((Slot*3)*fWidth);
    Move(Combined[Source],Query[Row*fWidth],fWidth*SizeOf(TPasLLMFloat));
    Move(Combined[Source+fWidth],Key[Row*fWidth],fWidth*SizeOf(TPasLLMFloat));
    if Slot=0 then begin
     Move(Combined[Source+(2*fWidth)],Value[Row*fWidth],fWidth*SizeOf(TPasLLMFloat));
    end;
   end;

   Query:=DynamicTanh(Query,QueryNorm);
   Key:=DynamicTanh(Key,KeyNorm);
   Rotate(Query,fWidth,Angles);
   Rotate(Key,fWidth,Angles);
   Part:=Attend(Query,Key,Value);
   if Slot=0 then begin
    Move(Part[0],Attention[Offset],length(Part)*SizeOf(TPasLLMFloat));
   end else begin
    for Index:=0 to length(Part)-1 do begin
     Target:=@Attention[Offset+Index];
     Target^:=Target^-Part[Index];
    end;
   end;
  end;

 end;
 Combined:=nil;

 // The attention projection and the SwiGLU branch each have an independent residual connection.
 Branch:=Linear(Prefix+'.self_attn.to_out',Attention,fWidth,fWidth,false);
 for Index:=0 to length(aData)-1 do begin
  Target:=@aData[Index];
  Target^:=Target^+Branch[Index];
 end;
 Branch:=nil;
 Attention:=nil;

 Inner:=fWidth*3;
 Combined:=Linear(Prefix+'.ff.ff.0.proj',DynamicTanh(aData,NormWeights(Prefix+'.ff_norm',fWidth)),fWidth,2*Inner,true);
 SetLength(Gate,(length(aData) div fWidth)*Inner);
 for Row:=0 to (length(Gate) div Inner)-1 do begin
  for Column:=0 to Inner-1 do begin
   Offset:=(Row*Inner)+Column;
   Source:=((Row*Inner)*2)+Column;
   GateValue:=Combined[Source+Inner];
   Gate[Offset]:=Combined[Source]*(GateValue/(1.0+exp(-TPasLLMDouble(GateValue))));
  end;
 end;
 Combined:=nil;

 Branch:=Linear(Prefix+'.ff.ff.2',Gate,Inner,fWidth,true);
 for Index:=0 to length(aData)-1 do begin
  Target:=@aData[Index];
  Target^:=Target^+Branch[Index];
 end;

end;

// Fold the three convolution taps into a row projection, skipping each group's conditioning slot.
function TPasLLMStableAudio3Decoder.Patches(const aData:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var Kernel,Gains,Ordered,Neighborhood,Bias:TPasLLMFloatDynamicArray;
    Channel,Column,Tap,Row,LengthOut,Source,Target,Frame:TPasLLMInt32;
    Energy:TPasLLMDouble;
    Scale:TPasLLMFloat;
    Element:PPasLLMFloat;
begin

 Kernel:=Parameter(Resampler+'mapping.weight_v',[PatchChannels,fWidth,3]);
 Gains:=Parameter(Resampler+'mapping.weight_g',[PatchChannels,1,1]);
 SetLength(Ordered,length(Kernel));
 for Channel:=0 to PatchChannels-1 do begin

  // Weight normalization acts over the input channels and all three taps of each output.
  Source:=(Channel*fWidth)*3;
  Energy:=0.0;
  for Column:=0 to (fWidth*3)-1 do begin
   Energy:=Energy+sqr(TPasLLMDouble(Kernel[Source+Column]));
  end;
  if Energy<=0.0 then begin
   raise EConvertError.Create('Zero norm in SAME output mapping');
  end;
  Scale:=Gains[Channel]/sqrt(Energy);

  for Tap:=0 to 2 do begin
   for Column:=0 to fWidth-1 do begin
    Target:=(Source+(Tap*fWidth))+Column;
    Ordered[Target]:=Kernel[(Source+(Column*3))+Tap]*Scale;
   end;
  end;

 end;
 Kernel:=nil;

 // Gather neighboring output tokens with a zero patch at each end of the signal.
 LengthOut:=(length(aData) div ((1+Stride)*fWidth))*Stride;
 SetLength(Neighborhood,(LengthOut*3)*fWidth);
 for Row:=0 to LengthOut-1 do begin
  for Tap:=0 to 2 do begin
   Frame:=(Row+Tap)-1;
   if (Frame>=0) and (Frame<LengthOut) then begin
    Source:=(((Frame div Stride)*(1+Stride))+(Frame mod Stride))+1;
    Move(aData[Source*fWidth],Neighborhood[((Row*3)+Tap)*fWidth],fWidth*SizeOf(TPasLLMFloat));
   end;
  end;
 end;

 result:=Product(Neighborhood,Ordered,3*fWidth);
 Bias:=Parameter(Resampler+'mapping.bias',[PatchChannels]);
 for Row:=0 to LengthOut-1 do begin
  for Column:=0 to PatchChannels-1 do begin
   Element:=@result[(Row*PatchChannels)+Column];
   Element^:=Element^+Bias[Column];
  end;
 end;

end;

// Project the real latents before zero-padding the projected sequence to an even number of rows.
function TPasLLMStableAudio3Decoder.Chunk(const aLatents:TPasLLMFloatDynamicArray;
                                          const aStart,aCount:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Input,Projected,Tokens,NewToken,Noise,Shifted:TPasLLMFloatDynamicArray;
    Frame,Slot,Column,Index,BlockIndex,Padded:TPasLLMInt32;
    GroupSize,Offset:TPasLLMSizeInt;
begin

 SetLength(Noise,aCount*LatentWidth);
 PasLLMFillNormalNoise(Noise,fRandom);
 SetLength(Input,length(Noise));
 for Frame:=0 to aCount-1 do begin
  for Column:=0 to LatentWidth-1 do begin
   Index:=(Frame*LatentWidth)+Column;
   Input[Index]:=(aLatents[(aStart*LatentWidth)+Index]*fRunningStd)+((Noise[(Column*aCount)+Frame]*fRunningStd)*SoftNoise);
  end;
 end;
 Projected:=Linear(Base+'1',Input,LatentWidth,fWidth,true);

 // Each input token is followed by sixteen learned query tokens with independent mask noise.
 Padded:=aCount+(aCount mod 2);
 GroupSize:=(1+Stride)*fWidth;
 SetLength(Tokens,Padded*GroupSize);
 NewToken:=Parameter(Resampler+'new_tokens',[1,1,fWidth]);
 SetLength(Noise,(Padded*Stride)*fWidth);
 PasLLMFillNormalNoise(Noise,fRandom);
 for Frame:=0 to Padded-1 do begin

  if Frame<aCount then begin
   Move(Projected[Frame*fWidth],Tokens[Frame*GroupSize],fWidth*SizeOf(TPasLLMFloat));
  end;

  for Slot:=0 to Stride-1 do begin
   Offset:=(Frame*GroupSize)+((Slot+1)*fWidth);
   Index:=((Frame*Stride)+Slot)*fWidth;
   for Column:=0 to fWidth-1 do begin
    Tokens[Offset+Column]:=NewToken[Column]+(Noise[Index+Column]*TokenNoise);
   end;
  end;

 end;
 Noise:=nil;

 for BlockIndex:=0 to BlockCount-1 do begin

  // Repeat the first and last 17-token groups to change partners after the third block.
  if BlockIndex=(BlockCount div 2) then begin
   SetLength(Shifted,length(Tokens)+(2*GroupSize));
   Move(Tokens[0],Shifted[0],GroupSize*SizeOf(TPasLLMFloat));
   Move(Tokens[0],Shifted[GroupSize],length(Tokens)*SizeOf(TPasLLMFloat));
   Move(Tokens[length(Tokens)-GroupSize],Shifted[length(Tokens)+GroupSize],GroupSize*SizeOf(TPasLLMFloat));
   Tokens:=Shifted;
   Shifted:=nil;
  end;

  Block(BlockIndex,Tokens);
  inc(fCompleted);
  if assigned(fProgress) then begin
   fProgress(fCompleted,fTotal);
  end;

 end;

 // Discard the copies after shifted attention. Mapping sees the original padded length.
 Shifted:=copy(Tokens,GroupSize,length(Tokens)-(2*GroupSize));
 Tokens:=nil;
 result:=Patches(Shifted);

end;

// Decode overlapping 128-latent windows. The final one stays anchored to the sequence end.
function TPasLLMStableAudio3Decoder.Decode(const aLatents:TPasLLMFloatDynamicArray;
                                           const aSamples:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Frames,Count,Start,LastStart,Left,Right,Row,Channel,Sample,First,Limit,Index:TPasLLMInt32;
    Data:TPasLLMFloatDynamicArray;
    Value:TPasLLMFloat;
begin

 result:=nil;
 if (length(aLatents)=0) or ((length(aLatents) mod LatentWidth)<>0) or
    ((TPasLLMInt64(length(aLatents)) div LatentWidth)>(high(TPasLLMInt32) div SamplesPerLatent)) then begin
  raise EArgumentException.Create('Invalid SAME latent sequence');
 end;
 Frames:=length(aLatents) div LatentWidth;
 if ((aSamples<1) or (aSamples>(Frames*SamplesPerLatent))) or
    (TPasLLMInt64(aSamples)>(high(TPasLLMSizeInt) div (2*SizeOf(TPasLLMFloat)))) then begin
  raise EArgumentException.Create('Invalid SAME stereo output length');
 end;

 SetLength(result,2*TPasLLMSizeInt(aSamples));
 Count:=min(Frames,ChunkSize);
 LastStart:=Frames-Count;
 fTotal:=(1+((LastStart+((ChunkSize-Overlap)-1)) div (ChunkSize-Overlap)))*BlockCount;
 Start:=0;

 while true do begin

  Data:=Chunk(aLatents,Start,Count);
  Left:=0;
  Right:=Count;
  if Start>0 then begin
   Left:=Overlap div 2;
  end;
  if Start<LastStart then begin
   dec(Right,Overlap div 2);
  end;

  // Unpatch both 256-sample channels, clip the waveform, and crop the requested duration.
  First:=(Start+Left)*SamplesPerLatent;
  Limit:=min((Start+Right)*SamplesPerLatent,aSamples);
  for Sample:=First to Limit-1 do begin
   Index:=Sample-(Start*SamplesPerLatent);
   Row:=Index div PatchWidth;
   for Channel:=0 to 1 do begin
    Value:=Data[((Row*PatchChannels)+(Channel*PatchWidth))+(Index mod PatchWidth)];
    result[(Channel*TPasLLMSizeInt(aSamples))+Sample]:=max(-1.0,min(1.0,Value));
   end;
  end;

  if Start=LastStart then begin
   break;
  end;
  Start:=min(Start+(ChunkSize-Overlap),LastStart);

 end;

end;

function PasLLMStableAudio3Decode(const aRoot:string;const aLatents:TPasLLMFloatDynamicArray;
                                  const aSamples:TPasLLMInt32;const aSeed:TPasLLMUInt64;
                                  const aPool:TPasMP;const aGPU:TPasLLMBackendVulkan;
                                  const aProgress:TPasLLMCountProgress):TPasLLMFloatDynamicArray;
var Decoder:TPasLLMStableAudio3Decoder;
begin

 Decoder:=TPasLLMStableAudio3Decoder.Create(aRoot,aSeed,aPool,aGPU,aProgress);
 try
  result:=Decoder.Decode(aLatents,aSamples);
 finally
  FreeAndNil(Decoder);
 end;

end;

end.
