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
unit PasLLM.Arch.ACEMusic.SheetSage;
{$i PasLLM.inc}

// Audio covers use a log-mel spectrum, a conformer encoder and constrained score decoding.
interface

uses Classes,SysUtils,PasMP,PasLLM.Types,PasLLM.Backend.GPU,PasLLM.Arch.ACEMusic.Weights,PasLLM.Music.Score,
     PasLLM.Arch.ACEStep.Condition.GPU;

// Progress reports completed encoder layers or generated event tokens.
type TPasLLMSheetProgress=procedure(const aCompleted,aTotal:TPasLLMInt32) of object;

     TPasLLMSheetCache=array[0..5] of TPasLLMFloatDynamicArray;

     // The transcriber owns separate encoder and score weights and the decoder attention caches.
     { TPasLLMSheetSage }
     TPasLLMSheetSage=class
      private
       fEncoder:TPasLLMFlashWeights;
       fAttention:TPasLLMCondLayersGPU;
       fDecoder:TPasLLMFlashWeights;
       fProgress:TPasLLMSheetProgress;
       fKeys:TPasLLMSheetCache;
       fValues:TPasLLMSheetCache;
       fCrossKeys:TPasLLMSheetCache;
       fCrossValues:TPasLLMSheetCache;
       fPosition:TPasLLMInt32;
       function Project(const aName:string;const aInput:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
       function Decode(const aToken:TPasLLMInt32):TPasLLMFloatDynamicArray;
      public
       constructor Create(const aDirectory:string;const aPool:TPasMP;const aBackend:TPasLLMBackendGPU);
       destructor Destroy; override;
       function Mel(const aMono:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
       function Subsample(const aMel:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
       function Layer(const aIndex:TPasLLMInt32;const aInput:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
       function Encode(const aInput:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
       function Start(const aMemory:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
       function Generate(const aMemory:TPasLLMFloatDynamicArray;const aFrames:TPasLLMInt32):TPasLLMInt32DynamicArray;
       function Transcribe(const aMono:TPasLLMFloatDynamicArray):TPasLLMMusicScore;
       property OnProgress:TPasLLMSheetProgress read fProgress write fProgress;
     end;

implementation

uses Math,PasLLM.Arch.Language,PasLLM.Arch.QwenHybrid.Vision,PasLLM.Arch.HTDemucs.Spectrum;

{ TPasLLMSheetSage }

// The two checkpoints come from separate model directories.
constructor TPasLLMSheetSage.Create(const aDirectory:string;const aPool:TPasMP;const aBackend:TPasLLMBackendGPU);
var Root:string;
begin
 inherited Create;
 Root:=IncludeTrailingPathDelimiter(aDirectory);
 fEncoder:=TPasLLMFlashWeights.Create(Root+'MERT-v2-FullSong'+PathDelim+'model.safetensors',aPool,aBackend);
 if assigned(aBackend) and (aBackend.GPUContext.MaximumStorageBufferRange>=7500*7500*4) then begin
  fAttention:=TPasLLMCondLayersGPU.Create(aBackend,aPool);
 end;
 fDecoder:=TPasLLMFlashWeights.Create(Root+'SheetSage2'+PathDelim+'model.safetensors',aPool,aBackend);
 fDecoder.SetPlacement(TPasLLMLanguagePlacement.Layers,24,-1,0,256*1024*1024);
end;

// The optional device attention context belongs to this transcriber.
destructor TPasLLMSheetSage.Destroy;
begin
 FreeAndNil(fDecoder);
 FreeAndNil(fAttention);
 FreeAndNil(fEncoder);
 inherited Destroy;
end;

// Layer normalization applies learned scale and bias independently to each time row.
function Normalize(const aWeights:TPasLLMFlashWeights;const aName:string;const aInput:TPasLLMFloatDynamicArray;
                   const aWidth:TPasLLMInt32;const aEpsilon:TPasLLMDouble=1e-5):TPasLLMFloatDynamicArray;
var Scale,Bias:TPasLLMFloatDynamicArray;
    Base,Index:TPasLLMInt32;
    Mean,Variance:TPasLLMDouble;
begin
 result:=nil;
 Scale:=aWeights.Vector(aName+'.weight',aWidth);
 Bias:=aWeights.Vector(aName+'.bias',aWidth);
 SetLength(result,length(aInput));
 Base:=0;
 while Base<length(aInput) do begin
  Mean:=0.0;
  for Index:=0 to aWidth-1 do begin
   Mean:=Mean+aInput[Base+Index];
  end;
  Mean:=Mean/aWidth;
  Variance:=0.0;
  for Index:=0 to aWidth-1 do begin
   Variance:=Variance+sqr(aInput[Base+Index]-Mean);
  end;
  Variance:=1.0/sqrt((Variance/aWidth)+aEpsilon);
  for Index:=0 to aWidth-1 do begin
   result[Base+Index]:=(((aInput[Base+Index]-Mean)*Variance)*Scale[Index])+Bias[Index];
  end;
  inc(Base,aWidth);
 end;
end;

// The Gaussian error function gives the exact activation used by the encoder.
procedure GELU(var aInput:TPasLLMFloatDynamicArray);
var Index:TPasLLMInt32;
begin
 for Index:=0 to length(aInput)-1 do begin
  aInput[Index]:=PasLLMVisionGELU(aInput[Index]);
 end;
end;

// Odd kernels use symmetric zero padding. One filter per channel.
function Depthwise(const aWeights:TPasLLMFlashWeights;const aName:string;const aInput:TPasLLMFloatDynamicArray;
                   const aWidth,aKernel:TPasLLMInt32;const aBias:boolean):TPasLLMFloatDynamicArray;
var Weight:TPasLLMFloatDynamicArray;
    Frame,Channel,Start,Tap,First,Last,Count:TPasLLMInt32;
    Value:TPasLLMFloat;
begin

 // One output row covers the channels of a single input frame.
 result:=nil;
 Count:=length(aInput) div aWidth;
 Weight:=aWeights.Vector(aName+'.weight',aWidth*aKernel);
 SetLength(result,length(aInput));
 for Frame:=0 to Count-1 do begin
  Start:=Frame-(aKernel div 2);
  First:=max(-Start,0);
  Last:=min(aKernel,Count-Start)-1;
  for Channel:=0 to aWidth-1 do begin
   Value:=0.0;
   for Tap:=First to Last do begin
    Value:=Value+(Weight[(Channel*aKernel)+Tap]*aInput[((Start+Tap)*aWidth)+Channel]);
   end;
   result[(Frame*aWidth)+Channel]:=Value;
  end;
 end;

 // Only layers trained with a bias add a constant after the depthwise product.
 if aBias then begin
  Weight:=aWeights.Vector(aName+'.bias',aWidth);
  for Frame:=0 to Count-1 do begin
   for Channel:=0 to aWidth-1 do begin
    Start:=(Frame*aWidth)+Channel;
    result[Start]:=result[Start]+Weight[Channel];
   end;
  end;
 end;
end;

// Normalize the channel magnitudes across the complete sequence.
procedure GlobalResponse(const aWeights:TPasLLMFlashWeights;const aName:string;var aInput:TPasLLMFloatDynamicArray;
                         const aWidth:TPasLLMInt32);
var Scale,Bias,Magnitude:TPasLLMFloatDynamicArray;
    Index,Base:TPasLLMInt32;
    Mean:TPasLLMDouble;
begin

 // The channel norms accumulate over all time positions.
 Scale:=aWeights.Vector(aName+'.weight',aWidth);
 Bias:=aWeights.Vector(aName+'.bias',aWidth);
 SetLength(Magnitude,aWidth);
 Base:=0;
 while Base<length(aInput) do begin
  for Index:=0 to aWidth-1 do begin
   Magnitude[Index]:=Magnitude[Index]+sqr(aInput[Base+Index]);
  end;
  inc(Base,aWidth);
 end;

 // The average channel norm is the common denominator for the response.
 Mean:=0.0;
 for Index:=0 to aWidth-1 do begin
  Magnitude[Index]:=sqrt(Magnitude[Index]);
  Mean:=Mean+Magnitude[Index];
 end;
 Mean:=(Mean/aWidth)+1e-6;
 for Index:=0 to aWidth-1 do begin
  Scale[Index]:=(Scale[Index]*Magnitude[Index])/Mean;
 end;

 // The learned response is added to the original activation.
 Base:=0;
 while Base<length(aInput) do begin
  for Index:=0 to aWidth-1 do begin
   aInput[Base+Index]:=aInput[Base+Index]+((aInput[Base+Index]*Scale[Index])+Bias[Index]);
  end;
  inc(Base,aWidth);
 end;
end;

// The encoder consumes normalized log power in 128 mel bands at 100 frames per second.
function TPasLLMSheetSage.Mel(const aMono:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
// The feature extractor stores both the filters and normalization statistics.
const Prefix='feature_extractor.';
var Spectrum,Mean,Std,Filter:TPasLLMFloatDynamicArray;
    Frame,Bin,Channel,First,Last:TPasLLMInt32;
    Sum:TPasLLMDouble;
begin

 // The analysis window must contain a whole number of spectral hops.
 result:=nil;
 if (length(aMono)<1025) or (length(aMono)>300*24000) or ((length(aMono) mod 960)<>0) then begin
  raise EArgumentException.Create('Expected a 24 kHz mono window with complete 40 ms frames');
 end;
 Mean:=fEncoder.Vector(Prefix+'mel_mean',128);
 Std:=fEncoder.Vector(Prefix+'mel_std',128);
 Filter:=fEncoder.Vector(Prefix+'mel_scale.fb',1025*128);
 Spectrum:=PasLLMPowerSTFT2048(aMono,fEncoder.Vector(Prefix+'spectrogram.window',2048),240);
 SetLength(result,(length(aMono) div 240)*128);

 // Each triangular filter has a contiguous range of nonzero frequency bins.
 for Channel:=0 to 127 do begin
  First:=0;
  while (First<1025) and (Filter[(First*128)+Channel]=0.0) do begin
   inc(First);
  end;
  Last:=1024;
  while (Last>=First) and (Filter[(Last*128)+Channel]=0.0) do begin
   dec(Last);
  end;
  for Frame:=0 to (length(aMono) div 240)-1 do begin
   Sum:=0.0;
   for Bin:=First to Last do begin
    Sum:=Sum+(Spectrum[(Frame*1025)+Bin]*Filter[(Bin*128)+Channel]);
   end;
   result[(Frame*128)+Channel]:=((10.0*log10(max(1e-10,Sum)))-Mean[Channel])/max(1e-5,Std[Channel]);
  end;
 end;
end;

// Three convolutional stages reduce the time resolution by a factor of four.
function TPasLLMSheetSage.Subsample(const aMel:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
// Widths and residual block counts are indexed by subsampling stage.
const Widths:array[0..2] of TPasLLMInt32=(128,512,1024);
      Depths:array[0..2] of TPasLLMInt32=(3,4,5);
var Stage,Block,Width,Index,Base:TPasLLMInt32;
    Input,Work:TPasLLMFloatDynamicArray;
    Root,Prefix:string;
begin

 // Each pair of downsampling operations needs a group of four input rows.
 if (length(aMel)=0) or ((length(aMel) mod 512)<>0) then begin
  raise EArgumentException.Create('Invalid mel frame count');
 end;
 result:=copy(aMel);
 Width:=128;
 for Stage:=0 to 2 do begin
  Root:='subsampling_module.'+IntToStr(Stage)+'.';
  if Stage>0 then begin
   Input:=Normalize(fEncoder,Root+'resampling_layer.0',result,Width,1e-6);
   // Two adjacent time rows become neighboring columns of each input channel.
   SetLength(Work,length(Input));
   Base:=0;
   while Base<length(Input) do begin
    for Index:=0 to Width-1 do begin
     Work[Base+(2*Index)]:=Input[Base+Index];
     Work[Base+(2*Index)+1]:=Input[Base+Width+Index];
    end;
    inc(Base,2*Width);
   end;
   result:=fEncoder.Affine(Root+'resampling_layer.2',Work,2*Width,Widths[Stage]);
   Width:=Widths[Stage];
  end;

  // The residual branch mixes channels after the temporal filter.
  for Block:=0 to Depths[Stage]-1 do begin
   Prefix:=Root+'convnext_layers.'+IntToStr(Block)+'.';
   Input:=Depthwise(fEncoder,Prefix+'depthwise_block.1',result,Width,7,true);
   Prefix:=Prefix+'pointwise_block.';
   Input:=Normalize(fEncoder,Prefix+'0',Input,Width,1e-6);
   Work:=fEncoder.Affine(Prefix+'1',Input,Width,Width*4);
   GELU(Work);
   GlobalResponse(fEncoder,Prefix+'3',Work,Width*4);
   FlashAdd(result,fEncoder.Affine(Prefix+'4',Work,Width*4,Width));
  end;
 end;
end;

// Apply the score adapter as two small projections to the same input.
function TPasLLMSheetSage.Project(const aName:string;const aInput:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var Update:TPasLLMFloatDynamicArray;
    Index:TPasLLMInt32;
begin
 result:=fEncoder.Affine(aName,aInput,1024,1024);
 Update:=fDecoder.Affine('adapter.'+aName+'.lora_A',aInput,1024,64,false);
 Update:=fDecoder.Affine('adapter.'+aName+'.lora_B',Update,64,1024,false);
 for Index:=0 to length(result)-1 do begin
  result[Index]:=result[Index]+(2.0*Update[Index]);
 end;
end;

// Rotary phases depend on frame position and repeat across attention heads.
procedure Rotate(var aRows:TPasLLMFloatDynamicArray);
var Frame,Column,Head,Base:TPasLLMInt32;
    A,B,C,S,Angle,Frequency:TPasLLMFloat;
begin
 for Column:=0 to 31 do begin
  Frequency:=Power(10000.0,-Column/32.0);
  for Frame:=0 to (length(aRows) div 1024)-1 do begin
   Angle:=Frame*Frequency;
   C:=cos(Angle);
   S:=sin(Angle);
   for Head:=0 to 15 do begin
    Base:=(Frame*1024)+(Head*64)+Column;
    A:=aRows[Base];
    B:=aRows[Base+32];
    aRows[Base]:=(A*C)-(B*S);
    aRows[Base+32]:=(B*C)+(A*S);
   end;
  end;
 end;
end;

// Each conformer block combines attention and temporal convolution between two half steps.
function TPasLLMSheetSage.Layer(const aIndex:TPasLLMInt32;
                                const aInput:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var Root,Prefix:string;
    Hidden,Input,Query,Key,Value,Gate:TPasLLMFloatDynamicArray;
    Index,Frame,Offset:TPasLLMInt32;

 // Both feed-forward branches add half their projection to the residual.
 procedure FeedForward(const aName:string);
 var Work:TPasLLMFloatDynamicArray;
     Element:TPasLLMInt32;
 begin
  Work:=Normalize(fEncoder,Root+aName+'_layer_norm',Hidden,1024);
  Work:=fEncoder.Affine(Root+aName+'.w_1',Work,1024,4096);
  GELU(Work);
  Work:=fEncoder.Affine(Root+aName+'.w_2',Work,4096,1024);
  for Element:=0 to length(Work)-1 do begin
   Hidden[Element]:=Hidden[Element]+(0.5*Work[Element]);
  end;
 end;

begin

 // One input row contains all channels of the conformer.
 if (length(aInput)=0) or ((length(aInput) mod 1024)<>0) then begin
  raise EArgumentException.Create('Invalid full-song encoder input');
 end;
 Root:='layers.'+IntToStr(aIndex)+'.';
 Hidden:=copy(aInput);
 FeedForward('ffn1');

 // The adapter contributes to the attention projections before position encoding.
 Input:=Normalize(fEncoder,Root+'attn_layer_norm',Hidden,1024);
 Query:=Project(Root+'attn.query_proj',Input);
 Key:=Project(Root+'attn.key_proj',Input);
 Value:=Project(Root+'attn.value_proj',Input);
 Rotate(Query);
 Rotate(Key);

 // Full attention can use the device when its temporary storage fits.
 if assigned(fAttention) then begin
  fAttention.BeginLayer;
  try
   Input:=fAttention.Read(fAttention.FullAttention(fAttention.Load(Query,1024),fAttention.Load(Key,1024),
                                                  fAttention.Load(Value,1024),64));
  finally
   fAttention.EndLayer;
  end;
 end else begin
  Input:=fEncoder.HostAttention(Query,Key,Value,1024,1024,64,0,-1,nil,nil,nil,length(Query) div 1024);
 end;
 FlashAdd(Hidden,Project(Root+'attn.out_proj',Input));
 Query:=nil;
 Key:=nil;
 Value:=nil;

 // Gated pointwise projection followed by a depthwise temporal convolution.
 Prefix:=Root+'conv_module.';
 Input:=Normalize(fEncoder,Prefix+'layer_norm',Hidden,1024);
 Prefix:=Prefix+'conv_block.';
 Gate:=fEncoder.Affine(Prefix+'1',Input,1024,2048,false);
 for Frame:=0 to (length(Input) div 1024)-1 do begin
  Offset:=Frame*2048;
  for Index:=0 to 1023 do begin
   Input[(Frame*1024)+Index]:=Gate[Offset+Index]/(1.0+exp(-max(-80.0,Gate[Offset+1024+Index])));
  end;
 end;
 Gate:=nil;
 Input:=Depthwise(fEncoder,Prefix+'3',Input,1024,31,false);
 Input:=Normalize(fEncoder,Prefix+'4.1',Input,1024);
 GELU(Input);
 FlashAdd(Hidden,fEncoder.Affine(Prefix+'6',Input,1024,1024,false));
 FeedForward('ffn2');
 result:=Normalize(fEncoder,Root+'final_layer_norm',Hidden,1024);

end;

// Mix all 25 levels with the learned softmax before projecting into BART.
function TPasLLMSheetSage.Encode(const aInput:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var Hidden,Mixed,Weights:TPasLLMFloatDynamicArray;
    Index,Element:TPasLLMInt32;
    Peak,Sum:TPasLLMDouble;
    Weight:TPasLLMFloat;
begin

 // The learned layer mixture uses a numerically stable softmax.
 Hidden:=Subsample(Mel(aInput));
 Weights:=fDecoder.Vector('layer_weight',25);
 Peak:=Weights[0];
 for Index:=1 to 24 do begin
  Peak:=max(Peak,Weights[Index]);
 end;
 Sum:=0.0;
 for Index:=0 to 24 do begin
  Weights[Index]:=exp(Weights[Index]-Peak);
  Sum:=Sum+Weights[Index];
 end;

 // Each encoder level contributes to the accumulated memory exactly once.
 SetLength(Mixed,length(Hidden));
 for Index:=0 to 24 do begin
  if Index>0 then begin
   Hidden:=Layer(Index-1,Hidden);
  end;
  Weight:=Weights[Index]/Sum;
  for Element:=0 to length(Hidden)-1 do begin
   Mixed[Element]:=Mixed[Element]+(Weight*Hidden[Element]);
  end;
  if assigned(fProgress) then begin
   fProgress(Index,24);
  end;
 end;
 result:=fDecoder.Affine('encoder_projection',Mixed,1024,512);
end;

// Self-attention is causal, cross-attention sees the entire encoder memory.
function TPasLLMSheetSage.Decode(const aToken:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Index:TPasLLMInt32;
    Hidden,Query,Key,Value,Mixed:TPasLLMFloatDynamicArray;
    Root,Prefix:string;
begin

 // The decoder cache has one slot per token in the score context.
 if (fPosition>=5120) or (aToken<0) or (aToken>=31678) then begin
  raise EArgumentException.Create('Invalid music transcription position or token');
 end;
 Hidden:=fDecoder.Slice('token_embedding.weight',aToken*512,512);
 FlashAdd(Hidden,fDecoder.Slice('decoder.embed_positions.weight',(fPosition+2)*512,512));
 Hidden:=Normalize(fDecoder,'decoder.layernorm_embedding',Hidden,512);

 // Each decoder layer attends first to its own prefix and then to the audio memory.
 for Index:=0 to 5 do begin
  Root:='decoder.layers.'+IntToStr(Index)+'.';
  Prefix:=Root+'self_attn.';
  Query:=fDecoder.Affine(Prefix+'q_proj',Hidden,512,512);
  Key:=fDecoder.Affine(Prefix+'k_proj',Hidden,512,512);
  Value:=fDecoder.Affine(Prefix+'v_proj',Hidden,512,512);
  Move(Key[0],fKeys[Index][fPosition*512],512*4);
  Move(Value[0],fValues[Index][fPosition*512],512*4);
  Mixed:=fDecoder.HostAttention(Query,fKeys[Index],fValues[Index],512,512,64,fPosition);
  FlashAdd(Hidden,fDecoder.Affine(Prefix+'out_proj',Mixed,512,512));
  Hidden:=Normalize(fDecoder,Root+'self_attn_layer_norm',Hidden,512);
  Prefix:=Root+'encoder_attn.';
  Query:=fDecoder.Affine(Prefix+'q_proj',Hidden,512,512);
  Mixed:=fDecoder.HostAttention(Query,fCrossKeys[Index],fCrossValues[Index],512,512,64,
                                (length(fCrossKeys[Index]) div 512)-1);
  FlashAdd(Hidden,fDecoder.Affine(Prefix+'out_proj',Mixed,512,512));

  // The final feed-forward sublayer updates the score representation.
  Hidden:=Normalize(fDecoder,Root+'encoder_attn_layer_norm',Hidden,512);
  Mixed:=fDecoder.Affine(Root+'fc1',Hidden,512,2048);
  GELU(Mixed);
  FlashAdd(Hidden,fDecoder.Affine(Root+'fc2',Mixed,2048,512));
  Hidden:=Normalize(fDecoder,Root+'final_layer_norm',Hidden,512);
 end;
 inc(fPosition);
 result:=fDecoder.Linear('token_embedding.weight',Hidden);
end;

// The fixed task prompt primes decoding for the complete set of score events.
function TPasLLMSheetSage.Start(const aMemory:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
// The eight tokens select the transcription tasks before the first event.
const Prompt:array[0..7] of TPasLLMInt32=(1,4,5,6,7,9,11,3);
var Index:TPasLLMInt32;
    Prefix:string;
begin
 result:=nil;
 if (length(aMemory)=0) or ((length(aMemory) mod 512)<>0) then begin
  raise EArgumentException.Create('Invalid transcription memory');
 end;
 fPosition:=0;

 // Cross-attention memory is shared by all subsequent decoder steps.
 for Index:=0 to 5 do begin
  Prefix:='decoder.layers.'+IntToStr(Index)+'.encoder_attn.';
  fCrossKeys[Index]:=fDecoder.Affine(Prefix+'k_proj',aMemory,512,512);
  fCrossValues[Index]:=fDecoder.Affine(Prefix+'v_proj',aMemory,512,512);
  SetLength(fKeys[Index],5120*512);
  SetLength(fValues[Index],5120*512);
 end;

 // The last prompt position predicts the first score token.
 for Index:=0 to 7 do begin
  result:=Decode(Prompt[Index]);
 end;
end;

// Greedy constrained generation. Each event orders time, rhythm,
// structure, key, chord and one or more melody pitches.
function TPasLLMSheetSage.Generate(const aMemory:TPasLLMFloatDynamicArray;
                                   const aFrames:TPasLLMInt32):TPasLLMInt32DynamicArray;
var Logits:TPasLLMFloatDynamicArray;
    Last,Shift,Count,Token,Pending:TPasLLMInt32;
    Peak:TPasLLMFloat;

 // Only tokens in a legal interval can replace the current candidate.
 procedure Consider(const aFirst,aEnd:TPasLLMInt32);
 var Index:TPasLLMInt32;
 begin
  for Index:=aFirst to aEnd-1 do begin
   if Logits[Index]>Peak then begin
    Peak:=Logits[Index];
    Token:=Index;
   end;
  end;
 end;

begin

 // The grammar tracks the most recent event type and any incomplete pitch.
 result:=nil;
 SetLength(result,5112);
 Logits:=Start(aMemory);
 Last:=-1;
 Shift:=0;
 Count:=0;
 Pending:=0;
 while Count<length(result) do begin
  Token:=-1;
  Peak:=-MaxSingle;

  // The available token intervals depend on the ordering within the current event.
  if Last>=0 then begin
   Consider(2,3);
  end;
  if Shift<4 then begin
   Consider(260,517);
  end;
  if Pending=1 then begin
   Consider(30709,30965);
  end else if Pending=2 then begin
   Consider(31398,31678);
  end else begin
   if Last<0 then begin
    Consider(517,30517);
   end;
   if Last<1 then begin
    Consider(30517,30965);
   end;
   if Last<2 then begin
    Consider(30965,30988);
   end;
   if Last<3 then begin
    Consider(30988,31012);
   end;
   if Last<4 then begin
    Consider(31037,31398);
   end;
   Consider(31398,31654);
  end;

  // A time beyond the source marks the start of the padded part of the window.
  if Token<0 then begin
   raise EInvalidOp.Create('No finite transcription logit');
  end;
  if (Token=2) or ((Token>=517) and (Token<30517) and ((Token-517)>=aFrames*4)) then begin
   break;
  end;
  result[Count]:=Token;
  inc(Count);
  Pending:=0;
  if Token<517 then begin
   Last:=-1;
   inc(Shift);
  end else begin

   // The accepted token determines the next legal event types.
   Shift:=0;
   if Token<30517 then begin
    Last:=0;
   end else if Token<30965 then begin
    Last:=1;
    Pending:=ord(Token<30709);
   end else if Token<30988 then begin
    Last:=2;
   end else if Token<31012 then begin
    Last:=3;
   end else if Token<31398 then begin
    Last:=4;
   end else begin
    Last:=5;
    Pending:=2*ord(Token<31654);
   end;
  end;
  if assigned(fProgress) and ((Count mod 16)=0) then begin
   fProgress(Count,5112);
  end;
  Logits:=Decode(Token);
 end;
 SetLength(result,Count);

end;


// Map the twelve roots of each chord quality and its allowed inversions.
function Chord(const aToken:TPasLLMInt32):TPasLLMUTF8String;
// The event vocabulary groups chord roots by quality and inversion.
const Roots:array[0..11] of TPasLLMUTF8String=('C','Db','D','Eb','E','F','F#','G','Ab','A','Bb','B');
      First:array[0..14] of TPasLLMInt32=(31038,31086,31134,31146,31158,31206,31254,31302,
                                           31314,31326,31338,31350,31362,31374,31386);
      Suffix:array[0..14] of TPasLLMUTF8String=('','m','dim','aug','maj7','m7','7','m7b5',
                                                'dim7','mMaj7','sus2','sus4','7sus4','6','m6');
      Bass:array[0..6,0..3] of TPasLLMInt32=((2,4,7,0),(2,3,7,0),(0,0,0,0),(0,0,0,0),(4,7,11,0),(3,7,10,0),(4,7,10,0));
var Kind,Root,Offset,Interval:TPasLLMInt32;
begin
 Kind:=14;
 while (Kind>0) and (aToken<First[Kind]) do begin
  dec(Kind);
 end;
 Offset:=aToken-First[Kind];
 Interval:=0;
 if Kind in [0,1,4,5,6] then begin
  Root:=Offset div 4;
  Interval:=Bass[Kind,Offset mod 4];
 end else begin
  Root:=Offset;
 end;
 result:=Roots[Root]+Suffix[Kind];
 if Interval<>0 then begin
  result:=result+'/'+Roots[(Root+Interval) mod 12];
 end;
end;

// One subbeat is a sixteenth note. Time tokens give hundredths of a second.
// Use the first meter and key and fit the score's constant tempo to the
// observed span. Clip notes where the next event takes over the same voice.
procedure AppendWindow(var aScore:TPasLLMMusicScore;const aTokens:TPasLLMInt32DynamicArray;
                       const aStart,aSamples:TPasLLMInt32);
// Pitch classes and note durations are encoded as vocabulary offsets.
const Keys:array[0..11] of TPasLLMUTF8String=('C','Db','D','Eb','E','F','F#','G','Ab','A','Bb','B');
      Durations:array[0..23] of TPasLLMInt32=(1,2,3,4,6,8,12,16,24,32,48,64,96,128,192,256,
                                              384,512,768,1024,1536,2048,3072,4096);
type TPasLLMVoiceCounts=array[TPasLLMMusicVoice] of TPasLLMInt32;
     PPasLLMSheetChord=^TPasLLMMusicChord;
var Index,Token,Tick,StartTick,EndTick,FirstTick,LastTick,FirstTime,LastTime,Time,Tempo:TPasLLMInt32;
    Count,ChordCount,LengthTicks:TPasLLMInt32;
    VoiceCounts:TPasLLMVoiceCounts;
    Voice:TPasLLMMusicVoice;
    Note:PPasLLMMusicNote;
    CurrentChord:PPasLLMSheetChord;
begin

 // The first pass identifies the covered span in seconds and musical ticks.
 ChordCount:=0;
 FillChar(VoiceCounts,SizeOf(TPasLLMVoiceCounts),#0);
 Tick:=0;
 FirstTime:=-1;
 FirstTick:=0;
 LastTime:=0;
 LastTick:=0;
 for Index:=0 to length(aTokens)-1 do begin
  Token:=aTokens[Index];
  if Token<517 then begin
   inc(Tick,Token-260);
  end else if Token<30517 then begin
   Time:=Token-517;
   if FirstTime<0 then begin
    FirstTime:=Time;
    FirstTick:=Tick;
   end;
   if Time>LastTime then begin
    LastTime:=Time;
    LastTick:=Tick;
   end;
  end else if (Token<30709) and (aScore.MeterNumerator=0) then begin
   aScore.MeterNumerator:=1+((Token-30517) div 6);
   aScore.MeterDenominator:=1 shl ((Token-30517) mod 6);
  end else if (Token>=30988) and (Token<31012) and (aScore.Key='') then begin
   aScore.Key:=Keys[(Token-30988) mod 12];
   if Token>=31000 then begin
    aScore.Key:=aScore.Key+'m';
   end;
  end else if (Token>=31038) and (Token<31398) then begin
   inc(ChordCount);
  end else if (Token>=31398) and (Token<31654) then begin
   inc(VoiceCounts[TPasLLMMusicVoice(ord(Token>=31526))]);
  end;
 end;

 // The first window establishes the tempo for the complete transcription.
 if length(aScore.Tempos)=0 then begin
  Tempo:=120;
  if (LastTick>FirstTick) and (LastTime>FirstTime) and (FirstTime>=0) then begin
   Tempo:=EnsureRange(round(1500.0*(LastTick-FirstTick)/(LastTime-FirstTime)),20,300);
  end;
  SetLength(aScore.Tempos,1);
  aScore.Tempos[0].QuarterNotesPerMinute:=Tempo;
  aScore.TicksPerQuarter:=8;
 end;
 Tempo:=aScore.Tempos[0].QuarterNotesPerMinute;
 StartTick:=round(aStart*(Tempo/180000.0));
 EndTick:=max(StartTick+1,round((aStart+aSamples)*(Tempo/180000.0)));
 aScore.LengthTicks:=EndTick;

 // Reserve space once per window. Simultaneous events may share one slot.
 Count:=length(aScore.Chords);
 SetLength(aScore.Chords,Count+ChordCount);
 ChordCount:=Count;
 for Voice:=low(TPasLLMMusicVoice) to high(TPasLLMMusicVoice) do begin
  Count:=length(aScore.Voices[Voice]);
  SetLength(aScore.Voices[Voice],Count+VoiceCounts[Voice]);
  VoiceCounts[Voice]:=Count;
 end;

 // The second pass places chords and pitches on the absolute score timeline.
 Tick:=StartTick;
 for Index:=0 to length(aTokens)-1 do begin
  Token:=aTokens[Index];
  if Token<517 then begin
   inc(Tick,(Token-260)*2);
   if Tick>=EndTick then begin
    break;
   end;
  end else if (Token>=31038) and (Token<31398) then begin
   if (ChordCount=0) or (aScore.Chords[ChordCount-1].StartTick<>Tick) then begin
    inc(ChordCount);
   end;
   CurrentChord:=@aScore.Chords[ChordCount-1];
   CurrentChord^.StartTick:=Tick;
   CurrentChord^.Symbol:=Chord(Token);
  end else if (Token>=31398) and (Token<31654) then begin
   Voice:=TPasLLMMusicVoice(ord(Token>=31526));
   Count:=VoiceCounts[Voice];
   if Count>0 then begin
    Note:=@aScore.Voices[Voice][Count-1];
    if Note^.StartTick=Tick then begin
     continue;
    end;
    Note^.DurationTicks:=min(Note^.DurationTicks,Tick-Note^.StartTick);
   end;

   // A pitch without a following duration spans one subbeat.
   LengthTicks:=2;
   if (Index<(length(aTokens)-1)) and (aTokens[Index+1]>=31654) then begin
    LengthTicks:=2*Durations[aTokens[Index+1]-31654];
   end;
   Note:=@aScore.Voices[Voice][Count];
   Note^.StartTick:=Tick;
   Note^.DurationTicks:=min(LengthTicks,EndTick-Tick);
   Note^.Pitch:=(Token-31398) mod 128;
   inc(VoiceCounts[Voice]);
  end;
 end;
 SetLength(aScore.Chords,ChordCount);
 for Voice:=low(TPasLLMMusicVoice) to high(TPasLLMMusicVoice) do begin
  SetLength(aScore.Voices[Voice],VoiceCounts[Voice]);
 end;
end;

// Each independent encoder window contributes events to the same two-voice score.
function TPasLLMSheetSage.Transcribe(const aMono:TPasLLMFloatDynamicArray):TPasLLMMusicScore;
// The acoustic encoder expects five minutes at 24 kHz.
const WindowSamples=300*24000;
var StartSample,Count:TPasLLMInt32;
    Empty:TPasLLMMusicScore;
    Input,Memory:TPasLLMFloatDynamicArray;
    Tokens:TPasLLMInt32DynamicArray;
begin

 // The input can cover at most two complete windows.
 if (length(aMono)<1025) or (length(aMono)>2*WindowSamples) then begin
  raise EArgumentException.Create('Expected 1025 samples to 600 seconds of mono audio at 24 kHz');
 end;
 FillChar(Empty,SizeOf(TPasLLMMusicScore),#0);
 result:=Empty;
 StartSample:=0;
 while StartSample<length(aMono) do begin
  Count:=min(WindowSamples,length(aMono)-StartSample);
  Input:=copy(aMono,StartSample,Count);
  // The encoder attends to the silence at the end of the fixed window.
  SetLength(Input,WindowSamples);
  Memory:=Encode(Input);
  Tokens:=Generate(Memory,(Count+959) div 960);
  AppendWindow(result,Tokens,StartSample,Count);
  inc(StartSample,Count);
 end;

 // A missing meter defaults to common time.
 if result.MeterNumerator=0 then begin
  result.MeterNumerator:=4;
  result.MeterDenominator:=4;
 end;
end;

end.
