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
unit PasLLM.Arch.Gemma4.Audio;

{$i PasLLM.inc}

interface

uses PasJSON,PasLLM.Types,PasLLM.Arch.Language;

function Gemma4Audio(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject;
                     const aAudio:TPasLLMLanguageAudio):TPasLLMFloatDynamicArray;

implementation

uses SysUtils,Math,PasLLM.Arch.Gemma4.Layers;

const AudioModel='model.audio_tower.';
      AudioRate=16000;
      MaximumSamples=30*AudioRate;

// Windowed sinc resampling preserves the 8 kHz Nyquist limit when downsampling.
function Mono16k(const aAudio:TPasLLMLanguageAudio):TPasLLMFloatDynamicArray;
var Count,Index,First,Last,Source,Radius:TPasLLMInt32;
    Time,Distance,Cutoff,Weight,Sum,Signal:TPasLLMDouble;
begin

 result:=nil;
 if (aAudio.SampleRate<=0) or (aAudio.SampleRate>768000) then begin
  raise ERangeError.Create('Invalid Gemma 4 input sample rate');
 end;
 Count:=min(TPasLLMInt64(MaximumSamples),(TPasLLMInt64(length(aAudio.Samples))*AudioRate) div aAudio.SampleRate);
 if aAudio.SampleRate=AudioRate then begin
  result:=copy(aAudio.Samples,0,Count);
  exit;
 end;

 SetLength(result,Count);
 Cutoff:=min(1.0,AudioRate/aAudio.SampleRate);
 Radius:=ceil(16.0/Cutoff);
 for Index:=0 to Count-1 do begin
  Time:=Index*(aAudio.SampleRate/AudioRate);
  First:=max(0,floor(Time)-Radius);
  Last:=min(length(aAudio.Samples)-1,floor(Time)+Radius);
  Sum:=0.0;
  Signal:=0.0;
  for Source:=First to Last do begin
   Distance:=Time-Source;
   if abs(Distance)>=Radius then begin
    continue;
   end;
   if abs(Distance)<1e-12 then begin
    Weight:=Cutoff;
   end else begin
    Weight:=sin(Pi*Distance*Cutoff)/(Pi*Distance);
   end;
   Weight:=Weight*(0.42+(0.5*cos(Pi*Distance/Radius))+(0.08*cos(2.0*Pi*Distance/Radius)));
   Signal:=Signal+(Weight*aAudio.Samples[Source]);
   Sum:=Sum+Weight;
  end;
  result[Index]:=Signal/Sum;
 end;

end;

// The released processor uses magnitude, HTK triangles in Hz and a periodic Hann window.
function MelFeatures(const aPCM:TPasLLMFloatDynamicArray;const aBins:TPasLLMInt32;
                     out aFrames:TPasLLMInt32):TPasLLMFloatDynamicArray;
const FFT=512;
      WindowLength=320;
      Hop=160;
var Window:array[0..WindowLength-1] of TPasLLMDouble;
    RealPart,ImagPart:array[0..FFT-1] of TPasLLMDouble;
    Magnitude:array[0..FFT div 2] of TPasLLMDouble;
    Cosine,Sine:array[0..(FFT div 2)-1] of TPasLLMDouble;
    Reverse:array[0..FFT-1] of TPasLLMInt32;
    Edges,Filters:TPasLLMFloatDynamicArray;
    Index,FrequencyIndex,Frame,Bin,Start,Sample,Angle:TPasLLMInt32;
    RemainingBits,BitIndex,ReversedIndex,Offset,Half,Stride,EvenIndex,OddIndex,PairIndex:TPasLLMInt32;
    Frequency,Rising,Falling,EvenReal,EvenImaginary,OddReal,OddImaginary,Sum:TPasLLMDouble;
begin

 result:=nil;
 aFrames:=(length(aPCM)-1) div Hop;
 if (aFrames<=0) or (aBins<1) then begin
  raise EConvertError.Create('Gemma 4 audio requires at least 161 samples at 16 kHz');
 end;
 SetLength(result,aFrames*aBins);
 SetLength(Edges,aBins+2);
 SetLength(Filters,aBins*((FFT div 2)+1));

 // Convert the uniformly spaced mel edges to Hz before building the triangular filters.
 for Index:=0 to aBins+1 do begin
  Edges[Index]:=700.0*(power(1.0+(8000.0/700.0),Index/(aBins+1))-1.0);
 end;
 for FrequencyIndex:=0 to FFT div 2 do begin
  Frequency:=FrequencyIndex*(AudioRate/FFT);
  for Bin:=0 to aBins-1 do begin
   Rising:=(Frequency-Edges[Bin])/(Edges[Bin+1]-Edges[Bin]);
   Falling:=(Edges[Bin+2]-Frequency)/(Edges[Bin+2]-Edges[Bin+1]);
   Filters[(Bin*((FFT div 2)+1))+FrequencyIndex]:=max(0.0,min(Rising,Falling));
  end;
 end;

 // All frames share one analysis window and one set of FFT rotations.
 for Index:=0 to WindowLength-1 do begin
  Window[Index]:=0.5-(0.5*cos(2.0*Pi*Index/WindowLength));
 end;
 for Index:=0 to (FFT div 2)-1 do begin
  Cosine[Index]:=cos(2.0*Pi*Index/FFT);
  Sine[Index]:=-sin(2.0*Pi*Index/FFT);
 end;

 // Reverse the nine index bits for the in-place radix-2 transform.
 for Index:=0 to FFT-1 do begin
  RemainingBits:=Index;
  ReversedIndex:=0;
  for BitIndex:=1 to 9 do begin
   ReversedIndex:=(ReversedIndex shl 1) or (RemainingBits and 1);
   RemainingBits:=RemainingBits shr 1;
  end;
  Reverse[Index]:=ReversedIndex;
 end;

 for Frame:=0 to aFrames-1 do begin

  // Place the windowed samples and zero padding at bit-reversed offsets.
  Start:=(Frame*Hop)-Hop;
  for Index:=0 to FFT-1 do begin
   Sample:=Start+Index;
   ReversedIndex:=Reverse[Index];
   if (Index<WindowLength) and (Sample>=0) and (Sample<length(aPCM)) then begin
    RealPart[ReversedIndex]:=aPCM[Sample]*Window[Index];
   end else begin
    RealPart[ReversedIndex]:=0.0;
   end;
   ImagPart[ReversedIndex]:=0.0;
  end;

  // Each stage combines pairs separated by half the current span.
  Half:=1;
  while Half<FFT do begin
   Stride:=FFT div (2*Half);
   Offset:=0;
   while Offset<FFT do begin
    for PairIndex:=0 to Half-1 do begin

     Angle:=PairIndex*Stride;
     EvenIndex:=Offset+PairIndex;
     OddIndex:=EvenIndex+Half;
     EvenReal:=RealPart[EvenIndex];
     EvenImaginary:=ImagPart[EvenIndex];

     OddReal:=(RealPart[OddIndex]*Cosine[Angle])-(ImagPart[OddIndex]*Sine[Angle]);
     OddImaginary:=(RealPart[OddIndex]*Sine[Angle])+(ImagPart[OddIndex]*Cosine[Angle]);
     RealPart[EvenIndex]:=EvenReal+OddReal;
     ImagPart[EvenIndex]:=EvenImaginary+OddImaginary;
     RealPart[OddIndex]:=EvenReal-OddReal;
     ImagPart[OddIndex]:=EvenImaginary-OddImaginary;

    end;
    inc(Offset,2*Half);
   end;
   Half:=Half*2;
  end;

  // Project the positive-frequency magnitudes into log mel bins.
  for FrequencyIndex:=0 to FFT div 2 do begin
   Magnitude[FrequencyIndex]:=sqrt(sqr(RealPart[FrequencyIndex])+sqr(ImagPart[FrequencyIndex]));
  end;

  for Bin:=0 to aBins-1 do begin
   Sum:=0.0;
   for FrequencyIndex:=0 to FFT div 2 do begin
    Sum:=Sum+(Magnitude[FrequencyIndex]*Filters[(Bin*((FFT div 2)+1))+FrequencyIndex]);
   end;
   result[(Frame*aBins)+Bin]:=ln(Sum+0.001);
  end;

 end;

end;

// Gather each 3x3 convolution patch in [channel,time,frequency] order, one time tile at a time.
procedure Subsample(const aWeights:TPasLLMLanguageWeights;var aFeatures:TPasLLMFloatDynamicArray;
                    var aFrames,aBins,aChannels:TPasLLMInt32;const aLayer:TPasLLMInt32;const aEpsilon:TPasLLMDouble);
const TileFrames=8;
var HF,GG,Name:string;
    Scale,Patches,Tile,Output:TPasLLMFloatDynamicArray;
    OutputFrames,OutputBins,OutputChannels,PatchWidth,First,Count,TimeIndex,BinIndex:TPasLLMInt32;
    Channel,KernelRow,KernelColumn,SourceFrame,SourceBin,Base,Offset:TPasLLMInt32;
    Mean,Variance,Value:TPasLLMDouble;
begin

 // Read the channel scales and compute the stride-two output dimensions.
 HF:=AudioModel+'subsample_conv_projection.layer'+IntToStr(aLayer)+'.';
 GG:='a.conv1d.'+IntToStr(aLayer);
 Name:=GemmaName(aWeights,HF+'conv.weight',GG+'.weight');
 Scale:=aWeights.Read(GemmaName(aWeights,HF+'norm.weight',GG+'.norm.weight'));
 OutputFrames:=(aFrames+1) div 2;
 OutputBins:=(aBins+1) div 2;
 OutputChannels:=length(Scale);
 PatchWidth:=9*aChannels;
 SetLength(Output,TPasLLMSizeInt(OutputFrames)*OutputBins*OutputChannels);

 First:=0;
 while First<OutputFrames do begin

  // Gather this tile in the convolution kernel's channel-major order.
  Count:=min(TileFrames,OutputFrames-First);
  SetLength(Patches,Count*OutputBins*PatchWidth);
  for TimeIndex:=0 to Count-1 do begin
   for BinIndex:=0 to OutputBins-1 do begin
    Base:=((TimeIndex*OutputBins)+BinIndex)*PatchWidth;
    for Channel:=0 to aChannels-1 do begin
     for KernelRow:=0 to 2 do begin
      SourceFrame:=((First+TimeIndex)*2)+KernelRow-1;
      for KernelColumn:=0 to 2 do begin
       SourceBin:=(2*BinIndex)+KernelColumn-1;
       Offset:=Base+((Channel*3+KernelRow)*3)+KernelColumn;
       if (SourceFrame>=0) and (SourceFrame<aFrames) and (SourceBin>=0) and (SourceBin<aBins) then begin
        Patches[Offset]:=aFeatures[((SourceFrame*aBins+SourceBin)*aChannels)+Channel];
       end else begin
        Patches[Offset]:=0.0;
       end;
      end;
     end;
    end;
   end;
  end;

  // Normalize over the output channels and apply ReLU to each pixel.
  Tile:=aWeights.LinearRows(Name,Patches,PatchWidth);
  for TimeIndex:=0 to (Count*OutputBins)-1 do begin
   Base:=TimeIndex*OutputChannels;
   Mean:=0.0;
   for Channel:=0 to OutputChannels-1 do begin
    Mean:=Mean+Tile[Base+Channel];
   end;
   Mean:=Mean/OutputChannels;
   Variance:=0.0;
   for Channel:=0 to OutputChannels-1 do begin
    Variance:=Variance+sqr(Tile[Base+Channel]-Mean);
   end;
   Variance:=1.0/sqrt((Variance/OutputChannels)+aEpsilon);
   Offset:=((First*OutputBins)+TimeIndex)*OutputChannels;
   for Channel:=0 to OutputChannels-1 do begin
    Value:=(Tile[Base+Channel]-Mean)*Variance*Scale[Channel];
    Output[Offset+Channel]:=max(0.0,Value);
   end;
  end;
  inc(First,Count);

 end;

 aFeatures:=Output;
 aFrames:=OutputFrames;
 aBins:=OutputBins;
 aChannels:=OutputChannels;

end;

function Gemma4Audio(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject;
                     const aAudio:TPasLLMLanguageAudio):TPasLLMFloatDynamicArray;
var Hidden,Norm,Query,Key,Value,Context,Relative,Positions,Scores:TPasLLMFloatDynamicArray;
    Scale,Kernel,Branch,GatedValues,Depthwise,Bias:TPasLLMFloatDynamicArray;
    HFPrefix,GGUFPrefix:string;
    Layer,LayerCount,Width,Heads,HeadWidth,Frames,Bins,Channels,PastHorizon,KernelSize:TPasLLMInt32;
    Row,Head,Channel,Index,Lag,Count:TPasLLMInt32;
    Base,HeadOffset,LagOffset:TPasLLMSizeInt;
    KeyRow,RelativeRow:PPasLLMFloatArray;
    Epsilon,Cap,Residual,Clip,Frequency,Multiplier,DotProduct:TPasLLMDouble;

 procedure Clamp(var aValues:TPasLLMFloatDynamicArray);
 var Index:TPasLLMSizeInt;
 begin
  for Index:=0 to length(aValues)-1 do begin
   aValues[Index]:=max(-Clip,min(Clip,aValues[Index]));
  end;
 end;

 function Read(const aHF,aGG:string):TPasLLMFloatDynamicArray;
 begin
  result:=aWeights.Read(GemmaName(aWeights,HFPrefix+aHF,GGUFPrefix+aGG));
 end;

 procedure Normalize(var aValues:TPasLLMFloatDynamicArray;const aHF,aGG:string);
 begin
  GemmaNorm(aValues,Read(aHF+'.weight',aGG+'.weight'),Width,Epsilon);
 end;

 function Project(const aHF,aGG:string;const aInput:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
 begin
  result:=GemmaProject(aWeights,HFPrefix+aHF,GGUFPrefix+aGG,aInput,aWidth);
 end;

 procedure FeedForward(const aModule,aSuffix:string);
 var Projected:TPasLLMFloatDynamicArray;
     Index:TPasLLMSizeInt;
 begin

  // Apply the normalized expansion and SiLU before the contraction.
  Projected:=copy(Hidden);
  Clamp(Projected);
  Normalize(Projected,aModule+'.pre_layer_norm','ffn_norm'+aSuffix);
  Projected:=Project(aModule+'.ffw_layer_1','ffn_up'+aSuffix,Projected,Width);
  for Index:=0 to length(Projected)-1 do begin
   Projected[Index]:=Projected[Index]*GemmaSigmoid(Projected[Index]);
  end;

  Projected:=Project(aModule+'.ffw_layer_2','ffn_down'+aSuffix,Projected,length(Projected) div Frames);
  Clamp(Projected);
  Normalize(Projected,aModule+'.post_layer_norm','ffn_post_norm'+aSuffix);
  GemmaResidual(Hidden,Projected,Residual);

 end;

begin

 // Check the conformer's temporal context and projection dimensions.
 if not assigned(aConfig) then begin
  raise EConvertError.Create('Gemma 4 audio projector is missing');
 end;
 Width:=TPasJSON.GetInt64(aConfig.Properties['hidden_size'],1024);
 Heads:=TPasJSON.GetInt64(aConfig.Properties['num_attention_heads'],8);
 LayerCount:=TPasJSON.GetInt64(aConfig.Properties['num_hidden_layers'],12);
 PastHorizon:=TPasJSON.GetInt64(aConfig.Properties['attention_context_left'],13)-1;
 Bins:=TPasJSON.GetInt64(aConfig.Properties['num_mel_bins'],128);
 Cap:=TPasJSON.GetNumber(aConfig.Properties['attention_logit_cap'],50.0);
 Epsilon:=TPasJSON.GetNumber(aConfig.Properties['rms_norm_eps'],1e-6);
 Residual:=TPasJSON.GetNumber(aConfig.Properties['residual_weight'],0.5);
 Clip:=TPasJSON.GetNumber(aConfig.Properties['gradient_clipping'],1e10);
 if (Width<2) or ((Width and 1)<>0) or (Heads<=0) or ((Width mod Heads)<>0) or (Bins<=0) or
    (PastHorizon<=0) or (Cap<=0) or (TPasJSON.GetInt64(aConfig.Properties['attention_context_right'],0)<>0) or
    (TPasJSON.GetInt64(aConfig.Properties['attention_chunk_size'],12)<>PastHorizon) then begin
  raise EConvertError.Create('Unsupported Gemma 4 audio configuration');
 end;

 // Turn PCM into mel frames, then subsample time and frequency twice.
 HeadWidth:=Width div Heads;
 Channels:=1;
 Hidden:=MelFeatures(Mono16k(aAudio),Bins,Frames);
 Subsample(aWeights,Hidden,Frames,Bins,Channels,0,Epsilon);
 Subsample(aWeights,Hidden,Frames,Bins,Channels,1,Epsilon);
 Hidden:=GemmaProject(aWeights,AudioModel+'subsample_conv_projection.input_proj_linear','a.input_projection',Hidden,Bins*Channels);

 // The relative shift addresses this table by the nonnegative distance to the key.
 SetLength(Positions,(PastHorizon+1)*Width);
 SetLength(Scores,PastHorizon+1);
 for Lag:=0 to PastHorizon do begin
  for Channel:=0 to (Width div 2)-1 do begin
   Frequency:=Lag*power(10000.0,-Channel/max(1,(Width div 2)-1));
   Positions[(Lag*Width)+Channel]:=sin(Frequency);
   Positions[(Lag*Width)+(Width div 2)+Channel]:=cos(Frequency);
  end;
 end;

 for Layer:=0 to LayerCount-1 do begin

  // The first half-step feeds the block's relative attention.
  HFPrefix:=AudioModel+'layers.'+IntToStr(Layer)+'.';
  GGUFPrefix:='a.blk.'+IntToStr(Layer)+'.';
  FeedForward('feed_forward1','');

  // Project the head vectors and the keys for each relative position.
  Norm:=copy(Hidden);
  Clamp(Norm);
  Normalize(Norm,'norm_pre_attn','attn_pre_norm');
  Query:=Project('self_attn.q_proj','attn_q',Norm,Width);
  Key:=Project('self_attn.k_proj','attn_k',Norm,Width);
  Value:=Project('self_attn.v_proj','attn_v',Norm,Width);
  Relative:=Project('self_attn.relative_k_proj','attn_k_rel',Positions,Width);
  Scale:=Read('self_attn.per_dim_scale','per_dim_scale.weight');
  for Channel:=0 to HeadWidth-1 do begin
   // GGUF stores the converter's softplus-transformed query scale.
   if not aWeights.GGUF then begin
    Scale[Channel]:=max(0.0,Scale[Channel])+ln(1.0+exp(-abs(Scale[Channel])));
   end;
   Scale[Channel]:=Scale[Channel]/(sqrt(HeadWidth)*ln(2.0));
  end;

  // Accumulate the content and relative-position scores over each allowed key.
  Multiplier:=ln(1.0+exp(1.0))/ln(2.0);
  SetLength(Context,length(Query));
  for Row:=0 to Frames-1 do begin
   // The processor's attention mask tests distance < context_left - 1.
   Count:=min(PastHorizon,Row+1);
   for Head:=0 to Heads-1 do begin
    HeadOffset:=TPasLLMSizeInt(Head)*HeadWidth;
    Base:=(TPasLLMSizeInt(Row)*Width)+HeadOffset;
    for Lag:=0 to Count-1 do begin
     LagOffset:=TPasLLMSizeInt(Lag)*Width;
     KeyRow:=@Key[Base-LagOffset];
     RelativeRow:=@Relative[LagOffset+HeadOffset];

     DotProduct:=0.0;
     for Channel:=0 to HeadWidth-1 do begin
      DotProduct:=DotProduct+((Query[Base+Channel]*Scale[Channel])*
                             ((KeyRow^[Channel]*Multiplier)+RelativeRow^[Channel]));
     end;
     Scores[Lag]:=Cap*tanh(DotProduct/Cap);
    end;

    GemmaSoftmax(Scores,Count);
    for Channel:=0 to HeadWidth-1 do begin
     DotProduct:=0.0;
     for Lag:=0 to Count-1 do begin
      DotProduct:=DotProduct+(Scores[Lag]*Value[Base+Channel-(Lag*Width)]);
     end;
     Context[Base+Channel]:=DotProduct;
    end;
   end;
  end;

  Branch:=Project('self_attn.post','attn_out',Context,Width);
  Clamp(Branch);
  Normalize(Branch,'norm_post_attn','attn_post_norm');
  GemmaResidual(Hidden,Branch);

  // The GLU feeds a causal depthwise convolution with zero left padding.
  Norm:=copy(Hidden);
  Normalize(Norm,'lconv1d.pre_layer_norm','conv_norm');
  Branch:=Project('lconv1d.linear_start','conv_pw1',Norm,Width);
  SetLength(GatedValues,length(Hidden));
  for Row:=0 to Frames-1 do begin
   Base:=Row*Width;
   for Channel:=0 to Width-1 do begin
    GatedValues[Base+Channel]:=Branch[(2*Base)+Channel]*GemmaSigmoid(Branch[(2*Base)+Width+Channel]);
   end;
  end;

  // Filter each channel using only the current frame and its past.
  Kernel:=Read('lconv1d.depthwise_conv1d.weight','conv_dw.weight');
  KernelSize:=length(Kernel) div Width;
  SetLength(Depthwise,length(GatedValues));
  for Row:=0 to Frames-1 do begin
   for Channel:=0 to Width-1 do begin
    DotProduct:=0.0;
    for Lag:=0 to min(KernelSize-1,Row) do begin
     DotProduct:=DotProduct+(GatedValues[((Row-Lag)*Width)+Channel]*Kernel[(Channel*KernelSize)+KernelSize-1-Lag]);
    end;
    Depthwise[(Row*Width)+Channel]:=DotProduct;
   end;
  end;

  Clamp(Depthwise);
  Normalize(Depthwise,'lconv1d.conv_norm','norm_conv');
  for Index:=0 to length(Depthwise)-1 do begin
   Depthwise[Index]:=Depthwise[Index]*GemmaSigmoid(Depthwise[Index]);
  end;
  Branch:=Project('lconv1d.linear_end','conv_pw2',Depthwise,Width);
  GemmaResidual(Hidden,Branch);

  // Finish the second half-step and normalize the conformer output.
  FeedForward('feed_forward2','_1');
  Clamp(Hidden);
  Normalize(Hidden,'norm_out','ln2');
 end;

 // Convert the audio representation into the text decoder's embedding space.
 Hidden:=GemmaProject(aWeights,AudioModel+'output_proj','a.pre_encode.out',Hidden,Width);
 Bias:=aWeights.Read(GemmaName(aWeights,AudioModel+'output_proj.bias','a.pre_encode.out.bias'));
 Width:=length(Bias);
 for Row:=0 to Frames-1 do begin
  for Channel:=0 to Width-1 do begin
   Hidden[(Row*Width)+Channel]:=Hidden[(Row*Width)+Channel]+Bias[Channel];
  end;
 end;
 GemmaNorm(Hidden,nil,Width,Epsilon);
 result:=GemmaProject(aWeights,'model.embed_audio.embedding_projection','mm.a.input_projection',Hidden,Width);

end;

end.
