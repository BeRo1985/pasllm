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
unit PasLLM.Arch.Ministral;
{$i PasLLM.inc}

interface

uses PasJSON,PasLLM.Types,PasLLM.Arch.Language;

type TPasLLMMinistralLayer=record
      Prefix:string;
      AttentionNorm:TPasLLMFloatDynamicArray;
      FFNNorm:TPasLLMFloatDynamicArray;
      Keys:TPasLLMFloatDynamicArray;
      Values:TPasLLMFloatDynamicArray;
     end;
     PPasLLMMinistralLayer=^TPasLLMMinistralLayer;
     TPasLLMMinistralLayers=array of TPasLLMMinistralLayer;

     { TPasLLMMinistralDecoder }
     TPasLLMMinistralDecoder=class(TPasLLMLanguageDecoder)
      private
       fWidth:TPasLLMInt32;
       fHeads:TPasLLMInt32;
       fKVHeads:TPasLLMInt32;
       fHeadWidth:TPasLLMInt32;
       fOriginal:TPasLLMInt32;
       fLength:TPasLLMInt32;
       fEpsilon:TPasLLMFloat;
       fTemperature:TPasLLMFloat;
       fAmplitude:TPasLLMFloat;
       fFrequency:TPasLLMFloatDynamicArray;
       fNorm:TPasLLMFloatDynamicArray;
       fLayers:TPasLLMMinistralLayers;
       procedure PrepareRoPE;
       function Attention(var aLayer:TPasLLMMinistralLayer;const aInput,aRotary,aScales:TPasLLMFloatDynamicArray;
                          const aPosition:TPasLLMInt32):TPasLLMFloatDynamicArray;
       procedure ForwardRows(var aHidden:TPasLLMFloatDynamicArray;const aPositions,aRoPE:TPasLLMInt32);
      protected
       function OutputWeight:string; override;
       procedure VerifyRows(const aTokens:array of TPasLLMInt32;const aPosition,aRoPE:TPasLLMInt32;
                            out aRows:TPasLLMFloatDynamicArrayDynamicArray); override;
      public
       constructor Create(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject); override;
       destructor Destroy; override;
       procedure Reset; override;
       function CachedPositions:TPasLLMInt32; override;
       procedure Truncate(const aPosition:TPasLLMInt32); override;
       procedure Step(const aToken,aPosition:TPasLLMInt32;const aRoPE:TPasLLMLanguagePosition;
                      const aEmbedding:TPasLLMFloatDynamicArray;out aHidden:TPasLLMFloatDynamicArray); override;
       procedure StepBlock(const aTokens:array of TPasLLMInt32;const aPosition,aRoPE:TPasLLMInt32;
                           out aRows:TPasLLMFloatDynamicArrayDynamicArray);
       function EncodeImage(const aImage:TPasLLMLanguageImage):TPasLLMLanguageImageTokens; override;
     end;

implementation

uses SysUtils,Classes,Math,PasLLM.Arch.HeartMuLa.Transformer,PasLLM.Arch.HTDemucs.Matrix,
     PasLLM.Arch.QwenHybrid.Vision,PasLLM.Backend.GPU,PasLLM.SafeTensors;

const Language='language_model.model.';
      Vision='vision_tower.';
      Projector='multi_modal_projector.';

procedure RequireWidth(const aValues:TPasLLMFloatDynamicArray;const aSize:TPasLLMInt64);
begin
 if length(aValues)<>aSize then begin
  raise ERangeError.Create('Mismatched Ministral tensor dimensions');
 end;
end;

function RMS(const aInput,aWeight:TPasLLMFloatDynamicArray;const aEpsilon:TPasLLMFloat):TPasLLMFloatDynamicArray;
var Row,Column,Width:TPasLLMSizeInt;
    Sum:TPasLLMDouble;
    Scale:TPasLLMFloat;
begin

 result:=nil;
 Width:=length(aWeight);
 if (Width=0) or ((length(aInput) mod Width)<>0) then begin
  raise ERangeError.Create('Invalid Ministral RMSNorm dimensions');
 end;

 SetLength(result,length(aInput));
 Row:=0;
 while Row<length(aInput) do begin

  // Accumulate the squared channels before applying the learned row scale.
  Sum:=0.0;
  for Column:=0 to Width-1 do begin
   Sum:=Sum+sqr(TPasLLMDouble(aInput[Row+Column]));
  end;

  Scale:=1.0/sqrt((Sum/Width)+aEpsilon);
  for Column:=0 to Width-1 do begin
   result[Row+Column]:=(aInput[Row+Column]*Scale)*aWeight[Column];
  end;
  inc(Row,Width);

 end;

end;

procedure Add(var aTarget:TPasLLMFloatDynamicArray;const aResidual:TPasLLMFloatDynamicArray);
var Index:TPasLLMSizeInt;
    Value:PPasLLMFloat;
begin
 RequireWidth(aResidual,length(aTarget));
 for Index:=0 to length(aTarget)-1 do begin
  Value:=@aTarget[Index];
  Value^:=Value^+aResidual[Index];
 end;
end;

function ProjectRows(const aWeights:TPasLLMLanguageWeights;const aName:string;const aInput:TPasLLMFloatDynamicArray;
                     const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Quantized,Scales:TPasLLMFloatDynamicArray;
    Index:TPasLLMSizeInt;
    Magnitude,Spacing,Scale:TPasLLMFloat;
    Exponent:TPasLLMUInt32;
begin

 if aWeights.GGUF or (aWeights.DataType(aName)<>'F8_E4M3') then begin
  result:=aWeights.LinearRows(aName,aInput,aWidth);
  exit;
 end;

 // Static FP8 uses a separate input scale for each projection, even for projections of the same row.
 Scales:=aWeights.Read(copy(aName,1,length(aName)-length('weight'))+'activation_scale');
 RequireWidth(Scales,1);
 Scale:=Scales[0];
 if not (Scale>0.0) then begin
  raise ERangeError.Create('Invalid Ministral FP8 activation scale');
 end;

 // Round each scaled magnitude to the nearest representable E4M3 value.
 SetLength(Quantized,length(aInput));
 for Index:=0 to length(aInput)-1 do begin
  Magnitude:=min(448.0,abs(aInput[Index]/Scale));
  Exponent:=(PPasLLMUInt32(@Magnitude)^ shr 23) and $ff;
  Exponent:=(max(TPasLLMUInt32(121),Exponent)-3) shl 23;
  Spacing:=PPasLLMFloat(@Exponent)^;
  Magnitude:=(round(Magnitude/Spacing)*Spacing)*Scale;
  if aInput[Index]<0.0 then begin
   Magnitude:=-Magnitude;
  end;
  Quantized[Index]:=Magnitude;
 end;

 result:=aWeights.LinearRows(aName,Quantized,aWidth);

end;

function GatedMLP(const aWeights:TPasLLMLanguageWeights;const aPrefix:string;const aInput:TPasLLMFloatDynamicArray;
                  const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Gate,Up:TPasLLMFloatDynamicArray;
begin

 if aWeights.GGUF and aWeights.TryGatedMLP(aPrefix,aInput,result,length(aInput) div aWidth) then begin
  exit;
 end;

 // Compute the two input projections before applying the SiLU gate.
 if aWeights.GGUF then begin
  aWeights.LinearPair(aPrefix+'gate_proj.weight',aPrefix+'up_proj.weight',aInput,aWidth,Gate,Up);
 end else begin
  Gate:=ProjectRows(aWeights,aPrefix+'gate_proj.weight',aInput,aWidth);
  Up:=ProjectRows(aWeights,aPrefix+'up_proj.weight',aInput,aWidth);
 end;
 RequireWidth(Up,length(Gate));

 aWeights.Activate(pointer(Gate),length(Gate),TPasLLMActivation.SwiGLU,0.0,nil,pointer(Up));

 result:=ProjectRows(aWeights,aPrefix+'down_proj.weight',Gate,length(Gate) div (length(aInput) div aWidth));

end;

// Both public tensor layouts keep the order of rotary pairs, but use different positions for their imaginary parts.
procedure Rotate(var aValues:TPasLLMFloatDynamicArray;const aTable:TPasLLMFloatDynamicArray;
                 const aHeadWidth,aHeads:TPasLLMInt32;const aInterleaved:boolean);
var Row,Head,Pair,Left,Right,Phase,Base:TPasLLMSizeInt;
    X,Y,S,C:TPasLLMFloat;
begin

 if (aHeadWidth<2) or ((aHeadWidth and 1)<>0) or (aHeads<1) then begin
  raise ERangeError.Create('Invalid Ministral rotary head shape');
 end;
 RequireWidth(aValues,TPasLLMInt64(length(aTable))*aHeads);

 // Use each position's rotary phases for every head of that row.
 for Row:=0 to (length(aTable) div aHeadWidth)-1 do begin
  for Head:=0 to aHeads-1 do begin
   Base:=((Row*aHeads)+Head)*aHeadWidth;
   for Pair:=0 to (aHeadWidth div 2)-1 do begin
    if aInterleaved then begin
     Left:=Base+(Pair*2);
     Right:=Left+1;
    end else begin
     Left:=Base+Pair;
     Right:=Left+(aHeadWidth div 2);
    end;

    Phase:=(Row*aHeadWidth)+(Pair*2);
    C:=aTable[Phase];
    S:=aTable[Phase+1];
    X:=aValues[Left];
    Y:=aValues[Right];
    aValues[Left]:=(X*C)-(Y*S);
    aValues[Right]:=(Y*C)+(X*S);
   end;
  end;
 end;

end;

{ TPasLLMMinistralDecoder }

constructor TPasLLMMinistralDecoder.Create(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject);
var Layers,Index:TPasLLMInt32;
begin

 inherited Create(aWeights,aConfig);

 // Validate the attention and cache dimensions before allocating the layer table.
 fWidth:=TPasJSON.GetInt64(fConfig.Properties['hidden_size']);
 fHeads:=TPasJSON.GetInt64(fConfig.Properties['num_attention_heads']);
 fKVHeads:=TPasJSON.GetInt64(fConfig.Properties['num_key_value_heads']);
 fHeadWidth:=TPasJSON.GetInt64(fConfig.Properties['head_dim']);
 fEpsilon:=TPasJSON.GetNumber(fConfig.Properties['rms_norm_eps'],1.0e-5);
 Layers:=TPasJSON.GetInt64(fConfig.Properties['num_hidden_layers']);
 if (min(min(fWidth,fHeadWidth),min(fHeads,fKVHeads))<1) or (Layers<1) or
    (((fHeadWidth and 1)<>0) or ((fHeads mod fKVHeads)<>0)) or (fEpsilon<=0) or
    (TPasLLMInt64(fHeads)*fHeadWidth>high(TPasLLMInt32)) then begin
  raise ERangeError.Create('Invalid Ministral decoder dimensions');
 end;

 PrepareRoPE;
 SetLength(fLayers,Layers);
 for Index:=0 to Layers-1 do begin
  fLayers[Index].Prefix:=(Language+'layers.'+IntToStr(Index))+'.';
 end;

end;

destructor TPasLLMMinistralDecoder.Destroy;
begin
 Reset;
 inherited Destroy;
end;

procedure TPasLLMMinistralDecoder.PrepareRoPE;
var Rope:TPasJSONItemObject;
    Factor,Theta,Fast,Slow,Low,High,Ramp,Mask,MS,AllDims:TPasLLMDouble;
    Pair:TPasLLMInt32;
begin

 Rope:=fConfig.Properties['rope_parameters'] as TPasJSONItemObject;
 if not assigned(Rope) then begin
  raise EReadError.Create('Missing Ministral YaRN parameters');
 end;
 Theta:=TPasJSON.GetNumber(Rope.Properties['rope_theta'],1000000.0);
 Factor:=TPasJSON.GetNumber(Rope.Properties['factor'],1.0);
 Fast:=TPasJSON.GetNumber(Rope.Properties['beta_fast'],32.0);
 Slow:=TPasJSON.GetNumber(Rope.Properties['beta_slow'],1.0);
 fOriginal:=TPasJSON.GetInt64(Rope.Properties['original_max_position_embeddings'],16384);
 fTemperature:=TPasJSON.GetNumber(Rope.Properties['llama_4_scaling_beta'],0);
 if ((Theta<=1) or (Factor<1)) or ((min(Fast,Slow)<=0) or (fOriginal<=0)) then begin
  raise ERangeError.Create('Invalid Ministral rotary scaling');
 end;

 // Rotate fast frequencies at their training rate and interpolate long wavelengths.
 Low:=max(0,floor((fHeadWidth*ln(fOriginal/(Fast*2*pi)))/(2*ln(Theta))));
 High:=min(fHeadWidth-1,ceil((fHeadWidth*ln(fOriginal/(Slow*2*pi)))/(2*ln(Theta))));
 Ramp:=High-Low;
 if Ramp=0 then begin
  Ramp:=0.001;
 end;

 SetLength(fFrequency,fHeadWidth div 2);
 for Pair:=0 to length(fFrequency)-1 do begin
  Mask:=min(1.0,max(0.0,(Pair-Low)/Ramp));
  fFrequency[Pair]:=power(Theta,(-2.0*Pair)/fHeadWidth)*((1.0-Mask)+(Mask/Factor));
 end;

 // Scale the rotation amplitude once for all query and key heads.
 MS:=TPasJSON.GetNumber(Rope.Properties['mscale'],0);
 AllDims:=TPasJSON.GetNumber(Rope.Properties['mscale_all_dim'],0);
 if (MS<>0) and (AllDims<>0) then begin
  fAmplitude:=(1.0+((0.1*MS)*ln(Factor)))/(1.0+((0.1*AllDims)*ln(Factor)));
 end else begin
  fAmplitude:=1.0+(0.1*ln(Factor));
 end;
 fAmplitude:=TPasJSON.GetNumber(Rope.Properties['attention_factor'],fAmplitude);

end;

procedure TPasLLMMinistralDecoder.Reset;
var Index:TPasLLMInt32;
    Layer:PPasLLMMinistralLayer;
begin

 fLength:=0;
 for Index:=0 to length(fLayers)-1 do begin
  Layer:=@fLayers[Index];
  fWeights.ReleaseState(Layer^.Keys);
  fWeights.ReleaseState(Layer^.Values);
  Layer^.Keys:=nil;
  Layer^.Values:=nil;
 end;

end;

function TPasLLMMinistralDecoder.CachedPositions:TPasLLMInt32;
begin
 result:=fLength;
end;

// Plain attention: the key/value rows before a position describe it completely, later rows are written again.
procedure TPasLLMMinistralDecoder.Truncate(const aPosition:TPasLLMInt32);
begin
 if (aPosition<0) or (aPosition>fLength) then begin
  raise ERangeError.Create('Ministral decoder cannot extend its cached prefix');
 end;
 fLength:=aPosition;
end;

function TPasLLMMinistralDecoder.Attention(var aLayer:TPasLLMMinistralLayer;const aInput,aRotary,aScales:TPasLLMFloatDynamicArray;
                                          const aPosition:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Prefix:string;
    Q,K,V,AttendedRows:TPasLLMFloatDynamicArray;
    GPU:TPasLLMBackendGPU;
    KV,Capacity,MaxPositions:TPasLLMSizeInt;
    Width,Positions,Position,Column,EndPosition:TPasLLMInt32;

 // Use each projection's input quantization when streaming the weights or loading the first GGUF token.
 procedure ProjectInputs;
 begin
  if not assigned(Q) then begin
   if fWeights.GGUF then begin
    fWeights.LinearQKV(Prefix+'q_proj.weight',Prefix+'k_proj.weight',Prefix+'v_proj.weight',aInput,fWidth,Q,K,V);
   end else begin
    Q:=ProjectRows(fWeights,Prefix+'q_proj.weight',aInput,fWidth);
    K:=ProjectRows(fWeights,Prefix+'k_proj.weight',aInput,fWidth);
    V:=ProjectRows(fWeights,Prefix+'v_proj.weight',aInput,fWidth);
   end;
   RequireWidth(Q,TPasLLMInt64(Width)*Positions);
   RequireWidth(K,TPasLLMInt64(KV)*Positions);
   RequireWidth(V,length(K));
  end;
 end;

 function DeviceAttention(out aOutput:TPasLLMFloatDynamicArray):boolean;
 var Context:TPasLLMGPUContext;
     QueryMatrix,KeyMatrix,ValueMatrix,OutputMatrix:TPasLLMPackedMatrix;
     Raw,Input,Phases,Queries,Keys,Values,Attended,Partials:TPasLLMGPUBuffer;
     Prepare,Attend:TPasLLMGPUKernel;
     Projected,Tables:TPasLLMFloatDynamicArray;
     RawCount,RawWidth:TPasLLMInt64;
     OutputWidth,ScaleOffset,RowIndex:TPasLLMInt32;
     Resident:boolean;
 begin

  result:=false;
  if (not assigned(GPU)) or (fHeadWidth>512) or ((TPasLLMInt64(fHeads)+fKVHeads)>65535) then begin
   exit;
  end;
  Context:=GPU.GPUContext;
  RawWidth:=Width+(2*TPasLLMInt64(KV));
  RawCount:=RawWidth*Positions;
  if (RawCount>high(TPasLLMInt32)) or (RawCount>(high(TPasLLMSizeInt) div SizeOf(TPasLLMFloat))) or
     ((TPasLLMUInt64(max(RawCount,length(aInput)))*SizeOf(TPasLLMFloat))>Context.MaximumStorageBufferRange) or
     (TPasLLMUInt64(length(aLayer.Keys))>high(TPasLLMUInt32)) or
     ((TPasLLMUInt64(length(aLayer.Keys))*SizeOf(TPasLLMFloat))>Context.MaximumStorageBufferRange) then begin
   exit;
  end;

  // Once all four packed matrices are resident, the whole layer's attention needs a single submission.
  QueryMatrix:=fWeights.CachedMatrix(Prefix+'q_proj.weight');
  KeyMatrix:=fWeights.CachedMatrix(Prefix+'k_proj.weight');
  ValueMatrix:=fWeights.CachedMatrix(Prefix+'v_proj.weight');
  OutputMatrix:=fWeights.CachedMatrix(Prefix+'o_proj.weight');
  Resident:=assigned(QueryMatrix) and assigned(KeyMatrix) and assigned(ValueMatrix) and assigned(OutputMatrix);
  if Resident then begin
   Resident:=(QueryMatrix.Width=fWidth) and (QueryMatrix.Rows=Width) and
             (KeyMatrix.Width=fWidth) and (KeyMatrix.Rows=KV) and (ValueMatrix.Width=fWidth) and
             (ValueMatrix.Rows=KV) and (OutputMatrix.Width=Width) and (OutputMatrix.Rows=fWidth);
  end;

  if Resident then begin
   OutputWidth:=fWidth;
  end else begin
   ProjectInputs;
   SetLength(Projected,RawCount);
   for RowIndex:=0 to Positions-1 do begin
    Move(Q[RowIndex*Width],Projected[RowIndex*RawWidth],Width*SizeOf(TPasLLMFloat));
    Move(K[RowIndex*KV],Projected[(RowIndex*RawWidth)+Width],KV*SizeOf(TPasLLMFloat));
    Move(V[RowIndex*KV],Projected[((RowIndex*RawWidth)+Width)+KV],KV*SizeOf(TPasLLMFloat));
   end;
   OutputWidth:=Width;
  end;

  Context.Lock.Acquire;
  try

   // Resolve scratch space and both cache buffers before changing the current row.
   Tables:=aRotary;
   ScaleOffset:=0;
   if Positions>1 then begin
    ScaleOffset:=length(aRotary);
    SetLength(Tables,ScaleOffset+Positions);
    Move(aScales[0],Tables[ScaleOffset],Positions*SizeOf(TPasLLMFloat));
   end;
   Phases:=fWeights.UploadVector(Context,1,Tables,true);
   Queries:=fWeights.Scratch(Context,1,Width*Positions,true);
   if (not assigned(Phases)) or (not assigned(Queries)) or (not fWeights.TryPrepareReadback(Context,OutputWidth*Positions)) then begin
    exit;
   end;
   if Resident then begin
    Input:=fWeights.UploadVector(Context,0,aInput,true);
    Raw:=fWeights.Scratch(Context,0,RawCount,true);
    Attended:=fWeights.Scratch(Context,2,Width*Positions,true);
    if not assigned(Input) then begin
     exit;
    end;
   end else begin
    Raw:=fWeights.UploadVector(Context,0,Projected,true);
    Attended:=fWeights.VectorOutput;
   end;
   if (not assigned(Raw)) or (not assigned(Attended)) then begin
    exit;
   end;
   Keys:=fWeights.StateBuffer(Context,aLayer.Keys);
   Values:=fWeights.StateBuffer(Context,aLayer.Values);
   if (not assigned(Keys)) or (not assigned(Values)) then begin
    exit;
   end;

   Prepare:=Context.GetKernel('ministralrope',[],[]);
   Attend:=Context.GetKernel('attention',[],[]);
   Partials:=nil;
   if Positions=1 then begin
    Partials:=fWeights.AttentionTiles(Context,EndPosition,fHeadWidth,fHeads);
   end;
   GPU.BeginKernelBatch;
   try

    // Independent projections write consecutive regions before RoPE consumes all three.
    if Resident then begin
     if Positions=1 then begin
      QueryMatrix.RecordProjection(GPU,QueryMatrix.ProjectionKernel(Context),Input,Raw,0,false);
      KeyMatrix.RecordProjection(GPU,KeyMatrix.ProjectionKernel(Context),Input,Raw,Width,false);
      ValueMatrix.RecordProjection(GPU,ValueMatrix.ProjectionKernel(Context),Input,Raw,Width+KV);
     end else begin
      QueryMatrix.RecordRows(GPU,Input,Raw,Positions,0,RawWidth,false);
      KeyMatrix.RecordRows(GPU,Input,Raw,Positions,Width,RawWidth,false);
      ValueMatrix.RecordRows(GPU,Input,Raw,Positions,Width+KV,RawWidth);
     end;
    end;

    GPU.RecordKernel(Prepare,[Raw,Phases,Queries,Keys,Values],['heads','keyHeads','width','offset','interleaved','queryScale','scaleOffset'],
                     [fHeads,fKVHeads,fHeadWidth,aPosition*KV,ord(fWeights.GGUF),PPasLLMUInt32(@aScales[0])^,ScaleOffset],
                     (fHeadWidth+127) div 128,fHeads+fKVHeads,Positions);
    if assigned(Partials) then begin
     PasLLMRecordAttentionTiles(GPU,Queries,Keys,Values,Attended,Partials,EndPosition,fHeadWidth,fHeads,fKVHeads,0);
    end else begin
     GPU.RecordKernel(Attend,[Queries,Keys,Values,Attended],
                      ['headDim','queryHeads','keyValueHeads','position','maximumSequenceLength','causal','columns','qStride','kStride','vStride','yStride'],
                      [fHeadWidth,fHeads,fKVHeads,aPosition,EndPosition,1,Positions,Width,KV,KV,Width],fHeads,Positions,(fHeadWidth+255) div 256);
    end;
    if Resident then begin
     if Positions=1 then begin
      OutputMatrix.RecordProjection(GPU,OutputMatrix.ProjectionKernel(Context),Attended,fWeights.VectorOutput);
     end else begin
      OutputMatrix.RecordRows(GPU,Attended,fWeights.VectorOutput,Positions,0,fWidth);
     end;
    end;

   except
    GPU.EndKernelBatch(false);
    raise;
   end;
   GPU.EndKernelBatch(true);

   SetLength(aOutput,OutputWidth*Positions);
   Context.ReadBuffer(fWeights.VectorOutput,0,pointer(aOutput),length(aOutput)*SizeOf(TPasLLMFloat));
   if Resident then begin
    fWeights.CountResident((length(QueryMatrix.Tiles)+length(KeyMatrix.Tiles))+(length(ValueMatrix.Tiles)+length(OutputMatrix.Tiles)));
   end;

  finally
   Context.Lock.Release;
  end;

  if not Resident then begin
   aOutput:=ProjectRows(fWeights,Prefix+'o_proj.weight',aOutput,Width);
  end;
  result:=true;

 end;

begin

 Prefix:=aLayer.Prefix+'self_attn.';
 GPU:=fWeights.DeviceForLayer(Prefix);
 Width:=fHeads*fHeadWidth;
 KV:=fKVHeads*fHeadWidth;
 Positions:=length(aScales);
 EndPosition:=aPosition+Positions;
 Q:=nil;
 K:=nil;
 V:=nil;

 // Grow both caches in token units within the addressable row limit.
 MaxPositions:=min(TPasLLMInt64(high(TPasLLMInt32)),(high(TPasLLMSizeInt) div SizeOf(TPasLLMFloat)) div KV);
 if EndPosition>MaxPositions then begin
  raise ERangeError.Create('Ministral KV cache exceeds address space');
 end;
 Capacity:=min(length(aLayer.Keys),length(aLayer.Values)) div KV;
 if EndPosition>Capacity then begin
  Capacity:=min(MaxPositions,max(EndPosition,max(16,Capacity+(Capacity div 2))));
  if (not assigned(GPU)) or (aPosition=0) or
     (not fWeights.TryGrowKV(GPU,aLayer.Keys,aLayer.Values,Capacity*KV,aPosition*KV)) then begin
   fWeights.ReleaseState(aLayer.Keys,true);
   fWeights.ReleaseState(aLayer.Values,true);
   SetLength(aLayer.Keys,Capacity*KV);
   SetLength(aLayer.Values,Capacity*KV);
  end;
 end;

 if DeviceAttention(result) then begin
  exit;
 end;

 // Recover both histories before a host visit appends to the prefix.
 fWeights.ReleaseState(aLayer.Keys,true);
 fWeights.ReleaseState(aLayer.Values,true);
 ProjectInputs;
 Rotate(Q,aRotary,fHeadWidth,fHeads,fWeights.GGUF);
 Rotate(K,aRotary,fHeadWidth,fKVHeads,fWeights.GGUF);
 for Position:=0 to Positions-1 do begin
  for Column:=Position*Width to ((Position+1)*Width)-1 do begin
   Q[Column]:=Q[Column]*aScales[Position];
  end;
 end;

 // Store the block once and expose only the causal prefix to each individual query.
 Move(K[0],aLayer.Keys[aPosition*KV],length(K)*SizeOf(TPasLLMFloat));
 Move(V[0],aLayer.Values[aPosition*KV],length(V)*SizeOf(TPasLLMFloat));
 AttendedRows:=fWeights.HostAttention(Q,aLayer.Keys,aLayer.Values,Width,KV,fHeadWidth,aPosition);
 result:=ProjectRows(fWeights,Prefix+'o_proj.weight',AttendedRows,Width);

end;

procedure TPasLLMMinistralDecoder.ForwardRows(var aHidden:TPasLLMFloatDynamicArray;const aPositions,aRoPE:TPasLLMInt32);
var Index,Position,Start:TPasLLMInt32;
    Rotary,Scales,Branch:TPasLLMFloatDynamicArray;
    Angle:TPasLLMDouble;
    Layer:PPasLLMMinistralLayer;
begin

 // Rotary indices can differ from cache positions. YaRN temperature follows the physical prefix.
 SetLength(Rotary,aPositions*fHeadWidth);
 SetLength(Scales,aPositions);
 for Position:=0 to aPositions-1 do begin
  Scales[Position]:=1.0+(fTemperature*ln(1.0+((fLength+Position) div fOriginal)));
  Start:=Position*fHeadWidth;
  for Index:=0 to length(fFrequency)-1 do begin
   Angle:=(aRoPE+Position)*fFrequency[Index];
   Rotary[Start+(Index*2)]:=cos(Angle)*fAmplitude;
   Rotary[(Start+(Index*2))+1]:=sin(Angle)*fAmplitude;
  end;
 end;

 // Keys and values for a position are overwritten when retrying an incomplete layer pass.
 for Index:=0 to length(fLayers)-1 do begin
  Layer:=@fLayers[Index];
  if length(Layer^.AttentionNorm)=0 then begin
   Layer^.AttentionNorm:=fWeights.Read(Layer^.Prefix+'input_layernorm.weight');
  end;
  if length(Layer^.FFNNorm)=0 then begin
   Layer^.FFNNorm:=fWeights.Read(Layer^.Prefix+'post_attention_layernorm.weight');
  end;
  RequireWidth(Layer^.AttentionNorm,fWidth);
  RequireWidth(Layer^.FFNNorm,fWidth);

  Branch:=RMS(aHidden,Layer^.AttentionNorm,fEpsilon);
  Add(aHidden,Attention(Layer^,Branch,Rotary,Scales,fLength));
  Branch:=RMS(aHidden,Layer^.FFNNorm,fEpsilon);
  Add(aHidden,GatedMLP(fWeights,Layer^.Prefix+'mlp.',Branch,fWidth));
 end;

 if length(fNorm)=0 then begin
  fNorm:=fWeights.Read(Language+'norm.weight');
 end;
 RequireWidth(fNorm,fWidth);
 if Verifying then begin
  for Position:=0 to aPositions-1 do begin
   CaptureVerifyHidden(Position,copy(aHidden,Position*fWidth,fWidth));
  end;
 end;
 aHidden:=RMS(aHidden,fNorm,fEpsilon);
 inc(fLength,aPositions);

end;

procedure TPasLLMMinistralDecoder.Step(const aToken,aPosition:TPasLLMInt32;const aRoPE:TPasLLMLanguagePosition;
                                      const aEmbedding:TPasLLMFloatDynamicArray;out aHidden:TPasLLMFloatDynamicArray);
begin

 if (aPosition<>fLength) or (aPosition=high(TPasLLMInt32)) then begin
  raise EArgumentException.Create('Invalid Ministral decoder position');
 end;

 // A projected image cell replaces its placeholder's token embedding.
 if length(aEmbedding)>0 then begin
  RequireWidth(aEmbedding,fWidth);
  aHidden:=copy(aEmbedding);
 end else begin
  aHidden:=fWeights.Slice(Language+'embed_tokens.weight',TPasLLMInt64(aToken)*fWidth,fWidth);
 end;
 ForwardRows(aHidden,1,aRoPE[0]);

end;

procedure TPasLLMMinistralDecoder.StepBlock(const aTokens:array of TPasLLMInt32;const aPosition,aRoPE:TPasLLMInt32;
                                           out aRows:TPasLLMFloatDynamicArrayDynamicArray);
var First,Positions,Position,Vocabulary:TPasLLMInt32;
    Hidden,Row:TPasLLMFloatDynamicArray;

 // Streaming GPU layers consume individual tokens within their weight budget.
 function Ready:boolean;
 const Suffixes:array[0..6] of string=('self_attn.q_proj.weight','self_attn.k_proj.weight','self_attn.v_proj.weight',
                                      'self_attn.o_proj.weight','mlp.gate_proj.weight','mlp.up_proj.weight','mlp.down_proj.weight');
 var LayerIndex,Index,Rows:TPasLLMInt32;
     Prefix,Name:string;
     Dims:TPasLLMSafeTensorsShape;
 begin

  if fWeights.GGUF then begin
   for LayerIndex:=0 to length(fLayers)-1 do begin
    Prefix:=fLayers[LayerIndex].Prefix;
    if assigned(fWeights.DeviceForLayer(Prefix)) then begin
     for Index:=0 to length(Suffixes)-1 do begin
      Name:=Prefix+Suffixes[Index];
      if not assigned(fWeights.CachedMatrix(Name)) then begin
       Dims:=fWeights.Shape(Name);
       if (length(Dims)<>2) or (Dims[1]<1) or (Dims[1]>high(TPasLLMInt32)) or
          (not assigned(fWeights.CachedDenseMatrix(Name,Dims[1],Rows))) then begin
        result:=false;
        exit;
       end;
      end;
     end;
    end;
   end;
  end;
  result:=true;

 end;

 procedure SingleStep;
 var Rope:TPasLLMLanguagePosition;
     Axis:TPasLLMInt32;
 begin
  for Axis:=0 to length(Rope)-1 do begin
   Rope[Axis]:=aRoPE+First;
  end;
  Step(aTokens[First],aPosition+First,Rope,nil,aRows[First]);
  inc(First);
 end;

begin

 // Check the whole request before the first cache update.
 Positions:=length(aTokens);
 if (aPosition<>fLength) or (Positions<1) or (Positions>32) or (aPosition>(high(TPasLLMInt32)-Positions)) or
    (aRoPE>(high(TPasLLMInt32)-(Positions-1))) or
    ((TPasLLMInt64(Positions)*max(fWidth,fHeads*fHeadWidth))>min(TPasLLMInt64(high(TPasLLMInt32)),high(TPasLLMSizeInt) div sizeof(TPasLLMFloat))) then begin
  raise EArgumentException.Create('Invalid Ministral text block');
 end;
 Vocabulary:=TPasJSON.GetInt64(fConfig.Properties['vocab_size']);
 for Position:=0 to Positions-1 do begin
  if (aTokens[Position]<0) or (aTokens[Position]>=Vocabulary) then begin
   raise EArgumentException.Create('Invalid Ministral text token');
  end;
 end;

 SetLength(aRows,Positions);
 First:=0;
 try

  // The first scalar visit admits the packed matrices to the device cache.
  if (not Verifying) and (not Ready) then begin
   SingleStep;
   if (First<Positions) and (not Ready) then begin
    while First<Positions do begin
     SingleStep;
    end;
   end;
  end;
  dec(Positions,First);
  if (not Verifying) and (Positions<=1) then begin
   if Positions=1 then begin
    SingleStep;
   end;
   exit;
  end;

  // Share each layer's projections across the remaining text positions.
  SetLength(Hidden,Positions*fWidth);
  for Position:=0 to Positions-1 do begin
   Row:=fWeights.Slice(Language+'embed_tokens.weight',TPasLLMInt64(aTokens[First+Position])*fWidth,fWidth);
   RequireWidth(Row,fWidth);
   Move(Row[0],Hidden[Position*fWidth],fWidth*SizeOf(TPasLLMFloat));
  end;
  ForwardRows(Hidden,Positions,aRoPE+First);
  for Position:=0 to Positions-1 do begin
   aRows[First+Position]:=copy(Hidden,Position*fWidth,fWidth);
  end;

 except
  Reset;
  raise;
 end;

end;

procedure TPasLLMMinistralDecoder.VerifyRows(const aTokens:array of TPasLLMInt32;const aPosition,aRoPE:TPasLLMInt32;
                                            out aRows:TPasLLMFloatDynamicArrayDynamicArray);
begin
 StepBlock(aTokens,aPosition,aRoPE,aRows);
end;

function TPasLLMMinistralDecoder.OutputWeight:string;
begin
 if fWeights.Has('lm_head.weight') then begin
  result:='lm_head.weight';
 end else begin
  result:=Language+'embed_tokens.weight';
 end;
end;

function ImageAttention(const aQ,aK,aV:TPasLLMFloatDynamicArray;const aRows,aWidth,aHeads:TPasLLMInt32):TPasLLMFloatDynamicArray;
const TileRows=32;
var Scores:TPasLLMFloatDynamicArray;
    HeadWidth,Head,First,Count,Row,Column:TPasLLMInt32;
    Offset,Base:TPasLLMSizeInt;
    Scale,Maximum,Sum:TPasLLMFloat;
begin

 result:=nil;
 RequireWidth(aQ,TPasLLMInt64(aRows)*aWidth);
 RequireWidth(aK,length(aQ));
 RequireWidth(aV,length(aQ));
 HeadWidth:=aWidth div aHeads;
 Scale:=1.0/sqrt(HeadWidth);
 SetLength(result,length(aQ));
 SetLength(Scores,TPasLLMSizeInt(min(TileRows,aRows))*aRows);

 // Each patch attends to the entire image. Only the current tile's scores are materialized.
 for Head:=0 to aHeads-1 do begin
  First:=0;
  while First<aRows do begin
   Count:=min(TileRows,aRows-First);
   Offset:=(TPasLLMSizeInt(First)*aWidth)+(Head*HeadWidth);
   HTDemucsMultiply(Count,aRows,HeadWidth,@aQ[Offset],aWidth,@aK[Head*HeadWidth],aWidth,
                    @Scores[0],aRows,false,true);

   for Row:=0 to Count-1 do begin

    // Subtract the row maximum before exponentiating the attention scores.
    Base:=TPasLLMSizeInt(Row)*aRows;
    Maximum:=-MaxSingle;
    for Column:=0 to aRows-1 do begin
     Maximum:=max(Maximum,Scores[Base+Column]);
    end;

    Sum:=0.0;
    for Column:=0 to aRows-1 do begin
     Scores[Base+Column]:=exp((Scores[Base+Column]-Maximum)*Scale);
     Sum:=Sum+Scores[Base+Column];
    end;

    for Column:=0 to aRows-1 do begin
     Scores[Base+Column]:=Scores[Base+Column]/Sum;
    end;

   end;

   HTDemucsMultiply(Count,HeadWidth,aRows,@Scores[0],aRows,@aV[Head*HeadWidth],aWidth,
                    @result[Offset],aWidth,false,false);
   inc(First,Count);
  end;
 end;

end;

function PatchStates(const aWeights:TPasLLMLanguageWeights;const aImage:TPasLLMLanguageImage;
                     const aColumns,aRows,aPatch,aWidth:TPasLLMInt32;
                     const aMean,aStd:array of TPasLLMFloat):TPasLLMFloatDynamicArray;
const BatchSize=128;
var RGB:TPasLLMUInt8DynamicArray;
    Batch,Part:TPasLLMFloatDynamicArray;
    First,Count,Index,Channel,LocalY,LocalX,Pixels,Width,X,Y:TPasLLMInt32;
    Offset,At:TPasLLMSizeInt;
begin

 result:=nil;
 Width:=aPatch*aColumns;
 Pixels:=(aPatch*aPatch)*3;
 RGB:=PasLLMResizeRGB(aImage,Width,aRows*aPatch);
 SetLength(result,(TPasLLMSizeInt(aRows)*aColumns)*aWidth);

 First:=0;
 while First<(aColumns*aRows) do begin
  Count:=min(BatchSize,(aColumns*aRows)-First);
  SetLength(Batch,TPasLLMSizeInt(Count)*Pixels);
  At:=0;
  for Index:=0 to Count-1 do begin

   // Conv2D flattens channel, patch row and patch column within each projected row.
   X:=((First+Index) mod aColumns)*aPatch;
   Y:=((First+Index) div aColumns)*aPatch;
   for Channel:=0 to 2 do begin
    for LocalY:=0 to aPatch-1 do begin
     Offset:=((((TPasLLMSizeInt(Y+LocalY)*Width)+X)*3)+Channel);
     for LocalX:=0 to aPatch-1 do begin
      Batch[At]:=((RGB[Offset+(3*LocalX)]/255.0)-aMean[Channel])/aStd[Channel];
      inc(At);
     end;
    end;
   end;

  end;

  // Project the whole batch into its consecutive rows of the patch grid.
  Part:=aWeights.LinearRows(Vision+'patch_conv.weight',Batch,Pixels);
  RequireWidth(Part,TPasLLMInt64(Count)*aWidth);
  Move(Part[0],result[TPasLLMSizeInt(First)*aWidth],length(Part)*SizeOf(TPasLLMFloat));
  inc(First,Count);
 end;

end;

{ TPasLLMMinistralDecoder }

function TPasLLMMinistralDecoder.EncodeImage(const aImage:TPasLLMLanguageImage):TPasLLMLanguageImageTokens;
const DefaultMean:array[0..2] of TPasLLMFloat=(0.48145466,0.4578275,0.40821073);
      DefaultStd:array[0..2] of TPasLLMFloat=(0.26862954,0.26130258,0.27577711);
var Cfg,Processor,Size,Rope:TPasJSONItemObject;
    Mean,Std:array[0..2] of TPasLLMFloat;
    Means,Deviations:TPasJSONItemArray;
    H,Q,K,V,Branch,Rotary,Freq,PackedCells,Norm:TPasLLMFloatDynamicArray;
    Width,Heads,HeadWidth,Depth,Patch,Merge,Limit,Factor,Rows,Columns,PixelWidth,PixelHeight:TPasLLMInt32;
    Index,Pair,Layer,Cell,X,Y,LocalY,LocalX,At,Channel,Source:TPasLLMInt32;
    Ratio,Theta,Angle:TPasLLMDouble;
    Prefix:string;
begin

 result:=Default(TPasLLMLanguageImageTokens);
 Cfg:=fRootConfig.Properties['vision_config'] as TPasJSONItemObject;
 if not assigned(Cfg) then begin
  raise EArgumentException.Create('Ministral image input requires its Pixtral projector');
 end;
 if (min(aImage.Width,aImage.Height)<=0) or (length(aImage.RGB) mod 3<>0) or
    (TPasLLMInt64(aImage.Width)*aImage.Height<>(length(aImage.RGB) div 3)) then begin
  raise EArgumentException.Create('Ministral expects a complete RGB8 image');
 end;

 // Bound the longest edge, then round each side up to a complete merge cell.
 Width:=TPasJSON.GetInt64(Cfg.Properties['hidden_size']);
 Heads:=TPasJSON.GetInt64(Cfg.Properties['num_attention_heads']);
 Depth:=TPasJSON.GetInt64(Cfg.Properties['num_hidden_layers']);
 Patch:=TPasJSON.GetInt64(Cfg.Properties['patch_size']);
 Limit:=TPasJSON.GetInt64(Cfg.Properties['image_size']);
 Merge:=TPasJSON.GetInt64(fRootConfig.Properties['spatial_merge_size'],2);
 if (min(min(Width,Heads),min(Depth,Patch))<=0) or (min(Merge,Limit)<=0) or
    ((Width mod Heads)<>0) or ((TPasLLMInt64(Patch)*Merge)>high(TPasLLMInt32)) then begin
  raise ERangeError.Create('Invalid Ministral vision configuration');
 end;
 HeadWidth:=Width div Heads;
 if (HeadWidth mod 4)<>0 then begin
  raise ERangeError.Create('Pixtral axial RoPE requires a multiple of four channels per head');
 end;

 // Read per-channel normalization and the processor's maximum image size.
 Processor:=fRootConfig.Properties['processor_config'] as TPasJSONItemObject;
 if assigned(Processor) and assigned(Processor.Properties['image_processor']) then begin
  Processor:=Processor.Properties['image_processor'] as TPasJSONItemObject;
 end;
 Means:=nil;
 Deviations:=nil;
 if assigned(Processor) then begin
  Size:=Processor.Properties['size'] as TPasJSONItemObject;
  if assigned(Size) then begin
   Limit:=TPasJSON.GetInt64(Size.Properties['longest_edge'],Limit);
  end;
  Means:=Processor.Properties['image_mean'] as TPasJSONItemArray;
  Deviations:=Processor.Properties['image_std'] as TPasJSONItemArray;
 end;
 if (Limit<=0) or (assigned(Means) and (Means.Count<>3)) or (assigned(Deviations) and (Deviations.Count<>3)) then begin
  raise ERangeError.Create('Invalid Ministral vision processor configuration');
 end;
 for Channel:=0 to 2 do begin
  Mean[Channel]:=DefaultMean[Channel];
  Std[Channel]:=DefaultStd[Channel];
  if assigned(Means) then begin
   Mean[Channel]:=TPasJSON.GetNumber(Means.Items[Channel]);
  end;
  if assigned(Deviations) then begin
   Std[Channel]:=TPasJSON.GetNumber(Deviations.Items[Channel]);
  end;
  if Std[Channel]<=0 then begin
   raise ERangeError.Create('Invalid Ministral image normalization');
  end;
 end;

 // Resize once and convolve the non-overlapping patches into their initial states.
 Factor:=Patch*Merge;
 Ratio:=max(1.0,max(aImage.Width,aImage.Height)/Limit);
 PixelWidth:=max(1,floor(aImage.Width/Ratio));
 PixelHeight:=max(1,floor(aImage.Height/Ratio));
 Columns:=(((PixelWidth-1) div Factor)+1)*Merge;
 Rows:=(((PixelHeight-1) div Factor)+1)*Merge;
 if (TPasLLMInt64(Columns)*Rows>(high(TPasLLMInt32) div Width)) or
    (TPasLLMInt64(Patch)*Patch>(high(TPasLLMInt32) div 3)) then begin
  raise ERangeError.Create('Ministral image grid is too large');
 end;
 H:=PatchStates(fWeights,aImage,Columns,Rows,Patch,Width,Mean,Std);
 Norm:=fWeights.Read(Vision+'ln_pre.weight');
 RequireWidth(Norm,Width);
 H:=RMS(H,Norm,1.0e-5);

 // Axial RoPE allocates even frequencies to y and odd frequencies to x before the half rotation.
 Theta:=TPasJSON.GetNumber(Cfg.Properties['rope_theta'],10000);
 Rope:=Cfg.Properties['rope_parameters'] as TPasJSONItemObject;
 if assigned(Rope) then begin
  Theta:=TPasJSON.GetNumber(Rope.Properties['rope_theta'],Theta);
 end;
 SetLength(Freq,HeadWidth div 2);
 for Pair:=0 to length(Freq)-1 do begin
  Index:=(2*(Pair mod (HeadWidth div 4)))+(Pair div (HeadWidth div 4));
  Freq[Pair]:=power(Theta,(-2.0*Index)/HeadWidth);
 end;
 SetLength(Rotary,TPasLLMSizeInt(Rows*Columns)*HeadWidth);
 for Index:=0 to (Rows*Columns)-1 do begin
  for Pair:=0 to length(Freq)-1 do begin
   if Pair<(HeadWidth div 4) then begin
    Angle:=(Index div Columns)*Freq[Pair];
   end else begin
    Angle:=(Index mod Columns)*Freq[Pair];
   end;
   At:=(Index*HeadWidth)+(Pair*2);
   Rotary[At]:=cos(Angle);
   Rotary[At+1]:=sin(Angle);
  end;
 end;

 // Apply global image attention and the feed-forward residual at each vision layer.
 for Layer:=0 to Depth-1 do begin
  Prefix:=(Vision+'transformer.layers.'+IntToStr(Layer))+'.';
  Norm:=fWeights.Read(Prefix+'attention_norm.weight');
  RequireWidth(Norm,Width);
  Branch:=RMS(H,Norm,1.0e-5);

  Q:=fWeights.LinearRows(Prefix+'attention.q_proj.weight',Branch,Width);
  K:=fWeights.LinearRows(Prefix+'attention.k_proj.weight',Branch,Width);
  V:=fWeights.LinearRows(Prefix+'attention.v_proj.weight',Branch,Width);
  Rotate(Q,Rotary,HeadWidth,Heads,fWeights.GGUF);
  Rotate(K,Rotary,HeadWidth,Heads,fWeights.GGUF);
  Branch:=ImageAttention(Q,K,V,Rows*Columns,Width,Heads);
  Add(H,fWeights.LinearRows(Prefix+'attention.o_proj.weight',Branch,Width));

  Norm:=fWeights.Read(Prefix+'ffn_norm.weight');
  RequireWidth(Norm,Width);
  Branch:=RMS(H,Norm,1.0e-5);
  Add(H,GatedMLP(fWeights,Prefix+'feed_forward.',Branch,Width));
 end;

 // Unfold gathers the entire spatial cell of each channel before moving on to the next channel.
 Norm:=fWeights.Read(Projector+'norm.weight');
 RequireWidth(Norm,Width);
 Branch:=RMS(H,Norm,fEpsilon);
 SetLength(PackedCells,length(Branch));
 result.Width:=Columns div Merge;
 result.Height:=Rows div Merge;
 At:=0;
 for Cell:=0 to (result.Width*result.Height)-1 do begin
  X:=(Cell mod result.Width)*Merge;
  Y:=(Cell div result.Width)*Merge;
  for Channel:=0 to Width-1 do begin
   for LocalY:=0 to Merge-1 do begin
    Source:=((((Y+LocalY)*Columns)+X)*Width)+Channel;
    for LocalX:=0 to Merge-1 do begin
     PackedCells[At]:=Branch[Source+(LocalX*Width)];
     inc(At);
    end;
   end;
  end;
 end;

 // Reduce each patch group and project it into the language model's embedding space.
 Branch:=fWeights.LinearRows(Projector+'patch_merger.merging_layer.weight',PackedCells,(Merge*Merge)*Width);
 Branch:=fWeights.LinearRows(Projector+'linear_1.weight',Branch,Width);
 for Index:=0 to length(Branch)-1 do begin
  Branch[Index]:=PasLLMVisionGELU(Branch[Index]);
 end;

 result.Values:=fWeights.LinearRows(Projector+'linear_2.weight',Branch,fWidth);
 RequireWidth(result.Values,(TPasLLMInt64(result.Width)*result.Height)*fWidth);

end;

end.
