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
unit PasLLM.Arch.QwenFlash;
{$i PasLLM.inc}

interface

uses SysUtils,PasJSON,PasLLM.Types,PasLLM.SafeTensors,PasLLM.Arch.Language,PasLLM.Arch.QwenHybrid;

type TPasLLMQwenFlashPLE=record
      Prefix:string;
      Names:TPasLLMUTF8StringDynamicArray;
      RowEnds:TPasLLMSafeTensorsShape;
      Multipliers:TPasLLMSafeTensorsShape;
      VocabSizes:TPasLLMSafeTensorsShape;
      Offsets:TPasLLMSafeTensorsShape;
      EmbeddingWidth:TPasLLMInt32;
      Convolution:TPasLLMFloatDynamicArray;
      Scale:TPasLLMFloat;
     end;
     PPasLLMQwenFlashPLE=^TPasLLMQwenFlashPLE;

     TPasLLMQwenFlashLayer=record
      HF:string;
      GG:string;
      Indexed:boolean;
      Delta:TPasLLMQwenDeltaState;
      PLE:TPasLLMQwenFlashPLE;
      Keys:TPasLLMFloatDynamicArray;
      Values:TPasLLMFloatDynamicArray;
      BlockKeys:TPasLLMFloatDynamicArray;
      SumKey:TPasLLMFloatDynamicArray;
      BlockRoPE:TPasLLMFloatDynamicArray;
     end;
     PPasLLMQwenFlashLayer=^TPasLLMQwenFlashLayer;
     TPasLLMQwenFlashLayers=array of TPasLLMQwenFlashLayer;

     { TPasLLMQwenFlashDecoder }
     TPasLLMQwenFlashDecoder=class(TPasLLMLanguageDecoder)
      private
       fLayers:TPasLLMQwenFlashLayers;
       fPrefix:string;
       fPosition:TPasLLMInt32;
       fWidth:TPasLLMInt32;
       fStreams:TPasLLMInt32;
       fRank:TPasLLMInt32;
       fHeads:TPasLLMInt32;
       fKVHeads:TPasLLMInt32;
       fHeadWidth:TPasLLMInt32;
       fIndexHeads:TPasLLMInt32;
       fIndexWidth:TPasLLMInt32;
       fRatio:TPasLLMInt32;
       fBudget:TPasLLMInt32;
       fRotated:TPasLLMInt32;
       fSections:TPasLLMLanguagePosition;
       fFrequency:TPasLLMFloatDynamicArray;
       fEpsilon:TPasLLMFloat;
       fNormTop:boolean;
       fExperts:TPasLLMInt32;
       fTop:TPasLLMInt32;
       fVocab:TPasLLMInt32;
       fEOS:TPasLLMInt32;
       fOrders:TPasLLMInt32;
       fHashHeads:TPasLLMInt32;
       fLexKernel:TPasLLMInt32;
       fHistory:TPasLLMInt32DynamicArray;
       fHistoryCount:TPasLLMInt32;
       fDeltaKeyHeads:TPasLLMInt32;
       fDeltaValueHeads:TPasLLMInt32;
       fDeltaKeyWidth:TPasLLMInt32;
       fDeltaValueWidth:TPasLLMInt32;
       fDeltaKernel:TPasLLMInt32;
       fSigmoidGate:boolean;
       function Name(const aHF,aGG:string):string;
       function IntegerSetting(const aKey:string;const aDefault:TPasLLMInt32):TPasLLMInt32;
       function Rotations(const aPosition:TPasLLMLanguagePosition):TPasLLMFloatDynamicArray;
       procedure Norm(var aData:TPasLLMFloatDynamicArray;const aName:string;const aGroup:TPasLLMInt32);
       function TryDeviceMix(const aNormal:TPasLLMFloatDynamicArray;const aGG:string;const aOutput:boolean;
                             out aMixed,aGates:TPasLLMFloatDynamicArray):boolean;
       function Mix(const aInput:TPasLLMFloatDynamicArray;const aHF,aGG:string;const aOutput:boolean;
                    out aGates:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
       function Attend(const aInput,aRotary:TPasLLMFloatDynamicArray;const aLayer:PPasLLMQwenFlashLayer):TPasLLMFloatDynamicArray;
       procedure InitPLE(const aLayer:PPasLLMQwenFlashLayer);
       procedure Lexical(var aHidden:TPasLLMFloatDynamicArray;const aToken:TPasLLMInt32;const aLayer:PPasLLMQwenFlashLayer);
      public
       constructor Create(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject); override;
       destructor Destroy; override;
       procedure Reset; override;
       procedure Step(const aToken,aPosition:TPasLLMInt32;const aRoPE:TPasLLMLanguagePosition;
                      const aEmbedding:TPasLLMFloatDynamicArray;out aHidden:TPasLLMFloatDynamicArray); override;
       function EncodeImage(const aImage:TPasLLMLanguageImage):TPasLLMLanguageImageTokens; override;
     end;

implementation

uses Math,PasLLM.Backend.GPU,PasLLM.Arch.QwenHybrid.Vision;

function CheckedSize(const aCount:TPasLLMInt64):TPasLLMSizeInt;
begin
 if (aCount<0) or (aCount>(High(TPasLLMSizeInt) div SizeOf(TPasLLMFloat))) then begin
  raise ERangeError.Create('Flash-Next tensor exceeds addressable memory');
 end;
 result:=aCount;
end;

procedure Grow(var aData:TPasLLMFloatDynamicArray;const aCount:TPasLLMInt64);
var Count:TPasLLMSizeInt;
begin
 Count:=CheckedSize(aCount);
 if length(aData)<Count then begin
  if (length(aData)>0) and (length(aData)<=(High(TPasLLMSizeInt) div (2*SizeOf(TPasLLMFloat)))) then begin
   Count:=max(Count,length(aData)*2);
  end;
  SetLength(aData,Count);
 end;
end;

function Logistic(const aValue:TPasLLMFloat):TPasLLMFloat;
var Exponent:TPasLLMFloat;
begin
 if aValue>=0.0 then begin
  result:=1.0/(1.0+exp(-aValue));
 end else begin
  Exponent:=exp(aValue);
  result:=Exponent/(1.0+Exponent);
 end;
end;

procedure RequireSize(const aData:TPasLLMFloatDynamicArray;const aCount:TPasLLMInt64;const aName:string);
begin
 if length(aData)<>aCount then begin
  raise EArgumentException.Create('Incompatible Flash-Next dimensions for '+aName);
 end;
end;

function Dot(const aLeft,aRight:TPasLLMFloatDynamicArray;const aFirst,aSecond:TPasLLMSizeInt;const aCount:TPasLLMInt32):TPasLLMFloat;
var Column:TPasLLMInt32;
begin
 result:=0.0;
 for Column:=0 to aCount-1 do begin
  result:=result+(aLeft[aFirst+Column]*aRight[aSecond+Column]);
 end;
end;

{ TPasLLMQwenFlashDecoder }

constructor TPasLLMQwenFlashDecoder.Create(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject);
var Layers,Index,LayerIndex,KV:TPasLLMInt32;
    LayerTypes,PLELayers,Sections:TPasJSONItemArray;
    Rope:TPasJSONItemObject;
    Layer:PPasLLMQwenFlashLayer;
    Base:TPasLLMDouble;
    GateType,LayerType:string;
begin

 inherited Create(aWeights,aConfig);

 // Text-only exports drop the multimodal parent from the embedding and decoder tensor names.
 fPrefix:='model.language_model.';
 if (not fWeights.GGUF) and (not fWeights.Has(fPrefix+'embed_tokens.weight')) then begin
  fPrefix:='model.';
 end;

 // Every block projects from a learned mixture of these parallel residual streams.
 fWidth:=IntegerSetting('hidden_size',2560);
 fVocab:=IntegerSetting('vocab_size',248320);
 fStreams:=IntegerSetting('hc_count',4);
 fRank:=IntegerSetting('hc_lowrank',320);
 fHeads:=IntegerSetting('num_attention_heads',24);
 fKVHeads:=IntegerSetting('num_key_value_heads',2);
 fHeadWidth:=IntegerSetting('head_dim',256);
 fIndexHeads:=IntegerSetting('indexer_n_heads',4);
 fIndexWidth:=IntegerSetting('indexer_head_dim',128);
 fRatio:=IntegerSetting('indexer_compress_ratio',4);
 fBudget:=IntegerSetting('indexer_budget',2048);
 if TPasJSON.GetString(fRootConfig.Properties['model_type'])='qwen4' then begin
  fExperts:=0;
  fTop:=0;
 end else begin
  fTop:=IntegerSetting('num_experts_per_tok',10);
  fExperts:=IntegerSetting('num_experts',512);
 end;
 fNormTop:=TPasJSON.GetBoolean(fConfig.Properties['norm_topk_prob'],true);
 fEpsilon:=TPasJSON.GetNumber(fConfig.Properties['rms_norm_eps'],1e-6);

 // Hash padding uses the primary end-of-segment token from the model.
 fOrders:=IntegerSetting('ngram_size',3);
 fHashHeads:=IntegerSetting('heads_per_ngram',8);
 fLexKernel:=IntegerSetting('ple_conv_kernel_size',4);
 if fConfig.Properties['eos_token_id'] is TPasJSONItemArray then begin
  fEOS:=TPasJSON.GetInt64((fConfig.Properties['eos_token_id'] as TPasJSONItemArray).Items[0],248044);
 end else begin
  fEOS:=TPasJSON.GetInt64(fConfig.Properties['eos_token_id'],248044);
 end;
 fEOS:=TPasJSON.GetInt64(fConfig.Properties['qwen4exp.ple.eos_token_id'],fEOS);

 // Linear-attention blocks share the recurrent operator with the dense Qwen hybrid decoder.
 fDeltaKeyHeads:=IntegerSetting('linear_num_key_heads',16);
 fDeltaValueHeads:=IntegerSetting('linear_num_value_heads',48);
 fDeltaKeyWidth:=IntegerSetting('linear_key_head_dim',128);
 fDeltaValueWidth:=IntegerSetting('linear_value_head_dim',128);
 fDeltaKernel:=IntegerSetting('linear_conv_kernel_dim',4);
 GateType:=TPasJSON.GetString(fConfig.Properties['output_gate_type'],
                              TPasJSON.GetString(fConfig.Properties['hidden_act'],'silu'));
 if (GateType<>'sigmoid') and (GateType<>'silu') then begin
  raise EArgumentException.Create('Unsupported Flash-Next output gate '+GateType);
 end;
 fSigmoidGate:=GateType='sigmoid';

 // These products also form offsets in projections whose dimensions are represented by Int32.
 if ((TPasLLMInt64(fStreams)*fWidth)>High(TPasLLMInt32)) or
    ((TPasLLMInt64(fHeads)*fHeadWidth)>(High(TPasLLMInt32) div 2)) or
    (((TPasLLMInt64(fIndexHeads)+1)*fIndexWidth)>High(TPasLLMInt32)) or
    ((TPasLLMInt64(fOrders-1)*fHashHeads)>High(TPasLLMInt32)) or
    ((TPasLLMInt64(fLexKernel-1)*fOrders)>=High(TPasLLMInt32)) or
    ((TPasLLMInt64(fRank)+fStreams)>High(TPasLLMInt32)) or
    ((TPasLLMInt64(fBudget)+(fRatio-1))>High(TPasLLMInt32)) then begin
  raise ERangeError.Create('Flash-Next dimensions exceed the supported index range');
 end;
 CheckedSize(TPasLLMInt64(fStreams)*fWidth);
 CheckedSize((TPasLLMInt64(fHeads)*fHeadWidth)*2);
 CheckedSize((TPasLLMInt64(fIndexHeads)+1)*fIndexWidth);
 CheckedSize(TPasLLMInt64(fRank)+fStreams);
 CheckedSize(TPasLLMInt64(fOrders-1)*fHashHeads);

 // Attention and indexer rotate the same leading coordinates at the same multimodal positions.
 KV:=IntegerSetting('indexer_kv_heads',1);
 if (KV<>1) or ((fHeads mod fKVHeads)<>0) or (fTop>fExperts) or (fBudget<fRatio) or (fOrders<2) or (fEpsilon<=0.0) then begin
  raise EArgumentException.Create('Incompatible Flash-Next attention, n-gram or routing configuration');
 end;
 Rope:=fConfig.Properties['rope_parameters'] as TPasJSONItemObject;
 if not assigned(Rope) then begin
  Rope:=fConfig;
 end;
 Base:=TPasJSON.GetNumber(Rope.Properties['rope_theta'],10000000.0);
 fRotated:=trunc(fHeadWidth*TPasJSON.GetNumber(Rope.Properties['partial_rotary_factor'],0.25));
 if (Base<=0.0) or (fRotated<2) or (odd(fRotated)) or (fRotated>min(fHeadWidth,fIndexWidth)) then begin
  raise EArgumentException.Create('Incompatible Flash-Next rotary embedding');
 end;

 // Prepare the frequencies once. Each token supplies its own time, height and width positions.
 Sections:=Rope.Properties['mrope_section'] as TPasJSONItemArray;
 for Index:=0 to 2 do begin
  if assigned(Sections) and (Sections.Count>=3) then begin
   fSections[Index]:=TPasJSON.GetInt64(Sections.Items[Index]);
   if (fSections[Index]<0) or (fSections[Index]>(fRotated div 2)) then begin
    raise EArgumentException.Create('Invalid Flash-Next multimodal rotary section');
   end;
  end else begin
   fSections[Index]:=((fRotated div 2)+(2-Index)) div 3;
  end;
 end;
 SetLength(fFrequency,fRotated div 2);
 for Index:=0 to length(fFrequency)-1 do begin
  fFrequency[Index]:=Power(Base,(-2.0*Index)/fRotated);
 end;

 // The trunk alternates recurrent GDN layers with causal indexed attention.
 Layers:=IntegerSetting('num_hidden_layers',48);
 SetLength(fLayers,Layers);
 LayerTypes:=fConfig.Properties['layer_types'] as TPasJSONItemArray;
 if assigned(LayerTypes) and (LayerTypes.Count<Layers) then begin
  raise EArgumentException.Create('Incomplete Flash-Next layer types');
 end;
 for Index:=0 to Layers-1 do begin
  Layer:=@fLayers[Index];
  Layer^.HF:=fPrefix+'layers.'+IntToStr(Index)+'.';
  Layer^.GG:='blk.'+IntToStr(Index)+'.';
  if assigned(LayerTypes) then begin
   LayerType:=TPasJSON.GetString(LayerTypes.Items[Index]);
   if LayerType='linear_attention' then begin
    Layer^.Indexed:=false;
   end else if (LayerType='full_attention') or (LayerType='indexed_attention') then begin
    Layer^.Indexed:=true;
   end else begin
    raise EArgumentException.Create('Unknown Flash-Next decoder layer type');
   end;
  end else begin
   Layer^.Indexed:=((Index+1) mod IntegerSetting('full_attention_interval',4))=0;
  end;
 end;

 // The published list uses one-based PLE layer numbers.
 PLELayers:=fConfig.Properties['ple_layer_ids'] as TPasJSONItemArray;
 if assigned(PLELayers) then begin
  for Index:=0 to PLELayers.Count-1 do begin
   LayerIndex:=TPasJSON.GetInt64(PLELayers.Items[Index])-1;
   if (LayerIndex<0) or (LayerIndex>=Layers) then begin
    raise EArgumentException.Create('Invalid Flash-Next PLE layer');
   end;
   InitPLE(@fLayers[LayerIndex]);
  end;
 end;

 SetLength(fHistory,fOrders-1);

end;

destructor TPasLLMQwenFlashDecoder.Destroy;
begin
 Reset;
 inherited Destroy;
end;

function TPasLLMQwenFlashDecoder.Name(const aHF,aGG:string):string;
begin
 if fWeights.GGUF then begin
  result:=aGG;
 end else begin
  result:=aHF;
 end;
end;

function TPasLLMQwenFlashDecoder.IntegerSetting(const aKey:string;const aDefault:TPasLLMInt32):TPasLLMInt32;
var Value:TPasLLMInt64;
begin
 Value:=TPasJSON.GetInt64(fConfig.Properties[aKey],aDefault);
 if (Value<1) or (Value>High(TPasLLMInt32)) then begin
  raise EArgumentException.Create('Invalid Flash-Next setting '+aKey);
 end;
 result:=Value;
end;

procedure TPasLLMQwenFlashDecoder.Norm(var aData:TPasLLMFloatDynamicArray;const aName:string;const aGroup:TPasLLMInt32);
var Weight:TPasLLMFloatDynamicArray;
    Offset,Column,WeightOffset:TPasLLMInt32;
    Factor,Base:TPasLLMFloat;
    Target:PPasLLMFloat;
begin

 Weight:=fWeights.Read(aName);
 if ((length(aData) mod aGroup)<>0) or ((length(Weight)<>aGroup) and (length(Weight)<>length(aData))) then begin
  raise EArgumentException.Create('Incompatible Flash-Next norm '+aName);
 end;
 Base:=ord(not fWeights.GGUF);
 Offset:=0;
 while Offset<length(aData) do begin
  Factor:=1.0/sqrt((Dot(aData,aData,Offset,Offset,aGroup)/aGroup)+fEpsilon);
  WeightOffset:=Offset mod length(Weight);
  for Column:=0 to aGroup-1 do begin
   Target:=@aData[Offset+Column];
   Target^:=(Target^*Factor)*(Base+Weight[WeightOffset+Column]);
  end;
  inc(Offset,aGroup);
 end;

end;

function TPasLLMQwenFlashDecoder.Rotations(const aPosition:TPasLLMLanguagePosition):TPasLLMFloatDynamicArray;
var Index,Axis:TPasLLMInt32;
    Angle:TPasLLMFloat;
begin
 result:=nil;
 SetLength(result,fRotated);
 for Index:=0 to length(fFrequency)-1 do begin
  Axis:=Index mod 3;
  if (Axis<>0) and (Index>=(3*fSections[Axis])) then begin
   Axis:=0;
  end;
  Angle:=aPosition[Axis]*fFrequency[Index];
  result[Index]:=cos(Angle);
  result[Index+length(fFrequency)]:=sin(Angle);
 end;
end;

procedure Rotate(var aData:TPasLLMFloatDynamicArray;const aRotary:TPasLLMFloatDynamicArray;const aHeadWidth:TPasLLMInt32);
var Offset,Index,Half:TPasLLMInt32;
    Left,Right:PPasLLMFloat;
    First,Second:TPasLLMFloat;
begin
 Half:=length(aRotary) div 2;
 Offset:=0;
 while Offset<length(aData) do begin
  for Index:=0 to Half-1 do begin
   Left:=@aData[Offset+Index];
   Right:=@aData[(Offset+Index)+Half];
   First:=Left^;
   Second:=Right^;
   Left^:=(First*aRotary[Index])-(Second*aRotary[Index+Half]);
   Right^:=(Second*aRotary[Index])+(First*aRotary[Index+Half]);
  end;
  inc(Offset,aHeadWidth);
 end;
end;

procedure TPasLLMQwenFlashDecoder.InitPLE(const aLayer:PPasLLMQwenFlashLayer);
var PLE:PPasLLMQwenFlashPLE;
    Index,Parts,Heads:TPasLLMInt32;
    Rows:TPasLLMInt64;
    Shape:TPasLLMSafeTensorsShape;
    Table,ScaleName:string;
    Scale:TPasLLMFloatDynamicArray;

 function Constants(const aHF,aGG:string;const aCount:TPasLLMInt32):TPasLLMSafeTensorsShape;
 var ArrayValue:TPasJSONItemArray;
     Item:TPasLLMInt32;
 begin
  if fWeights.GGUF then begin
   ArrayValue:=fConfig.Properties['qwen4exp.ple.'+aGG] as TPasJSONItemArray;
   if (not assigned(ArrayValue)) or (ArrayValue.Count<>aCount) then begin
    raise EArgumentException.Create('Missing Flash-Next n-gram metadata '+aGG);
   end;
   result:=nil;
   SetLength(result,aCount);
   for Item:=0 to aCount-1 do begin
    result[Item]:=TPasJSON.GetInt64(ArrayValue.Items[Item]);
   end;
  end else begin
   result:=fWeights.ReadInt64(PLE^.Prefix+'ple_embedding.'+aHF);
   if length(result)<>aCount then begin
    raise EArgumentException.Create('Incompatible Flash-Next n-gram constants '+aHF);
   end;
  end;
 end;

begin

 PLE:=@aLayer^.PLE;
 PLE^.Prefix:=aLayer^.HF+'ple.';
 Heads:=(fOrders-1)*fHashHeads;
 PLE^.Multipliers:=Constants('layer_multipliers','layer_multipliers',fOrders);
 PLE^.VocabSizes:=Constants('ngram_heads_vocab_sizes','head_vocab_sizes',Heads);
 PLE^.Offsets:=Constants('ngram_heads_offsets','head_offsets',Heads);

 // HF stores consecutive global rows across numbered shards. GGUF stores their concatenation.
 Table:=Name(PLE^.Prefix+'ple_embedding.ngram_embedding','per_layer_token_embd');
 if fWeights.Has(Table+'.weight') then begin
  Parts:=1;
  SetLength(PLE^.Names,1);
  PLE^.Names[0]:=Table+'.weight';
 end else begin
  Parts:=IntegerSetting('split_ngram_parts',128);
  SetLength(PLE^.Names,Parts);
  for Index:=0 to Parts-1 do begin
   PLE^.Names[Index]:=Table+'.shard_'+IntToStr(Index)+'.weight';
  end;
 end;

 // Resolve logical rows without expanding a complete embedding shard.
 SetLength(PLE^.RowEnds,Parts);
 Rows:=0;
 for Index:=0 to Parts-1 do begin
  Shape:=fWeights.Shape(PLE^.Names[Index]);
  if (length(Shape)<>2) or (Shape[0]<1) or (Shape[1]<1) or (Shape[1]>(High(TPasLLMInt32) div Heads)) or
     ((Index>0) and (Shape[1]<>PLE^.EmbeddingWidth)) or (Shape[0]>(High(TPasLLMInt64)-Rows)) then begin
   raise EArgumentException.Create('Invalid Flash-Next n-gram shard '+PLE^.Names[Index]);
  end;
  PLE^.EmbeddingWidth:=Shape[1];
  inc(Rows,Shape[0]);
  PLE^.RowEnds[Index]:=Rows;
 end;

 // Each hash head owns a contiguous interval in the global table.
 for Index:=0 to Heads-1 do begin
  if (PLE^.VocabSizes[Index]<1) or (PLE^.Offsets[Index]<0) or (PLE^.Offsets[Index]>(Rows-PLE^.VocabSizes[Index])) then begin
   raise EArgumentException.Create('Flash-Next n-gram head exceeds embedding table');
  end;
 end;

 // FP8 embedding shards share one scalar activation-independent weight scale.
 PLE^.Scale:=1.0;
 ScaleName:=Name(Table+'.weight_scale',Table+'.scale');
 if fWeights.Has(ScaleName) then begin
  Scale:=fWeights.Read(ScaleName);
  RequireSize(Scale,1,ScaleName);
  PLE^.Scale:=Scale[0];
 end;

end;

procedure TPasLLMQwenFlashDecoder.Lexical(var aHidden:TPasLLMFloatDynamicArray;const aToken:TPasLLMInt32;
                                          const aLayer:PPasLLMQwenFlashLayer);
var PLE:PPasLLMQwenFlashPLE;
    Order,Head,Index,Token,Shard,Width,Stream,Column,Tap,Span,Delay:TPasLLMInt32;
    Source:TPasLLMSizeInt;
    Mixed:TPasLLMUInt64;
    Row,Start:TPasLLMInt64;
    Embedding,Part,Key,Query,Value,LexicalValue,Normalized,Filter:TPasLLMFloatDynamicArray;
    Factor,Sum:TPasLLMFloat;
    Target:PPasLLMFloat;
begin

 PLE:=@aLayer^.PLE;
 Width:=fStreams*fWidth;
 SetLength(Embedding,CheckedSize(TPasLLMInt64(length(PLE^.Offsets))*PLE^.EmbeddingWidth));
 Mixed:=TPasLLMUInt64(aToken)*TPasLLMUInt64(PLE^.Multipliers[0]);
 for Order:=1 to fOrders-1 do begin

  // Missing history and tokens on the far side of an EOS use the primary EOS id.
  if Order<=fHistoryCount then begin
   Token:=fHistory[Order-1];
  end else begin
   Token:=fEOS;
  end;
  Mixed:=Mixed xor (TPasLLMUInt64(Token)*TPasLLMUInt64(PLE^.Multipliers[Order]));
  for Head:=0 to fHashHeads-1 do begin
   Index:=((Order-1)*fHashHeads)+Head;
   Row:=TPasLLMInt64(Mixed) mod PLE^.VocabSizes[Index];
   if Row<0 then begin
    inc(Row,PLE^.VocabSizes[Index]);
   end;
   inc(Row,PLE^.Offsets[Index]);
   Start:=0;
   Shard:=0;
   while Row>=PLE^.RowEnds[Shard] do begin
    Start:=PLE^.RowEnds[Shard];
    inc(Shard);
   end;
   Part:=fWeights.Slice(PLE^.Names[Shard],(Row-Start)*PLE^.EmbeddingWidth,PLE^.EmbeddingWidth);
   RequireSize(Part,PLE^.EmbeddingWidth,PLE^.Names[Shard]);
   Move(Part[0],Embedding[Index*PLE^.EmbeddingWidth],length(Part)*SizeOf(TPasLLMFloat));
  end;

 end;
 if PLE^.Scale<>1.0 then begin
  for Index:=0 to length(Embedding)-1 do begin
   Target:=@Embedding[Index];
   Target^:=Target^*PLE^.Scale;
  end;
 end;

 // Project the shared value once and normalize the key and query within each residual stream.
 Key:=fWeights.Linear(Name(PLE^.Prefix+'key_proj.weight',aLayer^.GG+'ple_key.weight'),Embedding);
 Value:=fWeights.Linear(Name(PLE^.Prefix+'value_proj.weight',aLayer^.GG+'ple_value.weight'),Embedding);
 RequireSize(Key,Width,'ple.key_proj');
 RequireSize(Value,fWidth,'ple.value_proj');
 Norm(Key,Name(PLE^.Prefix+'norm_key.weight',aLayer^.GG+'ple_norm_key.weight'),fWidth);
 Query:=copy(aHidden);
 Norm(Query,Name(PLE^.Prefix+'norm_query.weight',aLayer^.GG+'ple_norm_query.weight'),fWidth);

 // One signed-square-root dot-product gate per residual stream controls the shared value.
 SetLength(LexicalValue,Width);
 for Stream:=0 to fStreams-1 do begin
  Index:=Stream*fWidth;
  Factor:=Dot(Key,Query,Index,Index,fWidth)/sqrt(fWidth);
  if Factor<>0.0 then begin
   Factor:=Sign(Factor)*sqrt(max(abs(Factor),TPasLLMFloat(1e-6)));
  end;
  Factor:=Logistic(Factor);
  for Column:=0 to fWidth-1 do begin
   LexicalValue[Index+Column]:=Factor*Value[Column];
  end;
 end;
 Normalized:=copy(LexicalValue);
 Norm(Normalized,Name(PLE^.Prefix+'norm_conv.weight',aLayer^.GG+'ple_norm_conv.weight'),fWidth);

 // The causal depthwise convolution samples history at the n-gram order as its dilation.
 Span:=((fLexKernel-1)*fOrders)+1;
 if length(PLE^.Convolution)=0 then begin
  SetLength(PLE^.Convolution,CheckedSize(TPasLLMInt64(Span)*Width));
 end;
 Move(Normalized[0],PLE^.Convolution[TPasLLMSizeInt(fPosition mod Span)*Width],TPasLLMSizeInt(Width)*SizeOf(TPasLLMFloat));

 // Earlier samples fall outside the causal convolution at the start of a session.
 Filter:=fWeights.Read(Name(PLE^.Prefix+'conv1d.weight',aLayer^.GG+'ple_conv1d.weight'));
 RequireSize(Filter,TPasLLMInt64(Width)*fLexKernel,'ple.conv1d');
 for Column:=0 to Width-1 do begin
  Sum:=0.0;
  for Tap:=0 to fLexKernel-1 do begin
   Delay:=((fLexKernel-1)-Tap)*fOrders;
   if fPosition>=Delay then begin
    Source:=(TPasLLMSizeInt((fPosition-Delay) mod Span)*Width)+Column;
    Sum:=Sum+(PLE^.Convolution[Source]*Filter[(TPasLLMSizeInt(Column)*fLexKernel)+Tap]);
   end;
  end;
  Target:=@aHidden[Column];
  Target^:=Target^+(LexicalValue[Column]+(Sum*Logistic(Sum)));
 end;

end;

// Keep both projections and their nonlinearities in one device submission.
function TPasLLMQwenFlashDecoder.TryDeviceMix(const aNormal:TPasLLMFloatDynamicArray;const aGG:string;const aOutput:boolean;
                                              out aMixed,aGates:TPasLLMFloatDynamicArray):boolean;
var GPU:TPasLLMBackendGPU;
    Context:TPasLLMGPUContext;
    Down,Up:TPasLLMPackedMatrix;
    Raw,Low,Projected,Normal:TPasLLMGPUBuffer;
    Prepare,Combine:TPasLLMGPUKernel;
    GateCount,Count:TPasLLMInt32;
begin

 result:=false;
 GPU:=fWeights.DeviceForLayer(aGG);
 if not assigned(GPU) then begin
  exit;
 end;

 if aOutput then begin
  Down:=fWeights.CachedMatrix(aGG+'down.weight');
  GateCount:=0;
 end else begin
  Down:=fWeights.CachedMatrix(aGG+'down_inject.weight');
  GateCount:=fStreams;
 end;
 Up:=fWeights.CachedMatrix(aGG+'up.weight');
 if (not assigned(Down)) or (not assigned(Up)) or Down.PermutedHeads or Up.PermutedHeads or
    (Down.Rows<>(TPasLLMInt64(fRank)+GateCount)) or (Down.Width<>length(aNormal)) or
    (Up.Rows<>length(aNormal)) or (Up.Width<>fRank) or ((TPasLLMInt64(fWidth)+GateCount)>high(TPasLLMInt32)) then begin
  exit;
 end;

 Count:=fWidth+GateCount;
 Context:=GPU.GPUContext;
 if ((1+((max(fRank,Count)-1) div 128))>65535) or
    ((TPasLLMUInt64(max(max(Down.Rows,Up.Rows),Count))*sizeof(TPasLLMFloat))>
     min(TPasLLMUInt64(high(TPasLLMSizeInt)),Context.MaximumStorageBufferRange)) then begin
  exit;
 end;

 Context.Lock.Acquire;
 try

  // A bounded or full cache can continue with the ordinary projections and host intermediates.
  Raw:=fWeights.Scratch(Context,0,Down.Rows,true);
  Low:=fWeights.Scratch(Context,1,fRank,true);
  Projected:=fWeights.Scratch(Context,2,Up.Rows,true);
  if (not assigned(Raw)) or (not assigned(Low)) or (not assigned(Projected)) or
     (not fWeights.TryPrepareReadback(Context,Count)) then begin
   exit;
  end;
  Normal:=fWeights.UploadVector(Context,0,aNormal,true);
  if not assigned(Normal) then begin
   exit;
  end;

  Prepare:=Context.GetKernel('qwenmix',['prepareRank'],[1]);
  Combine:=Context.GetKernel('qwenmix',[],[]);
  GPU.BeginKernelBatch;
  try
   Down.RecordProjection(GPU,Down.ProjectionKernel(Context),Normal,Raw);
   GPU.RecordKernel(Prepare,[Normal,Raw,Raw,Low],['width','streams','rank','gates'],
                    [fWidth,fStreams,fRank,GateCount],1+((fRank-1) div 128));
   Up.RecordProjection(GPU,Up.ProjectionKernel(Context),Low,Projected);
   GPU.RecordKernel(Combine,[Normal,Raw,Projected,fWeights.VectorOutput],['width','streams','rank','gates'],
                    [fWidth,fStreams,fRank,GateCount],1+((Count-1) div 128));
  except
   GPU.EndKernelBatch(false);
   raise;
  end;
  GPU.EndKernelBatch(true);

  // Return the mixed features and the branch gates together.
  SetLength(aMixed,Count);
  Context.ReadBuffer(fWeights.VectorOutput,0,pointer(aMixed),TPasLLMSizeInt(Count)*sizeof(TPasLLMFloat));
  aGates:=copy(aMixed,fWidth,GateCount);
  SetLength(aMixed,fWidth);
  fWeights.CountResident(length(Down.Tiles)+length(Up.Tiles));
  result:=true;

 finally
  Context.Lock.Release;
 end;

end;

function TPasLLMQwenFlashDecoder.Mix(const aInput:TPasLLMFloatDynamicArray;const aHF,aGG:string;const aOutput:boolean;
                                    out aGates:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var Normal,Low,Up,PackedValues:TPasLLMFloatDynamicArray;
    Index,Stream,Column:TPasLLMInt32;
    Target:PPasLLMFloat;
begin

 Normal:=copy(aInput);
 Norm(Normal,Name(aHF+'hc_norm.weight',aGG+'norm.weight'),fWidth);
 if fWeights.GGUF and TryDeviceMix(Normal,aGG,aOutput,result,aGates) then begin
  exit;
 end;

 // Some GGUF exports pack the two projections that share this normalized input.
 if fWeights.GGUF and (not aOutput) and fWeights.Has(aGG+'down_inject.weight') then begin
  PackedValues:=fWeights.Linear(aGG+'down_inject.weight',Normal);
  RequireSize(PackedValues,fRank+fStreams,'hc.down_inject');
  Low:=copy(PackedValues,0,fRank);
  aGates:=copy(PackedValues,fRank,fStreams);
 end else begin
  Low:=fWeights.Linear(Name(aHF+'input_mix_weight_down.weight',aGG+'down.weight'),Normal);
  if not aOutput then begin
   aGates:=fWeights.Linear(Name(aHF+'block_inject_weight.weight',aGG+'inject.weight'),Normal);
  end else begin
   aGates:=nil;
  end;
 end;
 RequireSize(Low,fRank,'hc.down');

 // The low-rank network produces one mixing coefficient for every stream and feature.
 for Index:=0 to length(Low)-1 do begin
  Target:=@Low[Index];
  Target^:=Target^/fStreams;
  Target^:=Target^*Logistic(Target^);
 end;
 Up:=fWeights.Linear(Name(aHF+'input_mix_weight_up.weight',aGG+'up.weight'),Low);
 RequireSize(Up,length(aInput),'hc.up');

 // Network branches read a feature-wise weighted mean, and inject their output into each stream separately.
 result:=nil;
 SetLength(result,fWidth);
 for Column:=0 to fWidth-1 do begin
  result[Column]:=0.0;
  for Stream:=0 to fStreams-1 do begin
   Index:=(Stream*fWidth)+Column;
   result[Column]:=result[Column]+(Logistic(Up[Index])*Normal[Index]);
  end;
  result[Column]:=result[Column]/fStreams;
 end;
 if not aOutput then begin
  RequireSize(aGates,fStreams,'hc.inject');
  for Stream:=0 to fStreams-1 do begin
   Target:=@aGates[Stream];
   Target^:=2.0*Logistic(Target^/fStreams);
  end;
 end;

end;

function TPasLLMQwenFlashDecoder.Attend(const aInput,aRotary:TPasLLMFloatDynamicArray;
                                       const aLayer:PPasLLMQwenFlashLayer):TPasLLMFloatDynamicArray;
var HF,GG:string;
    IndexQuery,IndexKey,Combined,Pooled,Query,Gate,Key,Value,Scores,Output:TPasLLMFloatDynamicArray;
    Blocks,Tokens:TPasLLMInt32DynamicArray;
    Selected:TPasLLMUInt8DynamicArray;
    BlockIndex,BlockCount,Head,KVHead,KVWidth,Column,Index,Token,Count:TPasLLMInt32;
    KeyOffset:TPasLLMSizeInt;
    Scale,Score,Maximum,Sum,Probability:TPasLLMFloat;
    Target:PPasLLMFloat;
begin

 HF:=aLayer^.HF+'self_attn.';
 GG:=aLayer^.GG;

 // The checkpoint combines index queries and keys, while the GGUF conversion splits them.
 if fWeights.GGUF then begin
  IndexQuery:=fWeights.Linear(GG+'indexer.q_proj.weight',aInput);
  IndexKey:=fWeights.Linear(GG+'indexer.k_proj.weight',aInput);
 end else begin
  Combined:=fWeights.Linear(HF+'indexer.index_qk_proj.weight',aInput);
  RequireSize(Combined,(fIndexHeads+1)*fIndexWidth,'index_qk_proj');
  IndexQuery:=copy(Combined,0,fIndexHeads*fIndexWidth);
  IndexKey:=copy(Combined,fIndexHeads*fIndexWidth,fIndexWidth);
 end;
 RequireSize(IndexQuery,fIndexHeads*fIndexWidth,'indexer.q_proj');
 RequireSize(IndexKey,fIndexWidth,'indexer.k_proj');

 // Pool raw index keys before normalization, and rotate each complete block at its first token.
 Selected:=nil;
 if (fPosition mod fRatio)=0 then begin
  SetLength(aLayer^.SumKey,fIndexWidth);
  FillChar(aLayer^.SumKey[0],fIndexWidth*SizeOf(TPasLLMFloat),0);
  aLayer^.BlockRoPE:=aRotary;
 end;
 for Column:=0 to fIndexWidth-1 do begin
  Target:=@aLayer^.SumKey[Column];
  Target^:=Target^+IndexKey[Column];
 end;
 BlockCount:=(fPosition+1) div fRatio;
 if ((fPosition+1) mod fRatio)=0 then begin
  Pooled:=copy(aLayer^.SumKey);
  for Column:=0 to fIndexWidth-1 do begin
   Target:=@Pooled[Column];
   Target^:=Target^/fRatio;
  end;
  Norm(Pooled,Name(HF+'indexer.k_layernorm.weight',GG+'indexer.k_norm.weight'),fIndexWidth);
  Rotate(Pooled,aLayer^.BlockRoPE,fIndexWidth);
  Grow(aLayer^.BlockKeys,TPasLLMInt64(BlockCount)*fIndexWidth);
  Move(Pooled[0],aLayer^.BlockKeys[TPasLLMSizeInt(BlockCount-1)*fIndexWidth],fIndexWidth*SizeOf(TPasLLMFloat));
 end;

 // Short contexts see all complete blocks. Once over budget, rank the blocks with the current query.
 if BlockCount>(fBudget div fRatio) then begin

  Norm(IndexQuery,Name(HF+'indexer.q_layernorm.weight',GG+'indexer.q_norm.weight'),fIndexWidth);
  Rotate(IndexQuery,aRotary,fIndexWidth);
  SetLength(Scores,CheckedSize(BlockCount));
  Scale:=1.0/sqrt(fIndexWidth);
  for BlockIndex:=0 to BlockCount-1 do begin
   Sum:=0.0;
   KeyOffset:=TPasLLMSizeInt(BlockIndex)*fIndexWidth;
   for Head:=0 to fIndexHeads-1 do begin
    Score:=Dot(IndexQuery,aLayer^.BlockKeys,Head*fIndexWidth,KeyOffset,fIndexWidth);
    if Score>0.0 then begin
     Sum:=Sum+Score;
    end;
   end;
   Scores[BlockIndex]:=Sum*Scale;
  end;

  Blocks:=PasLLMQwenTopIndices(Scores,fBudget div fRatio);
  SetLength(Selected,BlockCount);
  for Index:=0 to length(Blocks)-1 do begin
   Selected[Blocks[Index]]:=1;
  end;

 end;

 // Expand the selected blocks in causal order. All tokens in the incomplete tail remain visible.
 SetLength(Tokens,CheckedSize(min(fPosition+1,fBudget+(fRatio-1))));
 Count:=0;
 for BlockIndex:=0 to BlockCount-1 do begin
  if (length(Selected)=0) or (Selected[BlockIndex]<>0) then begin
   for Index:=0 to fRatio-1 do begin
    Tokens[Count]:=(BlockIndex*fRatio)+Index;
    inc(Count);
   end;
  end;
 end;
 for Token:=BlockCount*fRatio to fPosition do begin
  Tokens[Count]:=Token;
  inc(Count);
 end;

 // The query projection stores one adjacent query/gate pair per attention head.
 Combined:=fWeights.Linear(Name(HF+'q_proj.weight',GG+'attn_q.weight'),aInput);
 RequireSize(Combined,(fHeads*fHeadWidth)*2,'attention.q_proj');
 SetLength(Query,fHeads*fHeadWidth);
 SetLength(Gate,length(Query));
 for Head:=0 to fHeads-1 do begin
  Index:=Head*fHeadWidth;
  Move(Combined[Index*2],Query[Index],fHeadWidth*SizeOf(TPasLLMFloat));
  Move(Combined[(Index*2)+fHeadWidth],Gate[Index],fHeadWidth*SizeOf(TPasLLMFloat));
 end;
 KVWidth:=fKVHeads*fHeadWidth;
 Key:=fWeights.Linear(Name(HF+'k_proj.weight',GG+'attn_k.weight'),aInput);
 Value:=fWeights.Linear(Name(HF+'v_proj.weight',GG+'attn_v.weight'),aInput);
 RequireSize(Key,KVWidth,'attention.k_proj');
 RequireSize(Value,KVWidth,'attention.v_proj');
 Norm(Query,Name(HF+'q_norm.weight',GG+'attn_q_norm.weight'),fHeadWidth);
 Norm(Key,Name(HF+'k_norm.weight',GG+'attn_k_norm.weight'),fHeadWidth);
 Rotate(Query,aRotary,fHeadWidth);
 Rotate(Key,aRotary,fHeadWidth);

 // Keep each KV head only once. Grouped query heads share its stored keys and values.
 Grow(aLayer^.Keys,TPasLLMInt64(fPosition+1)*KVWidth);
 Grow(aLayer^.Values,TPasLLMInt64(fPosition+1)*KVWidth);
 KeyOffset:=TPasLLMSizeInt(fPosition)*KVWidth;
 Move(Key[0],aLayer^.Keys[KeyOffset],KVWidth*SizeOf(TPasLLMFloat));
 Move(Value[0],aLayer^.Values[KeyOffset],KVWidth*SizeOf(TPasLLMFloat));

 SetLength(Scores,Count);
 SetLength(Output,length(Query));
 Scale:=1.0/sqrt(fHeadWidth);
 for Head:=0 to fHeads-1 do begin

  // Read only the selected blocks and the undecided tail of the current block.
  KVHead:=Head div (fHeads div fKVHeads);
  Maximum:=-Infinity;
  for Index:=0 to Count-1 do begin
   KeyOffset:=(TPasLLMSizeInt(Tokens[Index])*KVWidth)+(KVHead*fHeadWidth);
   Score:=Dot(Query,aLayer^.Keys,Head*fHeadWidth,KeyOffset,fHeadWidth)*Scale;
   Scores[Index]:=Score;
   Maximum:=max(Maximum,Score);
  end;

  // Subtract the maximum before accumulating normalized weights into the head output.
  Sum:=0.0;
  for Index:=0 to Count-1 do begin
   Target:=@Scores[Index];
   Target^:=exp(Target^-Maximum);
   Sum:=Sum+Target^;
  end;
  for Index:=0 to Count-1 do begin
   KeyOffset:=(TPasLLMSizeInt(Tokens[Index])*KVWidth)+(KVHead*fHeadWidth);
   Probability:=Scores[Index]/Sum;
   for Column:=0 to fHeadWidth-1 do begin
    Target:=@Output[(Head*fHeadWidth)+Column];
    Target^:=Target^+(Probability*aLayer^.Values[KeyOffset+Column]);
   end;
  end;

 end;

 // Apply the head-specific output gate before projecting back to the model width.
 for Index:=0 to length(Output)-1 do begin
  Target:=@Output[Index];
  Target^:=Target^*Logistic(Gate[Index]);
 end;
 result:=fWeights.Linear(Name(HF+'o_proj.weight',GG+'attn_output.weight'),Output);

end;

procedure TPasLLMQwenFlashDecoder.Reset;
var Index:TPasLLMInt32;
    Layer:PPasLLMQwenFlashLayer;
begin

 for Index:=0 to length(fLayers)-1 do begin
  Layer:=@fLayers[Index];
  PasLLMQwenResetDelta(fWeights,Layer^.Delta);
  Layer^.Delta:=Default(TPasLLMQwenDeltaState);
  Layer^.Keys:=nil;
  Layer^.Values:=nil;
  Layer^.BlockKeys:=nil;
  Layer^.SumKey:=nil;
  Layer^.BlockRoPE:=nil;
  Layer^.PLE.Convolution:=nil;
 end;

 fPosition:=0;
 fHistoryCount:=0;

end;

procedure TPasLLMQwenFlashDecoder.Step(const aToken,aPosition:TPasLLMInt32;const aRoPE:TPasLLMLanguagePosition;
                                      const aEmbedding:TPasLLMFloatDynamicArray;out aHidden:TPasLLMFloatDynamicArray);
var Residual,Rotary,Input,Branch,Gates:TPasLLMFloatDynamicArray;
    Index,Stream:TPasLLMInt32;
    Layer:PPasLLMQwenFlashLayer;

 procedure Inject;
 var BranchIndex,Column:TPasLLMInt32;
     Target:PPasLLMFloat;
 begin
  RequireSize(Branch,fWidth,'residual branch');
  for BranchIndex:=0 to fStreams-1 do begin
   for Column:=0 to fWidth-1 do begin
    Target:=@Residual[(BranchIndex*fWidth)+Column];
    Target^:=Target^+(Gates[BranchIndex]*Branch[Column]);
   end;
  end;
 end;

begin

 if (aPosition<>fPosition) or (aPosition=High(TPasLLMInt32)) or (aToken<0) or (aToken>=fVocab) then begin
  raise EArgumentException.Create('Invalid Flash-Next token or cache position');
 end;

 // Image placeholder tokens supply an explicit visual embedding but keep their original ID for PLE.
 if length(aEmbedding)>0 then begin
  Input:=aEmbedding;
 end else begin
  Input:=fWeights.Slice(Name(fPrefix+'embed_tokens.weight','token_embd.weight'),TPasLLMInt64(aToken)*fWidth,fWidth);
 end;
 RequireSize(Input,fWidth,'input embedding');
 SetLength(Residual,fWidth*fStreams);
 for Stream:=0 to fStreams-1 do begin
  Move(Input[0],Residual[Stream*fWidth],fWidth*SizeOf(TPasLLMFloat));
 end;
 Rotary:=Rotations(aRoPE);

 // Each branch reads a mixture and injects its output into the individual residual streams.
 try
  for Index:=0 to length(fLayers)-1 do begin
   Layer:=@fLayers[Index];
   if Layer^.PLE.Prefix<>'' then begin
    Lexical(Residual,aToken,Layer);
   end;

   Input:=Mix(Residual,Layer^.HF+'attn_hyper_connection.',Layer^.GG+'hc_attn_',false,Gates);
   if Layer^.Indexed then begin
    Branch:=Attend(Input,Rotary,Layer);
   end else begin
    Branch:=PasLLMQwenDelta(fWeights,Layer^.HF+'linear_attn.',Input,fDeltaKeyHeads,fDeltaValueHeads,
                           fDeltaKeyWidth,fDeltaValueWidth,fDeltaKernel,fEpsilon,Layer^.Delta,fSigmoidGate);
   end;
   Inject;

   Input:=Mix(Residual,Layer^.HF+'mlp_hyper_connection.',Layer^.GG+'hc_ffn_',false,Gates);
   if fExperts>0 then begin
    Branch:=PasLLMQwenExperts(fWeights,Layer^.HF+'mlp.',Layer^.GG+'ffn_',Input,fExperts,fTop,fNormTop);
   end else begin
    Branch:=PasLLMQwenDenseMLP(fWeights,Layer^.HF+'mlp.',Input);
   end;
   Inject;
  end;
  aHidden:=Mix(Residual,fPrefix+'hyper_connection_mixer.','output_hc_',true,Gates);
 except
  // Some layers may already have appended a key or advanced their recurrent state.
  Reset;
  raise;
 end;

 // Advance lexical history only after every block has consumed the current token.
 if aToken=fEOS then begin
  fHistoryCount:=0;
 end else begin
  fHistoryCount:=min(length(fHistory),fHistoryCount+1);
  for Index:=fHistoryCount-1 downto 1 do begin
   fHistory[Index]:=fHistory[Index-1];
  end;
  fHistory[0]:=aToken;
 end;
 inc(fPosition);

end;

function TPasLLMQwenFlashDecoder.EncodeImage(const aImage:TPasLLMLanguageImage):TPasLLMLanguageImageTokens;
begin
 result:=PasLLMQwenImage(fWeights,fRootConfig.Properties['vision_config'] as TPasJSONItemObject,aImage,
                         fRootConfig.Properties['processor_config'] as TPasJSONItemObject);
end;

end.
