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

uses SysUtils,PasJSON,PasLLM.Types,PasLLM.SafeTensors,PasLLM.Arch.Language,PasLLM.Arch.QwenHybrid,PasLLM.Arch.MTP,
     PasLLM.Backend.GPU;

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
      DeviceKV:boolean;
      RefusedKVSize:TPasLLMSizeInt;
      BlockKeys:TPasLLMFloatDynamicArray;
      SumKey:TPasLLMFloatDynamicArray;
      BlockRoPE:TPasLLMFloatDynamicArray;
      SharedGate:TPasLLMFloatDynamicArray;
      AttentionScale:TPasLLMFloatDynamicArray;
      FFNScale:TPasLLMFloatDynamicArray;
     end;
     PPasLLMQwenFlashLayer=^TPasLLMQwenFlashLayer;
     TPasLLMQwenFlashLayers=array of TPasLLMQwenFlashLayer;

     TPasLLMQwenFlashStreams=record
      Device:TPasLLMBackendGPU;
      Residual:TPasLLMGPUBuffer;
      Branch:TPasLLMFloatDynamicArray;
      Gates:TPasLLMFloatDynamicArray;
      Scale:TPasLLMFloatDynamicArray;
     end;
     PPasLLMQwenFlashStreams=^TPasLLMQwenFlashStreams;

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
       fDeltaKeyHeads:TPasLLMInt32;
       fDeltaValueHeads:TPasLLMInt32;
       fDeltaKeyWidth:TPasLLMInt32;
       fDeltaValueWidth:TPasLLMInt32;
       fDeltaKernel:TPasLLMInt32;
       fSigmoidGate:boolean;
       fResidual:TPasLLMFloatDynamicArray;
       function Name(const aHF,aGG:string):string;
       function IntegerSetting(const aKey:string;const aDefault:TPasLLMInt32):TPasLLMInt32;
       function Rotations(const aPosition:TPasLLMLanguagePosition):TPasLLMFloatDynamicArray;
       procedure Norm(var aData:TPasLLMFloatDynamicArray;const aName:string;const aGroup:TPasLLMInt32;const aRows:TPasLLMInt32=1);
       function TryDeviceMix(const aNormal:TPasLLMFloatDynamicArray;const aGG:string;const aOutput:boolean;
                             out aMixed,aGates:TPasLLMFloatDynamicArray;const aStreams:PPasLLMQwenFlashStreams=nil):boolean;
       function Mix(const aInput:TPasLLMFloatDynamicArray;const aHF,aGG:string;const aOutput:boolean;
                    out aGates:TPasLLMFloatDynamicArray;const aRows:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function TryDeviceExperts(const aLayer,aRows:TPasLLMInt32;const aInput:TPasLLMFloatDynamicArray;
                                 out aOutput:TPasLLMFloatDynamicArray):boolean;
       function Attend(const aInput:TPasLLMFloatDynamicArray;const aRotary:TPasLLMFloatDynamicArrayDynamicArray;
                       const aLayer:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function AttentionRow(const aLayer:PPasLLMQwenFlashLayer;const aPosition:TPasLLMInt32;
                             const aRotary,aIndexKey,aCombined,aValue:TPasLLMFloatDynamicArray;
                             var aIndexQuery,aKey:TPasLLMFloatDynamicArray;const aSingle:boolean;out aProjected:boolean):TPasLLMFloatDynamicArray;
       function TryIndexedAttention(const aLayer:PPasLLMQwenFlashLayer;const aPosition,aCount:TPasLLMInt32;
                                    const aTokens:TPasLLMInt32DynamicArray;const aQuery,aGate,aKey,aValue:TPasLLMFloatDynamicArray;
                                    const aSingle:boolean;out aProjected:boolean;out aOutput:TPasLLMFloatDynamicArray):boolean;
       procedure InitPLE(const aLayer:PPasLLMQwenFlashLayer);
       procedure Lexical(var aHidden:TPasLLMFloatDynamicArray;const aToken,aPosition:TPasLLMInt32;const aLayer:PPasLLMQwenFlashLayer);
       procedure CaptureLayer(const aRow,aLayer:TPasLLMInt32);
       procedure RunRows(const aTokens:array of TPasLLMInt32;const aPosition:TPasLLMInt32;const aRoPE:TPasLLMLanguagePosition;
                         const aEmbedding:TPasLLMFloatDynamicArray;out aRows:TPasLLMFloatDynamicArrayDynamicArray;
                         const aHeadInput:TPasLLMFloatDynamicArray=nil;const aPromptResiduals:PPasLLMFloatDynamicArray=nil);
      protected
       procedure InitLayers; virtual;
       function LayerStates(const aLayer:TPasLLMInt32):TPasLLMLanguageStates; override;
       procedure VerifyRows(const aTokens:array of TPasLLMInt32;const aPosition,aRoPE:TPasLLMInt32;
                            out aRows:TPasLLMFloatDynamicArrayDynamicArray); override;
      public
       constructor Create(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject); override;
       destructor Destroy; override;
       procedure Reset; override;
       function CachedPositions:TPasLLMInt32; override;
       function MutableStates:TPasLLMLanguageStates; override;
       procedure Truncate(const aPosition:TPasLLMInt32); override;
       procedure Step(const aToken,aPosition:TPasLLMInt32;const aRoPE:TPasLLMLanguagePosition;
                      const aEmbedding:TPasLLMFloatDynamicArray;out aHidden:TPasLLMFloatDynamicArray); override;
       procedure StepBlock(const aTokens:array of TPasLLMInt32;const aPosition,aRoPE:TPasLLMInt32;
                           out aRows:TPasLLMFloatDynamicArrayDynamicArray;out aResiduals:TPasLLMFloatDynamicArray);
       function EncodeImage(const aImage:TPasLLMLanguageImage):TPasLLMLanguageImageTokens; override;
       // Every residual stream of the last row of the latest step or block, before the final hyper-connection
       property Residual:TPasLLMFloatDynamicArray read fResidual;
     end;

     { TPasLLMQwenFlashMTPHead }
     TPasLLMQwenFlashMTPHead=class(TPasLLMMTPHead)
      private
       fDecoder:TPasLLMQwenFlashDecoder;
       fPartialSums:TPasLLMFloatDynamicArray;
      protected
       procedure DoStep(const aToken,aPosition:TPasLLMInt32;const aPrevious:TPasLLMFloatDynamicArray;
                        const aNeedLogits:boolean;out aHidden,aLogits:TPasLLMFloatDynamicArray); override;
       procedure DoTruncate(const aCount:TPasLLMInt32); override;
      public
       constructor Create(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject); override;
       destructor Destroy; override;
       class function Available(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject):boolean; override;
     end;

implementation

uses Math,PasLLM.Arch.QwenHybrid.Vision;

type { TPasLLMQwenFlashPredictionDecoder }
     TPasLLMQwenFlashPredictionDecoder=class(TPasLLMQwenFlashDecoder)
      protected
       procedure InitLayers; override;
      public
       constructor Create(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject); override;
       destructor Destroy; override;
     end;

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
var Index,KV:TPasLLMInt32;
    Sections:TPasJSONItemArray;
    Rope:TPasJSONItemObject;
    Base:TPasLLMDouble;
    GateType:string;
    Layer:PPasLLMQwenFlashLayer;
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
 InitLayers;

 // The hyper-connections and the indexer reuse their scales at every position.
 for Index:=0 to length(fLayers)-1 do begin
  Layer:=@fLayers[Index];
  CacheNorm(Name(Layer^.HF+'attn_hyper_connection.hc_norm.weight',Layer^.GG+'hc_attn_norm.weight'));
  CacheNorm(Name(Layer^.HF+'mlp_hyper_connection.hc_norm.weight',Layer^.GG+'hc_ffn_norm.weight'));
  if Layer^.Indexed then begin
   CacheNorm(Name(Layer^.HF+'self_attn.q_norm.weight',Layer^.GG+'attn_q_norm.weight'));
   CacheNorm(Name(Layer^.HF+'self_attn.k_norm.weight',Layer^.GG+'attn_k_norm.weight'));
   CacheNorm(Name(Layer^.HF+'self_attn.indexer.q_layernorm.weight',Layer^.GG+'indexer.q_norm.weight'));
   CacheNorm(Name(Layer^.HF+'self_attn.indexer.k_layernorm.weight',Layer^.GG+'indexer.k_norm.weight'));
  end;
  if Layer^.PLE.Prefix<>'' then begin
   CacheNorm(Name(Layer^.PLE.Prefix+'norm_key.weight',Layer^.GG+'ple_norm_key.weight'));
   CacheNorm(Name(Layer^.PLE.Prefix+'norm_query.weight',Layer^.GG+'ple_norm_query.weight'));
   CacheNorm(Name(Layer^.PLE.Prefix+'norm_conv.weight',Layer^.GG+'ple_norm_conv.weight'));
  end;
 end;
 CacheNorm(Name(fPrefix+'hyper_connection_mixer.hc_norm.weight','output_hc_norm.weight'));

end;

destructor TPasLLMQwenFlashDecoder.Destroy;
var Index:TPasLLMInt32;
begin

 Reset;
 for Index:=0 to length(fLayers)-1 do begin
  fWeights.ReleaseState(fLayers[Index].SharedGate);
  fWeights.ReleaseState(fLayers[Index].AttentionScale);
  fWeights.ReleaseState(fLayers[Index].FFNScale);
 end;

 inherited Destroy;

end;

procedure TPasLLMQwenFlashDecoder.InitLayers;
var Layers,Index,LayerIndex:TPasLLMInt32;
    LayerTypes,PLELayers:TPasJSONItemArray;
    Layer:PPasLLMQwenFlashLayer;
    LayerType:string;
begin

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

procedure TPasLLMQwenFlashDecoder.Norm(var aData:TPasLLMFloatDynamicArray;const aName:string;const aGroup,aRows:TPasLLMInt32);
var Weight:TPasLLMFloatDynamicArray;
    Offset,Column,WeightOffset:TPasLLMInt32;
    Factor,Base:TPasLLMFloat;
    Target:PPasLLMFloat;
begin

 Weight:=ReadNorm(aName);
 if ((length(aData) mod aGroup)<>0) or ((length(Weight)<>aGroup) and (length(Weight)<>(length(aData) div aRows))) then begin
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

procedure TPasLLMQwenFlashDecoder.Lexical(var aHidden:TPasLLMFloatDynamicArray;const aToken,aPosition:TPasLLMInt32;
                                          const aLayer:PPasLLMQwenFlashLayer);
var PLE:PPasLLMQwenFlashPLE;
    Order,Head,Index,Token,Shard,Width,Stream,Column,Tap,Span,Delay:TPasLLMInt32;
    Source:TPasLLMSizeInt;
    Mixed:TPasLLMUInt64;
    Row,Start:TPasLLMInt64;
    Embedding,Part,Key,Query,Value,LexicalValue,Normalized,Filter:TPasLLMFloatDynamicArray;
    Factor,Sum:TPasLLMFloat;
    Target:PPasLLMFloat;
    Padding:boolean;
begin

 PLE:=@aLayer^.PLE;
 Width:=fStreams*fWidth;
 SetLength(Embedding,CheckedSize(TPasLLMInt64(length(PLE^.Offsets))*PLE^.EmbeddingWidth));
 Mixed:=TPasLLMUInt64(aToken)*TPasLLMUInt64(PLE^.Multipliers[0]);
 Padding:=false;
 for Order:=1 to fOrders-1 do begin

  // Missing history and tokens on the far side of an EOS use the primary EOS id.
  Token:=fEOS;
  if (not Padding) and (Order<=aPosition) then begin
   Token:=fHistory[aPosition-Order];
   Padding:=Token=fEOS;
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
 Move(Normalized[0],PLE^.Convolution[TPasLLMSizeInt(aPosition mod Span)*Width],TPasLLMSizeInt(Width)*SizeOf(TPasLLMFloat));

 // Earlier samples fall outside the causal convolution at the start of a session.
 Filter:=fWeights.Read(Name(PLE^.Prefix+'conv1d.weight',aLayer^.GG+'ple_conv1d.weight'));
 RequireSize(Filter,TPasLLMInt64(Width)*fLexKernel,'ple.conv1d');
 for Column:=0 to Width-1 do begin
  Sum:=0.0;
  for Tap:=0 to fLexKernel-1 do begin
   Delay:=((fLexKernel-1)-Tap)*fOrders;
   if aPosition>=Delay then begin
    Source:=(TPasLLMSizeInt((aPosition-Delay) mod Span)*Width)+Column;
    Sum:=Sum+(PLE^.Convolution[Source]*Filter[(TPasLLMSizeInt(Column)*fLexKernel)+Tap]);
   end;
  end;
  Target:=@aHidden[Column];
  Target^:=Target^+(LexicalValue[Column]+(Sum*Logistic(Sum)));
 end;

end;

// Keep both projections and their nonlinearities in one device submission.
function TPasLLMQwenFlashDecoder.TryDeviceMix(const aNormal:TPasLLMFloatDynamicArray;const aGG:string;const aOutput:boolean;
                                              out aMixed,aGates:TPasLLMFloatDynamicArray;const aStreams:PPasLLMQwenFlashStreams):boolean;
var GPU:TPasLLMBackendGPU;
    Context:TPasLLMGPUContext;
    Down,Up:TPasLLMPackedMatrix;
    Raw,Low,Projected,Normal:TPasLLMGPUBuffer;
    Previous,Residual,Branch,Scale:TPasLLMGPUBuffer;
    Update:TPasLLMFloatDynamicArray;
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
  if assigned(aStreams) then begin

   // The residual stays in a separate workspace across calls to attention and experts.
   Residual:=fWeights.Scratch(Context,15,length(aNormal),true);
   Normal:=fWeights.Scratch(Context,14,length(aNormal),true);
   Scale:=fWeights.StateBuffer(Context,aStreams^.Scale,false);
   if (not assigned(Residual)) or (not assigned(Normal)) or (not assigned(Scale)) then begin
    exit;
   end;
   Previous:=aStreams^.Residual;
   if not assigned(Previous) then begin
    Previous:=fWeights.UploadVector(Context,1,aNormal,true);
   end;
   Branch:=Previous;
   if assigned(aStreams^.Branch) then begin
    RequireSize(aStreams^.Branch,fWidth,'residual branch');
    RequireSize(aStreams^.Gates,fStreams,'residual gates');
    SetLength(Update,fWidth+fStreams);
    Move(aStreams^.Branch[0],Update[0],fWidth*sizeof(TPasLLMFloat));
    Move(aStreams^.Gates[0],Update[fWidth],fStreams*sizeof(TPasLLMFloat));
    Branch:=fWeights.UploadVector(Context,2,Update,true);
   end;
   if (not assigned(Previous)) or (not assigned(Branch)) then begin
    exit;
   end;

  end else begin
   Normal:=fWeights.UploadVector(Context,0,aNormal,true);
   if not assigned(Normal) then begin
    exit;
   end;
  end;

  Prepare:=Context.GetKernel('qwenmix',['prepareRank'],[1]);
  Combine:=Context.GetKernel('qwenmix',[],[]);
  GPU.BeginKernelBatch;
  try
   if assigned(aStreams) then begin
    GPU.RecordKernel(Context.GetKernel('qwenstream',[],[]),[Previous,Branch,Scale,Residual,Normal],
                     ['width','weightCount','hasBranch','epsilon'],
                     [fWidth,length(aStreams^.Scale),ord(assigned(aStreams^.Branch)),PPasLLMUInt32(@fEpsilon)^],fStreams);
   end;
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
  if assigned(aStreams) then begin
   aStreams^.Residual:=Residual;
   aStreams^.Device:=GPU;
  end;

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
                                    out aGates:TPasLLMFloatDynamicArray;const aRows:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Normal,Low,Up,PackedValues:TPasLLMFloatDynamicArray;
    Index,Stream,Column,Row,Width:TPasLLMInt32;
    Target:PPasLLMFloat;
begin

 Normal:=copy(aInput);
 Width:=fStreams*fWidth;
 Norm(Normal,Name(aHF+'hc_norm.weight',aGG+'norm.weight'),fWidth,aRows);
 if (aRows=1) and fWeights.GGUF and TryDeviceMix(Normal,aGG,aOutput,result,aGates) then begin
  exit;
 end;

 // Some GGUF exports pack the two projections that share this normalized input.
 if fWeights.GGUF and (not aOutput) and fWeights.Has(aGG+'down_inject.weight') then begin
  PackedValues:=fWeights.LinearRows(aGG+'down_inject.weight',Normal,Width);
  RequireSize(PackedValues,TPasLLMInt64(fRank+fStreams)*aRows,'hc.down_inject');
  SetLength(Low,TPasLLMSizeInt(aRows)*fRank);
  SetLength(aGates,TPasLLMSizeInt(aRows)*fStreams);
  for Row:=0 to aRows-1 do begin
   Index:=Row*(fRank+fStreams);
   Move(PackedValues[Index],Low[Row*fRank],fRank*SizeOf(TPasLLMFloat));
   Move(PackedValues[Index+fRank],aGates[Row*fStreams],fStreams*SizeOf(TPasLLMFloat));
  end;
 end else begin
  Low:=fWeights.LinearRows(Name(aHF+'input_mix_weight_down.weight',aGG+'down.weight'),Normal,Width);
  if not aOutput then begin
   aGates:=fWeights.LinearRows(Name(aHF+'block_inject_weight.weight',aGG+'inject.weight'),Normal,Width);
  end else begin
   aGates:=nil;
  end;
 end;
 RequireSize(Low,TPasLLMInt64(aRows)*fRank,'hc.down');

 // The low-rank network produces one mixing coefficient for every stream and feature.
 for Index:=0 to length(Low)-1 do begin
  Target:=@Low[Index];
  Target^:=Target^/fStreams;
  Target^:=Target^*Logistic(Target^);
 end;
 Up:=fWeights.LinearRows(Name(aHF+'input_mix_weight_up.weight',aGG+'up.weight'),Low,fRank);
 RequireSize(Up,length(aInput),'hc.up');
 fWeights.Activate(pointer(Up),length(Up),TPasLLMActivation.Sigmoid);

 // Network branches read a feature-wise weighted mean, and inject their output into each stream separately.
 result:=nil;
 SetLength(result,TPasLLMSizeInt(aRows)*fWidth);
 for Row:=0 to aRows-1 do begin
  for Column:=0 to fWidth-1 do begin
   Target:=@result[(Row*fWidth)+Column];
   Target^:=0.0;
   for Stream:=0 to fStreams-1 do begin
    Index:=(((Row*fStreams)+Stream)*fWidth)+Column;
    Target^:=Target^+(Up[Index]*Normal[Index]);
   end;
   Target^:=Target^/fStreams;
  end;
 end;
 if not aOutput then begin
  RequireSize(aGates,TPasLLMInt64(aRows)*fStreams,'hc.inject');
  for Index:=0 to length(aGates)-1 do begin
   Target:=@aGates[Index];
   Target^:=2.0*Logistic(Target^/fStreams);
  end;
 end;

end;

// Route the entire block and combine its expert outputs before returning to the host.
function TPasLLMQwenFlashDecoder.TryDeviceExperts(const aLayer,aRows:TPasLLMInt32;const aInput:TPasLLMFloatDynamicArray;
                                                  out aOutput:TPasLLMFloatDynamicArray):boolean;
var Layer:PPasLLMQwenFlashLayer;
    Prefix:string;
    GPU:TPasLLMBackendGPU;
    Context:TPasLLMGPUContext;
    Banks:TPasLLMPackedExpertBanks;
    Router,SharedGate,SharedUp,SharedDown:TPasLLMPackedMatrix;
    Input,Logits,Selected,Gate,Up,Down,CommonGate,CommonUp,CommonDown,Scale:TPasLLMGPUBuffer;
    Activate:TPasLLMGPUKernel;
    Routes,Inner,SharedInner:TPasLLMInt32;
    Limit:TPasLLMUInt64;

 procedure Project(const aMatrix:TPasLLMPackedMatrix;const aSource,aTarget:TPasLLMGPUBuffer;const aBarrier:boolean);
 begin
  if aRows=1 then begin
   aMatrix.RecordProjection(GPU,aMatrix.ProjectionKernel(Context),aSource,aTarget,0,aBarrier);
  end else begin
   aMatrix.RecordRows(GPU,aSource,aTarget,aRows,0,aMatrix.Rows,aBarrier);
  end;
 end;

 procedure ProjectBank(const aIndex,aWidth:TPasLLMInt32;const aSource,aTarget:TPasLLMGPUBuffer;const aBarrier:boolean);
 var Bank:PPasLLMPackedExpertBank;
     FixedBytes:TPasLLMUInt32;
     Kernel:TPasLLMGPUKernel;
 begin

  Bank:=Banks.Matrix(aIndex);
  FixedBytes:=0;
  if Bank^.BlockBytes in [136,144,176,210] then begin
   FixedBytes:=Bank^.BlockBytes;
  end;

  Kernel:=Context.GetKernel('qwenexpertbank',['fixedBlockBytes','perExpertInput'],[FixedBytes,ord(aIndex=1)]);
  GPU.RecordKernel(Kernel,[aSource,Bank^.Buffer,Selected,aTarget],['blocks','blockBytes','rows','inputStride','countActive'],
                   [Bank^.Blocks,Bank^.BlockBytes,Bank^.Rows,aWidth,fTop],Bank^.Rows,fTop,aRows,aBarrier);

 end;

 procedure SwiGLU(const aGate,aUp:TPasLLMGPUBuffer;const aCount:TPasLLMInt32);
 begin
  GPU.RecordKernel(Activate,[aGate,aUp,aGate],['rows','count','aCount1','aCount2','bCount1','bCount2','yCount1','yCount2'],
                   [1,aCount,1,1,1,1,1,1],min(65535,1+((aCount-1) div 256)));
 end;

begin

 result:=false;
 Layer:=@fLayers[aLayer];
 if (not fWeights.GGUF) or (not fNormTop) or (fExperts>256) or (fTop<1) or (fTop>fExperts) or
    (Layer^.GG<>(('blk.'+IntToStr(aLayer))+'.')) then begin
  exit;
 end;
 Prefix:=Layer^.GG+'ffn_';
 GPU:=fWeights.DeviceForLayer(Prefix);
 if not assigned(GPU) then begin
  exit;
 end;

 // Admit complete banks before any scalar fallback uploads individual expert slices.
 Context:=GPU.GPUContext;
 Context.Lock.Acquire;
 try
  Banks:=fWeights.PrepareExpertBanks(Context,aLayer,fWidth,fExperts,Prefix+'gate_exps.weight',Prefix+'down_exps.weight',Prefix+'up_exps.weight');
  if not assigned(Banks) then begin
   exit;
  end;
  Router:=fWeights.CachedMatrix(Prefix+'gate_inp.weight');
  SharedGate:=fWeights.CachedMatrix(Prefix+'gate_shexp.weight');
  SharedUp:=fWeights.CachedMatrix(Prefix+'up_shexp.weight');
  SharedDown:=fWeights.CachedMatrix(Prefix+'down_shexp.weight');
  if (not assigned(Router)) or (not assigned(SharedGate)) or (not assigned(SharedUp)) or (not assigned(SharedDown)) then begin
   exit;
  end;
  SharedInner:=SharedGate.Rows;
  if (Router.Rows<>fExperts) or (Router.Width<>fWidth) or (SharedGate.Width<>fWidth) or (SharedUp.Width<>fWidth) or
     (SharedUp.Rows<>SharedInner) or (SharedDown.Width<>SharedInner) or (SharedDown.Rows<>fWidth) then begin
   exit;
  end;

  // Fit every temporary, including the independent gate of the shared expert, before recording.
  Inner:=Banks.Matrix(0)^.Rows;
  Routes:=aRows*fTop;
  Limit:=min(TPasLLMUInt64(high(TPasLLMSizeInt)),Context.MaximumStorageBufferRange) div sizeof(TPasLLMFloat);
  Limit:=min(Limit,TPasLLMUInt64(high(TPasLLMInt32)));
  if ((TPasLLMUInt64(Routes)*max(Inner,fWidth))>Limit) or ((TPasLLMUInt64(aRows)*max(SharedInner,fExperts))>Limit) or
     ((TPasLLMUInt64(Routes)*2)>Limit) then begin
   exit;
  end;

  if not assigned(Layer^.SharedGate) then begin
   Layer^.SharedGate:=fWeights.Read(Prefix+'gate_inp_shexp.weight');
  end;
  RequireSize(Layer^.SharedGate,fWidth,'shared expert gate');
  Scale:=fWeights.StateBuffer(Context,Layer^.SharedGate,false);
  Logits:=fWeights.Scratch(Context,0,aRows*fExperts,true);
  Selected:=fWeights.Scratch(Context,1,Routes*2,true);
  Gate:=fWeights.Scratch(Context,2,Routes*Inner,true);
  Up:=fWeights.Scratch(Context,3,Routes*Inner,true);
  Down:=fWeights.Scratch(Context,4,Routes*fWidth,true);
  CommonGate:=fWeights.Scratch(Context,5,aRows*SharedInner,true);
  CommonUp:=fWeights.Scratch(Context,6,aRows*SharedInner,true);
  CommonDown:=fWeights.Scratch(Context,7,aRows*fWidth,true);
  if (not assigned(Scale)) or (not assigned(Logits)) or (not assigned(Selected)) or (not assigned(Gate)) or
     (not assigned(Up)) or (not assigned(Down)) or (not assigned(CommonGate)) or (not assigned(CommonUp)) or
     (not assigned(CommonDown)) or (not fWeights.TryPrepareReadback(Context,aRows*fWidth)) then begin
   exit;
  end;
  Input:=fWeights.UploadVector(Context,0,aInput,true);
  if not assigned(Input) then begin
   exit;
  end;

  // All positions share the bank descriptors. Only their selected expert indices differ.
  Activate:=Context.GetKernel('gated',[],[]);
  GPU.BeginKernelBatch;
  try
   Project(SharedGate,Input,CommonGate,false);
   Project(SharedUp,Input,CommonUp,false);
   Project(Router,Input,Logits,true);
   GPU.RecordKernel(Context.GetKernel('expertgate',[],[]),[Logits,Selected],
                    ['countExperts','countActive','columns','logitsStride','selectedStride1','selectedStride2'],
                    [fExperts,fTop,aRows,fExperts,2,2*fTop],aRows);
   ProjectBank(0,fWidth,Input,Gate,false);
   ProjectBank(2,fWidth,Input,Up,true);
   SwiGLU(Gate,Up,Routes*Inner);
   SwiGLU(CommonGate,CommonUp,aRows*SharedInner);
   Project(SharedDown,CommonGate,CommonDown,false);
   ProjectBank(1,Inner,Gate,Down,true);
   GPU.RecordKernel(Context.GetKernel('qwenexpertmix',[],[]),[Input,Scale,Down,Selected,CommonDown,fWeights.VectorOutput],
                    ['width','countActive'],[fWidth,fTop],1+((fWidth-1) div 128),aRows);
  except
   GPU.EndKernelBatch(false);
   raise;
  end;
  GPU.EndKernelBatch(true);

  SetLength(aOutput,aRows*fWidth);
  Context.ReadBuffer(fWeights.VectorOutput,0,pointer(aOutput),length(aOutput)*sizeof(TPasLLMFloat));
  fWeights.CountResident(length(Router.Tiles)+length(SharedGate.Tiles)+length(SharedUp.Tiles)+length(SharedDown.Tiles)+3);
  fWeights.CountExpertBankBatch;
  result:=true;
 finally
  Context.Lock.Release;
 end;

end;

function TPasLLMQwenFlashDecoder.Attend(const aInput:TPasLLMFloatDynamicArray;const aRotary:TPasLLMFloatDynamicArrayDynamicArray;
                                       const aLayer:TPasLLMInt32):TPasLLMFloatDynamicArray;
var HF,GG:string;
    IndexQueries,IndexKeys,Joined,QG,K,V,Output,Core,IndexQuery,IndexKey,Key:TPasLLMFloatDynamicArray;
    Rows,Row,IndexWidth,QueryWidth,KVWidth:TPasLLMInt32;
    Layer:PPasLLMQwenFlashLayer;
    Projected:boolean;
begin

 Layer:=@fLayers[aLayer];
 HF:=Layer^.HF+'self_attn.';
 GG:=Layer^.GG;
 Rows:=length(aRotary);
 IndexWidth:=fIndexHeads*fIndexWidth;
 QueryWidth:=fHeads*fHeadWidth;
 KVWidth:=fKVHeads*fHeadWidth;

 // The checkpoint combines index queries and keys, while the GGUF conversion splits them.
 IndexQueries:=nil;
 IndexKeys:=nil;
 Joined:=nil;
 if fWeights.GGUF then begin
  if ((fPosition+Rows) div fRatio)>(fBudget div fRatio) then begin
   IndexQueries:=fWeights.LinearRows(GG+'indexer.q_proj.weight',aInput,fWidth);
   RequireSize(IndexQueries,TPasLLMInt64(Rows)*IndexWidth,'indexer.q_proj');
  end;
  IndexKeys:=fWeights.LinearRows(GG+'indexer.k_proj.weight',aInput,fWidth);
  RequireSize(IndexKeys,TPasLLMInt64(Rows)*fIndexWidth,'indexer.k_proj');
 end else begin
  Joined:=fWeights.LinearRows(HF+'indexer.index_qk_proj.weight',aInput,fWidth);
  RequireSize(Joined,TPasLLMInt64(Rows)*(IndexWidth+fIndexWidth),'index_qk_proj');
 end;

 // Project the whole block, then append KV and accumulate pooled keys in causal order.
 fWeights.LinearQKV(Name(HF+'q_proj.weight',GG+'attn_q.weight'),Name(HF+'k_proj.weight',GG+'attn_k.weight'),
                    Name(HF+'v_proj.weight',GG+'attn_v.weight'),aInput,fWidth,QG,K,V);
 RequireSize(QG,(TPasLLMInt64(Rows)*QueryWidth)*2,'attention.q_proj');
 RequireSize(K,TPasLLMInt64(Rows)*KVWidth,'attention.k_proj');
 RequireSize(V,length(K),'attention.v_proj');
 SetLength(Output,TPasLLMSizeInt(Rows)*QueryWidth);
 for Row:=0 to Rows-1 do begin

  if assigned(Joined) then begin
   IndexQuery:=copy(Joined,TPasLLMSizeInt(Row)*(IndexWidth+fIndexWidth),IndexWidth);
   IndexKey:=copy(Joined,(TPasLLMSizeInt(Row)*(IndexWidth+fIndexWidth))+IndexWidth,fIndexWidth);
  end else begin
   IndexQuery:=copy(IndexQueries,TPasLLMSizeInt(Row)*IndexWidth,IndexWidth);
   IndexKey:=copy(IndexKeys,TPasLLMSizeInt(Row)*fIndexWidth,fIndexWidth);
  end;
  Key:=copy(K,TPasLLMSizeInt(Row)*KVWidth,KVWidth);
  Core:=AttentionRow(Layer,fPosition+Row,aRotary[Row],IndexKey,copy(QG,(TPasLLMSizeInt(Row)*QueryWidth)*2,QueryWidth*2),
                     copy(V,TPasLLMSizeInt(Row)*KVWidth,KVWidth),IndexQuery,Key,Rows=1,Projected);
  CaptureLayer(Row,aLayer);
  if Projected then begin
   result:=Core;
   exit;
  end;
  Move(Core[0],Output[TPasLLMSizeInt(Row)*QueryWidth],QueryWidth*SizeOf(TPasLLMFloat));

 end;
 result:=fWeights.LinearRows(Name(HF+'o_proj.weight',GG+'attn_output.weight'),Output,QueryWidth);

end;

// Keep a read-only mirror of the host KV prefix and attend precisely the indices selected for this row.
function TPasLLMQwenFlashDecoder.TryIndexedAttention(const aLayer:PPasLLMQwenFlashLayer;const aPosition,aCount:TPasLLMInt32;
                                                    const aTokens:TPasLLMInt32DynamicArray;const aQuery,aGate,aKey,aValue:TPasLLMFloatDynamicArray;
                                                    const aSingle:boolean;out aProjected:boolean;out aOutput:TPasLLMFloatDynamicArray):boolean;
var GPU:TPasLLMBackendGPU;
    Context:TPasLLMGPUContext;
    Keys,Values,Input,Output,Partials:TPasLLMGPUBuffer;
    Matrix:TPasLLMPackedMatrix;
    Count,QueryWidth,KVWidth,KeyOffset,ValueOffset,IndexOffset,OutputWidth:TPasLLMInt32;
    CacheOffset:TPasLLMSizeInt;
    PackedInput:TPasLLMFloatDynamicArray;
    Sparse:boolean;

 // When the full mirror cannot fit, share two upload buffers across all indexed layers.
 // Copy adjacent selected rows together in their causal order.
 function UploadWindow(const aSlot:TPasLLMInt32;const aMemory:TPasLLMFloatDynamicArray):TPasLLMGPUBuffer;
 var First,Next:TPasLLMInt32;
     RowBytes,Source:TPasLLMSizeInt;
     Capacity,Limit:TPasLLMUInt64;
 begin

  RowBytes:=TPasLLMSizeInt(KVWidth)*sizeof(TPasLLMFloat);
  Limit:=min(TPasLLMUInt64(high(TPasLLMSizeInt)),Context.MaximumStorageBufferRange) div TPasLLMUInt64(RowBytes);
  Limit:=min(Limit,TPasLLMUInt64(high(TPasLLMUInt32)) div TPasLLMUInt64(KVWidth));
  if TPasLLMUInt64(aCount)>Limit then begin
   result:=nil;
   exit;
  end;

  // Round up the allocation so a growing prefix reuses it for subsequent tokens.
  Capacity:=min((TPasLLMUInt64(aCount)+31) and (not TPasLLMUInt64(31)),Limit);
  result:=fWeights.PrepareUpload(Context,aSlot,TPasLLMSizeInt(Capacity)*RowBytes,true);
  if (not assigned(result)) and (Capacity<>TPasLLMUInt64(aCount)) then begin
   result:=fWeights.PrepareUpload(Context,aSlot,TPasLLMSizeInt(aCount)*RowBytes,true);
  end;
  if not assigned(result) then begin
   exit;
  end;

  First:=0;
  while First<aCount do begin
   Next:=aCount;
   if Sparse then begin
    Next:=First+1;
    while (Next<aCount) and (aTokens[Next]=(aTokens[Next-1]+1)) do begin
     inc(Next);
    end;
   end;
   Source:=TPasLLMSizeInt(aTokens[First])*KVWidth;
   Context.WriteBuffer(result,TPasLLMSizeInt(First)*RowBytes,@aMemory[Source],TPasLLMSizeInt(Next-First)*RowBytes);
   First:=Next;
  end;

 end;

begin

 result:=false;
 aProjected:=false;
 GPU:=fWeights.DeviceForLayer(aLayer^.GG);
 if (not assigned(GPU)) or (fHeadWidth>512) or (not fWeights.GGUF) then begin
  exit;
 end;
 QueryWidth:=length(aQuery);
 KVWidth:=length(aKey);
 Sparse:=aCount<>(aPosition+1);
 if (((TPasLLMInt64(QueryWidth)+KVWidth)*2)+aCount)>min(TPasLLMInt64(high(TPasLLMInt32)),high(TPasLLMSizeInt) div sizeof(TPasLLMFloat)) then begin
  exit;
 end;
 KeyOffset:=QueryWidth*2;
 ValueOffset:=KeyOffset+KVWidth;
 IndexOffset:=ValueOffset+KVWidth;
 Count:=IndexOffset;
 if Sparse then begin
  inc(Count,aCount);
 end;

 Context:=GPU.GPUContext;
 Context.Lock.Acquire;
 try

  // Growing the active history may use part of the memory reserved by the weight cache.
  Keys:=nil;
  Values:=nil;
  if (aLayer^.RefusedKVSize<>length(aLayer^.Keys)) and
     (TPasLLMUInt64(length(aLayer^.Keys))<=high(TPasLLMUInt32)) and
     (TPasLLMUInt64(length(aLayer^.Keys))*sizeof(TPasLLMFloat)<=Context.MaximumStorageBufferRange) then begin
   Keys:=fWeights.StateBuffer(Context,aLayer^.Keys,false,true,PasLLMGPUHistoryReserve);
   if assigned(Keys) then begin
    Values:=fWeights.StateBuffer(Context,aLayer^.Values,false,true,PasLLMGPUHistoryReserve);
   end;
  end;
  aLayer^.DeviceKV:=assigned(Keys) and assigned(Values);
  if not aLayer^.DeviceKV then begin
   if assigned(Keys) then begin
    fWeights.ReleaseState(aLayer^.Keys);
   end;
   aLayer^.RefusedKVSize:=length(aLayer^.Keys);

   Keys:=UploadWindow(1,aLayer^.Keys);
   Values:=UploadWindow(2,aLayer^.Values);
   if (not assigned(Keys)) or (not assigned(Values)) then begin
    exit;
   end;
   Sparse:=false;
   Count:=KeyOffset;
  end;

  if TPasLLMUInt64(Count)*sizeof(TPasLLMFloat)>Context.MaximumStorageBufferRange then begin
   exit;
  end;
  Matrix:=nil;
  OutputWidth:=QueryWidth;
  if aSingle then begin
   Matrix:=fWeights.CachedMatrix(aLayer^.GG+'attn_output.weight');
   if assigned(Matrix) and ((Matrix.Width<>QueryWidth) or (Matrix.Rows<>fWidth) or Matrix.PermutedHeads) then begin
    Matrix:=nil;
   end;
  end;
  Output:=nil;
  if assigned(Matrix) then begin
   Output:=fWeights.Scratch(Context,8,QueryWidth,true);
   if assigned(Output) then begin
    OutputWidth:=fWidth;
   end else begin
    Matrix:=nil;
   end;
  end;
  if not fWeights.TryPrepareReadback(Context,OutputWidth) then begin
   exit;
  end;
  if not assigned(Output) then begin
   Output:=fWeights.VectorOutput;
  end;

  // Upload the new row alongside its query, gate and optional indices in a single transfer.
  SetLength(PackedInput,Count);
  Move(aQuery[0],PackedInput[0],QueryWidth*sizeof(TPasLLMFloat));
  Move(aGate[0],PackedInput[QueryWidth],QueryWidth*sizeof(TPasLLMFloat));
  if aLayer^.DeviceKV then begin
   Move(aKey[0],PackedInput[KeyOffset],KVWidth*sizeof(TPasLLMFloat));
   Move(aValue[0],PackedInput[ValueOffset],KVWidth*sizeof(TPasLLMFloat));
   if Sparse then begin
    Move(aTokens[0],PackedInput[IndexOffset],aCount*sizeof(TPasLLMInt32));
   end;
  end;
  Input:=fWeights.UploadVector(Context,0,PackedInput,true);
  if not assigned(Input) then begin
   exit;
  end;

  CacheOffset:=(TPasLLMSizeInt(aPosition)*KVWidth)*sizeof(TPasLLMFloat);
  Partials:=nil;
  if aSingle then begin
   Partials:=fWeights.AttentionTiles(Context,aCount,fHeadWidth,fHeads);
  end;
  GPU.BeginKernelBatch;
  try
   if aLayer^.DeviceKV then begin
    GPU.RecordCopy(Input,Keys,KeyOffset*sizeof(TPasLLMFloat),CacheOffset,KVWidth*sizeof(TPasLLMFloat),false);
    GPU.RecordCopy(Input,Values,ValueOffset*sizeof(TPasLLMFloat),CacheOffset,KVWidth*sizeof(TPasLLMFloat));
   end;
   if assigned(Partials) then begin
    // The sigmoid gate belongs to the normalized output, after all partial softmax sums have been merged.
    if not Sparse then begin
     IndexOffset:=0;
    end;
    PasLLMRecordAttentionTiles(GPU,Input,Keys,Values,Output,Partials,aCount,fHeadWidth,fHeads,fKVHeads,IndexOffset);
    GPU.RecordKernel(Context.GetKernel('gated',['activation'],[8]),[Output,Input,Output],
                     ['rows','count','aCount1','aCount2','bCount1','bCount2','yCount1','yCount2','bOffset'],
                     [1,QueryWidth,1,1,1,1,1,1,QueryWidth],(QueryWidth+255) div 256);
   end else begin
    GPU.RecordKernel(Context.GetKernel('attention',['indexedKeys','gatedOutput'],[ord(Sparse),1]),[Input,Keys,Values,Output],
                     ['headDim','queryHeads','keyValueHeads','position','maximumSequenceLength','columns','kStride','vStride','indicesOffset','gateOffset'],
                     [fHeadWidth,fHeads,fKVHeads,aCount-1,aCount,1,KVWidth,KVWidth,IndexOffset,QueryWidth],fHeads,1,(fHeadWidth+255) div 256);
   end;
   if assigned(Matrix) then begin
    Matrix.RecordProjection(GPU,Matrix.ProjectionKernel(Context),Output,fWeights.VectorOutput);
   end;
  except
   GPU.EndKernelBatch(false);
   raise;
  end;
  GPU.EndKernelBatch(true);

  SetLength(aOutput,OutputWidth);
  Context.ReadBuffer(fWeights.VectorOutput,0,pointer(aOutput),OutputWidth*sizeof(TPasLLMFloat));
  aProjected:=assigned(Matrix);
  if aProjected then begin
   fWeights.CountResident(length(Matrix.Tiles));
  end;
  result:=true;
 finally
  Context.Lock.Release;
 end;

end;

function TPasLLMQwenFlashDecoder.AttentionRow(const aLayer:PPasLLMQwenFlashLayer;const aPosition:TPasLLMInt32;
                                              const aRotary,aIndexKey,aCombined,aValue:TPasLLMFloatDynamicArray;
                                              var aIndexQuery,aKey:TPasLLMFloatDynamicArray;const aSingle:boolean;out aProjected:boolean):TPasLLMFloatDynamicArray;
var HF,GG:string;
    Pooled,Query,Gate,Scores:TPasLLMFloatDynamicArray;
    Blocks,Tokens:TPasLLMInt32DynamicArray;
    Selected:TPasLLMUInt8DynamicArray;
    BlockIndex,BlockCount,Head,KVWidth,Column,Index,Token,Count:TPasLLMInt32;
    KeyOffset:TPasLLMSizeInt;
    Scale,Score,Sum:TPasLLMFloat;
    Target:PPasLLMFloat;
begin

 HF:=aLayer^.HF+'self_attn.';
 GG:=aLayer^.GG;

 // Pool raw index keys before normalization, and rotate each complete block at its first token.
 Selected:=nil;
 if (aPosition mod fRatio)=0 then begin
  SetLength(aLayer^.SumKey,fIndexWidth);
  FillChar(aLayer^.SumKey[0],fIndexWidth*SizeOf(TPasLLMFloat),0);
  aLayer^.BlockRoPE:=copy(aRotary);
 end;
 for Column:=0 to fIndexWidth-1 do begin
  Target:=@aLayer^.SumKey[Column];
  Target^:=Target^+aIndexKey[Column];
 end;
 BlockCount:=(aPosition+1) div fRatio;
 if ((aPosition+1) mod fRatio)=0 then begin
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

  Norm(aIndexQuery,Name(HF+'indexer.q_layernorm.weight',GG+'indexer.q_norm.weight'),fIndexWidth);
  Rotate(aIndexQuery,aRotary,fIndexWidth);
  SetLength(Scores,CheckedSize(BlockCount));
  Scale:=1.0/sqrt(fIndexWidth);
  for BlockIndex:=0 to BlockCount-1 do begin
   Sum:=0.0;
   KeyOffset:=TPasLLMSizeInt(BlockIndex)*fIndexWidth;
   for Head:=0 to fIndexHeads-1 do begin
    Score:=Dot(aIndexQuery,aLayer^.BlockKeys,Head*fIndexWidth,KeyOffset,fIndexWidth);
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
 SetLength(Tokens,CheckedSize(min(aPosition+1,fBudget+(fRatio-1))));
 Count:=0;
 for BlockIndex:=0 to BlockCount-1 do begin
  if (length(Selected)=0) or (Selected[BlockIndex]<>0) then begin
   for Index:=0 to fRatio-1 do begin
    Tokens[Count]:=(BlockIndex*fRatio)+Index;
    inc(Count);
   end;
  end;
 end;
 for Token:=BlockCount*fRatio to aPosition do begin
  Tokens[Count]:=Token;
  inc(Count);
 end;

 // The query projection stores one adjacent query/gate pair per attention head.
 SetLength(Query,fHeads*fHeadWidth);
 SetLength(Gate,length(Query));
 for Head:=0 to fHeads-1 do begin
  Index:=Head*fHeadWidth;
  Move(aCombined[Index*2],Query[Index],fHeadWidth*SizeOf(TPasLLMFloat));
  Move(aCombined[(Index*2)+fHeadWidth],Gate[Index],fHeadWidth*SizeOf(TPasLLMFloat));
 end;
 KVWidth:=fKVHeads*fHeadWidth;
 Norm(Query,Name(HF+'q_norm.weight',GG+'attn_q_norm.weight'),fHeadWidth);
 Norm(aKey,Name(HF+'k_norm.weight',GG+'attn_k_norm.weight'),fHeadWidth);
 Rotate(Query,aRotary,fHeadWidth);
 Rotate(aKey,aRotary,fHeadWidth);

 // Keep each KV head only once. Grouped query heads share its stored keys and values.
 if aLayer^.DeviceKV and (length(aLayer^.Keys)<(TPasLLMInt64(aPosition+1)*KVWidth)) then begin
  fWeights.ReleaseState(aLayer^.Keys);
  fWeights.ReleaseState(aLayer^.Values);
  aLayer^.DeviceKV:=false;
 end;
 Grow(aLayer^.Keys,TPasLLMInt64(aPosition+1)*KVWidth);
 Grow(aLayer^.Values,TPasLLMInt64(aPosition+1)*KVWidth);
 KeyOffset:=TPasLLMSizeInt(aPosition)*KVWidth;
 Move(aKey[0],aLayer^.Keys[KeyOffset],KVWidth*SizeOf(TPasLLMFloat));
 Move(aValue[0],aLayer^.Values[KeyOffset],KVWidth*SizeOf(TPasLLMFloat));

 if TryIndexedAttention(aLayer,aPosition,Count,Tokens,Query,Gate,aKey,aValue,aSingle,aProjected,result) then begin
  exit;
 end;
 if aLayer^.DeviceKV then begin
  fWeights.ReleaseState(aLayer^.Keys);
  fWeights.ReleaseState(aLayer^.Values);
  aLayer^.DeviceKV:=false;
 end;

 // Only selected blocks and the undecided tail are visible to the parallel heads.
 SetLength(Tokens,Count);
 result:=fWeights.HostAttention(Query,aLayer^.Keys,aLayer^.Values,length(Query),KVWidth,fHeadWidth,Count-1,-1,nil,nil,Tokens);

 // Apply the head-specific output gate before projecting back to the model width.
 fWeights.Activate(pointer(Gate),length(Gate),TPasLLMActivation.Sigmoid);
 for Index:=0 to length(result)-1 do begin
  Target:=@result[Index];
  Target^:=Target^*Gate[Index];
 end;

end;

procedure TPasLLMQwenFlashDecoder.Reset;
var Index:TPasLLMInt32;
    Layer:PPasLLMQwenFlashLayer;
begin

 for Index:=0 to length(fLayers)-1 do begin
  Layer:=@fLayers[Index];
  PasLLMQwenResetDelta(fWeights,Layer^.Delta);
  Layer^.Delta:=Default(TPasLLMQwenDeltaState);
  if Layer^.DeviceKV then begin
   fWeights.ReleaseState(Layer^.Keys);
   fWeights.ReleaseState(Layer^.Values);
   Layer^.DeviceKV:=false;
  end;
  Layer^.RefusedKVSize:=0;
  Layer^.Keys:=nil;
  Layer^.Values:=nil;
  Layer^.BlockKeys:=nil;
  Layer^.SumKey:=nil;
  Layer^.BlockRoPE:=nil;
  Layer^.PLE.Convolution:=nil;
 end;

 fPosition:=0;
 fHistory:=nil;
 fResidual:=nil;

end;

function TPasLLMQwenFlashDecoder.CachedPositions:TPasLLMInt32;
begin
 result:=fPosition;
end;

// Pooled index keys, KV and token IDs are append-only. A partially pooled key and its rotation still change.
function TPasLLMQwenFlashDecoder.LayerStates(const aLayer:TPasLLMInt32):TPasLLMLanguageStates;
var Layer:PPasLLMQwenFlashLayer;
    Index:TPasLLMInt32;
begin

 result:=nil;
 if aLayer>=length(fLayers) then begin
  Layer:=@fLayers[aLayer-length(fLayers)];
  if Layer^.PLE.Prefix<>'' then begin
   SetLength(result,1);
   result[0].Values:=Layer^.PLE.Convolution;
  end;
 end else begin
  Layer:=@fLayers[aLayer];
  SetLength(result,2);
  if Layer^.Indexed then begin
   result[0].Values:=Layer^.SumKey;
   result[1].Values:=Layer^.BlockRoPE;
  end else begin
   result[0].Values:=Layer^.Delta.History;
   result[1].Values:=Layer^.Delta.Memory;
  end;
 end;
 for Index:=0 to length(result)-1 do begin
  result[Index].Count:=length(result[Index].Values);
 end;

end;

function TPasLLMQwenFlashDecoder.MutableStates:TPasLLMLanguageStates;
begin
 result:=CollectLayerStates(length(fLayers)*2);
end;

procedure TPasLLMQwenFlashDecoder.CaptureLayer(const aRow,aLayer:TPasLLMInt32);
begin
 if Verifying then begin
  CaptureVerifyStates(aRow,aLayer,LayerStates(aLayer));
 end;
end;

procedure TPasLLMQwenFlashDecoder.Truncate(const aPosition:TPasLLMInt32);
begin
 if (aPosition<0) or (aPosition>fPosition) then begin
  raise ERangeError.Create('Flash-Next cannot extend its cached prefix');
 end;
 fPosition:=aPosition;
end;

procedure TPasLLMQwenFlashDecoder.RunRows(const aTokens:array of TPasLLMInt32;const aPosition:TPasLLMInt32;
                                         const aRoPE:TPasLLMLanguagePosition;const aEmbedding:TPasLLMFloatDynamicArray;
                                         out aRows:TPasLLMFloatDynamicArrayDynamicArray;const aHeadInput:TPasLLMFloatDynamicArray;
                                         const aPromptResiduals:PPasLLMFloatDynamicArray);
var Residual,Input,Branch,Gates,Part:TPasLLMFloatDynamicArray;
    Rotary:TPasLLMFloatDynamicArrayDynamicArray;
    Streams:TPasLLMQwenFlashStreams;
    Position:TPasLLMLanguagePosition;
    Index,Stream,Row,Axis,Rows,Width:TPasLLMInt32;
    Layer:PPasLLMQwenFlashLayer;

 procedure Inject;
 var BranchIndex,Column,Item,GateIndex:TPasLLMInt32;
     Target:PPasLLMFloat;
 begin

  RequireSize(Branch,TPasLLMInt64(Rows)*fWidth,'residual branch');
  for Item:=0 to Rows-1 do begin
   for BranchIndex:=0 to fStreams-1 do begin
    GateIndex:=(Item*fStreams)+BranchIndex;
    for Column:=0 to fWidth-1 do begin
     Target:=@Residual[(GateIndex*fWidth)+Column];
     Target^:=Target^+(Gates[GateIndex]*Branch[(Item*fWidth)+Column]);
    end;
   end;
  end;

 end;

 // Materialize the streams for a host layer, a lexical update or the public hidden state.
 procedure FinishBranch;
 var Context:TPasLLMGPUContext;
 begin

  if assigned(Streams.Residual) then begin
   Context:=Streams.Device.GPUContext;
   Context.Lock.Acquire;
   try
    Context.ReadBuffer(Streams.Residual,0,pointer(Residual),length(Residual)*sizeof(TPasLLMFloat));
   finally
    Context.Lock.Release;
   end;
   Streams.Residual:=nil;
  end;

  if assigned(Branch) then begin
   Inject;
   Branch:=nil;
  end;

 end;

 procedure BeginBranch(const aHF,aGG:string;var aScale:TPasLLMFloatDynamicArray);
 begin

  if (Rows=1) and fWeights.GGUF and assigned(fWeights.DeviceForLayer(aGG)) then begin
   if not assigned(aScale) then begin
    aScale:=ReadNorm(aGG+'norm.weight');
    if (length(aScale)<>fWidth) and (length(aScale)<>Width) then begin
     raise EArgumentException.Create('Incompatible Flash-Next norm '+aGG);
    end;
   end;
   Streams.Scale:=aScale;
   Streams.Branch:=Branch;
   Streams.Gates:=Gates;
   if TryDeviceMix(Residual,aGG,false,Input,Gates,@Streams) then begin
    exit;
   end;

   // The attempted mixer has an out parameter; retain the preceding gates for host injection.
   Gates:=Streams.Gates;
  end;

  FinishBranch;
  Input:=Mix(Residual,aHF,aGG,false,Gates,Rows);

 end;

begin

 Streams:=Default(TPasLLMQwenFlashStreams);
 Branch:=nil;
 Rows:=length(aTokens);
 Width:=fStreams*fWidth;
 if (aPosition<>fPosition) or (Rows<1) or (Rows>PasLLMVerifyBlockLimit) or (aPosition>(high(TPasLLMInt32)-Rows)) or
    (max(Width,fRank+fStreams)>(high(TPasLLMInt32) div Rows)) or ((Rows>1) and assigned(aEmbedding)) then begin
  raise EArgumentException.Create('Invalid Flash-Next block or cache position');
 end;

 // Image placeholder tokens supply an explicit visual embedding but keep their original ID for PLE.
 if length(fHistory)<(aPosition+Rows) then begin
  SetLength(fHistory,max(TPasLLMInt64(aPosition)+Rows,min(TPasLLMInt64(high(TPasLLMInt32)),(TPasLLMInt64(aPosition)*2)+16)));
 end;
 SetLength(Residual,CheckedSize(TPasLLMInt64(Rows)*Width));
 SetLength(Rotary,Rows);
 for Row:=0 to Rows-1 do begin

  if (aTokens[Row]<0) or (aTokens[Row]>=fVocab) then begin
   raise EArgumentException.Create('Invalid Flash-Next token');
  end;
  if assigned(aHeadInput) then begin
   RequireSize(aHeadInput,Width,'MTP residual');
   Move(aHeadInput[0],Residual[0],Width*SizeOf(TPasLLMFloat));
   fHistory[aPosition+Row]:=aRoPE[0];
  end else begin
   fHistory[aPosition+Row]:=aTokens[Row];
   if assigned(aEmbedding) then begin
    Input:=aEmbedding;
   end else begin
    Input:=fWeights.Slice(Name(fPrefix+'embed_tokens.weight','token_embd.weight'),TPasLLMInt64(aTokens[Row])*fWidth,fWidth);
   end;
   RequireSize(Input,fWidth,'input embedding');
   for Stream:=0 to fStreams-1 do begin
    Move(Input[0],Residual[((Row*fStreams)+Stream)*fWidth],fWidth*SizeOf(TPasLLMFloat));
   end;
  end;
  for Axis:=0 to length(Position)-1 do begin
   Position[Axis]:=aRoPE[Axis]+Row;
  end;
  Rotary[Row]:=Rotations(Position);

 end;

 // Each branch reads a mixture and injects its output into the individual residual streams.
 try
  for Index:=0 to length(fLayers)-1 do begin
   Layer:=@fLayers[Index];
   if Layer^.PLE.Prefix<>'' then begin
    FinishBranch;
    for Row:=0 to Rows-1 do begin
     Part:=copy(Residual,Row*Width,Width);
     Lexical(Part,aTokens[Row],aPosition+Row,Layer);
     Move(Part[0],Residual[Row*Width],Width*SizeOf(TPasLLMFloat));
     CaptureLayer(Row,length(fLayers)+Index);
    end;
   end;

   BeginBranch(Layer^.HF+'attn_hyper_connection.',Layer^.GG+'hc_attn_',Layer^.AttentionScale);
   if Layer^.Indexed then begin
    Branch:=Attend(Input,Rotary,Index);
   end else if Rows=1 then begin
    Branch:=PasLLMQwenDelta(fWeights,Layer^.HF+'linear_attn.',Input,fDeltaKeyHeads,fDeltaValueHeads,
                           fDeltaKeyWidth,fDeltaValueWidth,fDeltaKernel,fEpsilon,Layer^.Delta,fSigmoidGate);
   end else begin
    Branch:=PasLLMQwenDeltaRows(fWeights,Layer^.HF+'linear_attn.',Input,fWidth,fDeltaKeyHeads,fDeltaValueHeads,
                               fDeltaKeyWidth,fDeltaValueWidth,fDeltaKernel,fEpsilon,Layer^.Delta,fSigmoidGate,Index,CaptureLayer);
   end;
   BeginBranch(Layer^.HF+'mlp_hyper_connection.',Layer^.GG+'hc_ffn_',Layer^.FFNScale);
   if fExperts>0 then begin
    if not TryDeviceExperts(Index,Rows,Input,Branch) then begin
     SetLength(Branch,length(Input));
     for Row:=0 to Rows-1 do begin
      Part:=PasLLMQwenExperts(fWeights,Layer^.HF+'mlp.',Layer^.GG+'ffn_',copy(Input,Row*fWidth,fWidth),fExperts,fTop,fNormTop,true);
      RequireSize(Part,fWidth,'expert branch');
      Move(Part[0],Branch[Row*fWidth],fWidth*SizeOf(TPasLLMFloat));
     end;
    end;
   end else begin
    Branch:=PasLLMQwenDenseMLP(fWeights,Layer^.HF+'mlp.',Input,Rows);
   end;
  end;

  // The target hidden state contains every stream before the final hyper-connection reduces them.
  FinishBranch;
  if Verifying then begin
   for Row:=0 to Rows-1 do begin
    CaptureVerifyHidden(Row,copy(Residual,Row*Width,Width));
   end;
  end;
  if not assigned(aHeadInput) then begin
   fResidual:=copy(Residual,(Rows-1)*Width,Width);
   if assigned(aPromptResiduals) then begin
    aPromptResiduals^:=Residual;
   end;
  end;
  SetLength(aRows,Rows);
  if assigned(aHeadInput) then begin
   aRows[0]:=Residual;
  end else begin
   Input:=Mix(Residual,fPrefix+'hyper_connection_mixer.','output_hc_',true,Gates,Rows);
   for Row:=0 to Rows-1 do begin
    aRows[Row]:=copy(Input,Row*fWidth,fWidth);
   end;
  end;
  inc(fPosition,Rows);
 except
  // Some layers may already have appended a key or advanced their recurrent state.
  Reset;
  raise;
 end;

end;

procedure TPasLLMQwenFlashDecoder.Step(const aToken,aPosition:TPasLLMInt32;const aRoPE:TPasLLMLanguagePosition;
                                      const aEmbedding:TPasLLMFloatDynamicArray;out aHidden:TPasLLMFloatDynamicArray);
var Rows:TPasLLMFloatDynamicArrayDynamicArray;
begin
 RunRows([aToken],aPosition,aRoPE,aEmbedding,Rows);
 aHidden:=Rows[0];
end;

// Text prompts commit all rows immediately. The prediction head consumes the streams before the last mixer.
procedure TPasLLMQwenFlashDecoder.StepBlock(const aTokens:array of TPasLLMInt32;const aPosition,aRoPE:TPasLLMInt32;
                                           out aRows:TPasLLMFloatDynamicArrayDynamicArray;out aResiduals:TPasLLMFloatDynamicArray);
var Position:TPasLLMLanguagePosition;
    Axis:TPasLLMInt32;
begin
 for Axis:=0 to length(Position)-1 do begin
  Position[Axis]:=aRoPE;
 end;
 RunRows(aTokens,aPosition,Position,nil,aRows,nil,@aResiduals);
end;

procedure TPasLLMQwenFlashDecoder.VerifyRows(const aTokens:array of TPasLLMInt32;const aPosition,aRoPE:TPasLLMInt32;
                                            out aRows:TPasLLMFloatDynamicArrayDynamicArray);
var Position:TPasLLMLanguagePosition;
    Axis:TPasLLMInt32;
begin
 for Axis:=0 to length(Position)-1 do begin
  Position[Axis]:=aRoPE;
 end;
 RunRows(aTokens,aPosition,Position,nil,aRows);
end;

function TPasLLMQwenFlashDecoder.EncodeImage(const aImage:TPasLLMLanguageImage):TPasLLMLanguageImageTokens;
begin
 result:=PasLLMQwenImage(fWeights,fRootConfig.Properties['vision_config'] as TPasJSONItemObject,aImage,
                         fRootConfig.Properties['processor_config'] as TPasJSONItemObject);
end;

{ TPasLLMQwenFlashPredictionDecoder }

constructor TPasLLMQwenFlashPredictionDecoder.Create(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject);
begin
 inherited Create(aWeights,aConfig);
end;

destructor TPasLLMQwenFlashPredictionDecoder.Destroy;
begin
 inherited Destroy;
end;

procedure TPasLLMQwenFlashPredictionDecoder.InitLayers;
var Index:TPasLLMInt32;
    Layer:PPasLLMQwenFlashLayer;
begin

 // The prediction layer follows the trunk on disk but owns a single local attention cache.
 Index:=IntegerSetting('num_hidden_layers',48);
 SetLength(fLayers,1);
 Layer:=@fLayers[0];
 Layer^.Indexed:=true;
 Layer^.GG:=('blk.'+IntToStr(Index))+'.';
 Layer^.HF:=Name('mtp.layers.0.',('model.layers.'+IntToStr(Index))+'.');
 fRatio:=IntegerSetting('mtp_indexer_compress_ratio',fRatio);
 if (fBudget<fRatio) or ((TPasLLMInt64(fBudget)+(fRatio-1))>high(TPasLLMInt32)) then begin
  raise EArgumentException.Create('Incompatible Flash-Next MTP compression ratio');
 end;

end;

{ TPasLLMQwenFlashMTPHead }

constructor TPasLLMQwenFlashMTPHead.Create(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject);
begin

 inherited Create(aWeights,aConfig);
 if not Available(aWeights,aConfig) then begin
  raise EArgumentException.Create('Missing or incomplete Flash-Next MTP head');
 end;
 fDecoder:=TPasLLMQwenFlashPredictionDecoder.Create(aWeights,aConfig);

end;

destructor TPasLLMQwenFlashMTPHead.Destroy;
begin
 FreeAndNil(fDecoder);
 inherited Destroy;
end;

class function TPasLLMQwenFlashMTPHead.Available(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject):boolean;
var Config:TPasJSONItemObject;
    Prefix,Family:string;

 function HasAll(const aPrefix:string;const aNames:array of string):boolean;
 var Index:TPasLLMInt32;
 begin
  for Index:=0 to length(aNames)-1 do begin
   if not aWeights.Has(aPrefix+aNames[Index]) then begin
    result:=false;
    exit;
   end;
  end;
  result:=true;
 end;

 function HasMixer(const aHF,aGG:string):boolean;
 begin
  if aWeights.GGUF then begin
   result:=HasAll(Prefix+aGG,['norm.weight','up.weight']) and
           (aWeights.Has((Prefix+aGG)+'down_inject.weight') or HasAll(Prefix+aGG,['down.weight','inject.weight']));
  end else begin
   result:=HasAll('mtp.layers.0.'+aHF,['hc_norm.weight','input_mix_weight_down.weight',
                                      'input_mix_weight_up.weight','block_inject_weight.weight']);
  end;
 end;

begin

 result:=false;
 if (not assigned(aWeights)) or (not assigned(aConfig)) then begin
  exit;
 end;
 Config:=aConfig.Properties['text_config'] as TPasJSONItemObject;
 if not assigned(Config) then begin
  Config:=aConfig;
 end;
 Family:=TPasJSON.GetString(aConfig.Properties['model_type']);
 if ((Family<>'qwen4_exp') and (Family<>'qwen4_moe') and (Family<>'qwen4')) or
    (TPasJSON.GetInt64(Config.Properties['mtp_num_hidden_layers'],1)<>1) then begin
  exit;
 end;
 Prefix:=('blk.'+IntToStr(TPasJSON.GetInt64(Config.Properties['num_hidden_layers'])))+'.';

 // Optional MTP exports must include the complete layer and its own output mixer.
 if not (HasMixer('attn_hyper_connection.','hc_attn_') and HasMixer('mlp_hyper_connection.','hc_ffn_')) then begin
  exit;
 end;
 if aWeights.GGUF then begin
  result:=HasAll(Prefix,['nextn.eh_proj.weight','nextn.enorm.weight','nextn.hnorm.weight','nextn.hc_head_norm.weight',
                         'nextn.hc_head_down.weight','nextn.hc_head_up.weight','attn_q.weight','attn_k.weight',
                         'attn_v.weight','attn_output.weight','attn_q_norm.weight','attn_k_norm.weight',
                         'indexer.q_proj.weight','indexer.k_proj.weight','indexer.q_norm.weight','indexer.k_norm.weight']) and
          aWeights.Has('token_embd.weight');
  if Family='qwen4' then begin
   result:=result and HasAll(Prefix,['ffn_gate.weight','ffn_up.weight','ffn_down.weight']);
  end else begin
   result:=result and HasAll(Prefix,['ffn_gate_inp.weight','ffn_down_exps.weight','ffn_gate_shexp.weight',
                                    'ffn_up_shexp.weight','ffn_down_shexp.weight','ffn_gate_inp_shexp.weight']) and
           (aWeights.Has(Prefix+'ffn_gate_up_exps.weight') or HasAll(Prefix,['ffn_gate_exps.weight','ffn_up_exps.weight']));
  end;
 end else begin
  result:=HasAll('mtp.',['fc_embedding.weight','fc_hidden.weight','pre_fc_norm_embedding.weight','pre_fc_norm_hidden.weight',
                         'hyper_connection_mixer.hc_norm.weight','hyper_connection_mixer.input_mix_weight_down.weight',
                         'hyper_connection_mixer.input_mix_weight_up.weight']) and
          HasAll('mtp.layers.0.self_attn.',['q_proj.weight','k_proj.weight','v_proj.weight','o_proj.weight','q_norm.weight',
                                           'k_norm.weight','indexer.index_qk_proj.weight','indexer.q_layernorm.weight',
                                           'indexer.k_layernorm.weight']) and
          (aWeights.Has('model.language_model.embed_tokens.weight') or aWeights.Has('model.embed_tokens.weight'));
  if Family='qwen4' then begin
   result:=result and HasAll('mtp.layers.0.mlp.',['gate_proj.weight','up_proj.weight','down_proj.weight']);
  end else begin
   result:=result and HasAll('mtp.layers.0.mlp.',['gate.weight','experts.gate_up_proj','experts.down_proj',
                                                 'shared_expert.gate_proj.weight','shared_expert.up_proj.weight',
                                                 'shared_expert.down_proj.weight','shared_expert_gate.weight']);
  end;
 end;

end;

procedure TPasLLMQwenFlashMTPHead.DoStep(const aToken,aPosition:TPasLLMInt32;const aPrevious:TPasLLMFloatDynamicArray;
                                        const aNeedLogits:boolean;out aHidden,aLogits:TPasLLMFloatDynamicArray);
var Prefix:string;
    Position:TPasLLMLanguagePosition;
    Embedding,Hidden,Joined,Projected,Gates,Mixed:TPasLLMFloatDynamicArray;
    Rows:TPasLLMFloatDynamicArrayDynamicArray;
    Width,Streams,Stream,Column,Axis:TPasLLMInt32;
    Layer:PPasLLMQwenFlashLayer;
begin

 // The pre-FC hidden norm covers all streams together. Only the subsequent projection separates them.
 Width:=fDecoder.fWidth;
 Streams:=fDecoder.fStreams;
 RequireSize(aPrevious,TPasLLMInt64(Width)*Streams,'MTP input');
 if (aToken>=fDecoder.fVocab) or (Width>(high(TPasLLMInt32) div 2)) then begin
  raise ERangeError.Create('Invalid Flash-Next MTP input');
 end;
 Layer:=@fDecoder.fLayers[0];
 Prefix:=Layer^.GG+'nextn.';
 Embedding:=fWeights.Slice(fDecoder.Name(fDecoder.fPrefix+'embed_tokens.weight','token_embd.weight'),TPasLLMInt64(aToken)*Width,Width);
 RequireSize(Embedding,Width,'MTP embedding');
 fDecoder.Norm(Embedding,fDecoder.Name('mtp.pre_fc_norm_embedding.weight',Prefix+'enorm.weight'),Width);
 Hidden:=copy(aPrevious);
 fDecoder.Norm(Hidden,fDecoder.Name('mtp.pre_fc_norm_hidden.weight',Prefix+'hnorm.weight'),length(Hidden));

 // The GGUF tensor joins the two HF matrices horizontally, preserving the per-stream row order.
 if fWeights.GGUF then begin
  SetLength(Joined,CheckedSize((TPasLLMInt64(Width)*2)*Streams));
  for Stream:=0 to Streams-1 do begin
   Move(Embedding[0],Joined[(TPasLLMSizeInt(Stream)*2)*Width],Width*SizeOf(TPasLLMFloat));
   Move(Hidden[Stream*Width],Joined[((TPasLLMSizeInt(Stream)*2)+1)*Width],Width*SizeOf(TPasLLMFloat));
  end;
  Projected:=fWeights.LinearRows(Prefix+'eh_proj.weight',Joined,2*Width);
 end else begin
  Embedding:=fWeights.Linear('mtp.fc_embedding.weight',Embedding);
  RequireSize(Embedding,Width,'MTP embedding projection');
  Projected:=fWeights.LinearRows('mtp.fc_hidden.weight',Hidden,Width);
  RequireSize(Projected,length(Hidden),'MTP hidden projection');
  for Stream:=0 to Streams-1 do begin
   for Column:=0 to Width-1 do begin
    Projected[(Stream*Width)+Column]:=Projected[(Stream*Width)+Column]+Embedding[Column];
   end;
  end;
 end;

 // Use cache-relative indexing for pooling and absolute positions for rotary embeddings.
 for Axis:=0 to length(Position)-1 do begin
  Position[Axis]:=aPosition;
 end;
 fDecoder.RunRows([aToken],Count,Position,nil,Rows,Projected);
 aHidden:=Rows[0];
 if ((Count+1) mod fDecoder.fRatio)<>0 then begin
  Grow(fPartialSums,TPasLLMInt64(Count+1)*fDecoder.fIndexWidth);
  Move(Layer^.SumKey[0],fPartialSums[TPasLLMSizeInt(Count)*fDecoder.fIndexWidth],fDecoder.fIndexWidth*SizeOf(TPasLLMFloat));
 end;

 // Only vocabulary projection uses the final head mixer. Chaining keeps the full unnormalized residual.
 if aNeedLogits then begin
  Mixed:=fDecoder.Mix(aHidden,'mtp.hyper_connection_mixer.',Prefix+'hc_head_',true,Gates,1);
  aLogits:=fDecoder.Logits(Mixed);
 end else begin
  aLogits:=nil;
 end;

end;

procedure TPasLLMQwenFlashMTPHead.DoTruncate(const aCount:TPasLLMInt32);
var Position:TPasLLMLanguagePosition;
    Tail,Axis:TPasLLMInt32;
    Layer:PPasLLMQwenFlashLayer;
begin

 if aCount=0 then begin
  fDecoder.Reset;
  fPartialSums:=nil;
  exit;
 end;
 fDecoder.Truncate(aCount);

 // Completed pools and KV rows are append-only. Restore the running sum plus its first token's rotary position.
 Tail:=aCount mod fDecoder.fRatio;
 if Tail>0 then begin
  Layer:=@fDecoder.fLayers[0];
  Layer^.SumKey:=copy(fPartialSums,TPasLLMSizeInt(aCount-1)*fDecoder.fIndexWidth,fDecoder.fIndexWidth);
  for Axis:=0 to length(Position)-1 do begin
   Position[Axis]:=fDecoder.fHistory[aCount-Tail];
  end;
  Layer^.BlockRoPE:=fDecoder.Rotations(Position);
 end;

end;

end.
