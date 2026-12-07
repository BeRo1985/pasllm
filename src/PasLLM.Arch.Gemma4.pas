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
unit PasLLM.Arch.Gemma4;

{$i PasLLM.inc}

interface

uses PasJSON,PasLLM.Types,PasLLM.Arch.Language;

type TPasLLMGemma4Cache=record
      Keys:TPasLLMFloatDynamicArray;
      Values:TPasLLMFloatDynamicArray;
      Capacity:TPasLLMInt32;
      Source:TPasLLMInt32;
      Sliding:boolean;
      NormWeights:TPasLLMFloatDynamicArray;
      OutputScale:TPasLLMFloat;
     end;
     PPasLLMGemma4Cache=^TPasLLMGemma4Cache;
     TPasLLMGemma4Caches=array of TPasLLMGemma4Cache;

     { TPasLLMGemma4Decoder }
     TPasLLMGemma4Decoder=class(TPasLLMLanguageDecoder)
      private
       fWidth:TPasLLMInt32;
       fDepth:TPasLLMInt32;
       fHeads:TPasLLMInt32;
       fPerLayer:TPasLLMInt32;
       fWindow:TPasLLMInt32;
       fLength:TPasLLMInt32;
       fEpsilon:TPasLLMDouble;
       fTheta:array[boolean] of TPasLLMDouble;
       fFraction:array[boolean] of TPasLLMDouble;
       fCache:TPasLLMGemma4Caches;
       fPerLayerNorm:TPasLLMFloatDynamicArray;
       fOutputNorm:TPasLLMFloatDynamicArray;
       function Weight(const aHF,aGG:string):string;
       procedure GrowCache(var aCache:TPasLLMGemma4Cache;const aRow,aWidth:TPasLLMInt32);
       function DeviceLayers(const aPosition:TPasLLMInt32;const aLookup:TPasLLMFloatDynamicArray;
                             var aHidden:TPasLLMFloatDynamicArray):boolean;
       function Attend(const aLayer,aPosition:TPasLLMInt32;const aInput:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
      public
       constructor Create(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject); override;
       destructor Destroy; override;
       procedure Reset; override;
       procedure Step(const aToken,aPosition:TPasLLMInt32;const aRoPE:TPasLLMLanguagePosition;
                      const aEmbedding:TPasLLMFloatDynamicArray;out aHidden:TPasLLMFloatDynamicArray); override;
       function EncodeImage(const aImage:TPasLLMLanguageImage):TPasLLMLanguageImageTokens; override;
       function EncodeAudio(const aAudio:TPasLLMLanguageAudio):TPasLLMFloatDynamicArray; override;
       function Logits(const aHidden:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray; override;
     end;

implementation

uses SysUtils,Math,PasLLM.Backend.GPU,GUSL.ShaderLanguage.Types,PasLLM.Loader.Gemma4Config,PasLLM.Arch.Gemma4.Layers,
     PasLLM.Arch.Gemma4.Vision,PasLLM.Arch.Gemma4.Audio;

const HFModel='model.language_model.';

{ TPasLLMGemma4Decoder }

constructor TPasLLMGemma4Decoder.Create(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject);
var Index,Shared:TPasLLMInt32;
    Cache:PPasLLMGemma4Cache;
    Latest:array[boolean] of TPasLLMInt32;
    Sliding:boolean;
    LayerType:string;
    Types:TPasJSONItemArray;
    RoPE,Params:TPasJSONItemObject;
begin

 inherited Create(aWeights,aConfig);
 Gemma4Validate(aConfig);

 // Read the dimensions shared by token decoding and cache allocation.
 fWidth:=TPasJSON.GetInt64(fConfig.Properties['hidden_size'],0);
 fDepth:=TPasJSON.GetInt64(fConfig.Properties['num_hidden_layers'],0);
 fHeads:=TPasJSON.GetInt64(fConfig.Properties['num_attention_heads'],0);
 fPerLayer:=TPasJSON.GetInt64(fConfig.Properties['hidden_size_per_layer_input'],0);
 fWindow:=TPasJSON.GetInt64(fConfig.Properties['sliding_window'],512);
 fEpsilon:=TPasJSON.GetNumber(fConfig.Properties['rms_norm_eps'],1e-6);
 Shared:=TPasJSON.GetInt64(fConfig.Properties['num_kv_shared_layers'],0);
 Types:=fConfig.Properties['layer_types'] as TPasJSONItemArray;
 if (fWidth<=0) or (fHeads<=0) or (fDepth<=0) or (fWindow<=0) or (Shared<0) or
    (Shared>=fDepth) or (not assigned(Types)) or (Types.Count<>fDepth) then begin
  raise EConvertError.Create('Unsupported Gemma 4 text configuration');
 end;

 // Global and local layers reuse only the last independent cache of their own kind.
 SetLength(fCache,fDepth);
 Latest[false]:=-1;
 Latest[true]:=-1;
 RoPE:=fConfig.Properties['rope_parameters'] as TPasJSONItemObject;
 for Index:=0 to fDepth-1 do begin
  LayerType:=TPasJSON.GetString(Types.Items[Index],'');
  Sliding:=LayerType='sliding_attention';
  if (not Sliding) and (LayerType<>'full_attention') then begin
   raise EConvertError.Create('Unknown Gemma 4 attention type: '+LayerType);
  end;

  if Index<(fDepth-Shared) then begin
   Latest[Sliding]:=Index;
  end;
  if Latest[Sliding]<0 then begin
   raise EConvertError.Create('Missing independent Gemma 4 attention cache');
  end;
  Cache:=@fCache[Index];
  Cache^.Source:=Latest[Sliding];
  Cache^.Sliding:=Sliding;

  // Resolve the rotary parameters for the current attention type.
  if Sliding then begin
   fTheta[Sliding]:=10000.0;
   fFraction[Sliding]:=1.0;
  end else begin
   fTheta[Sliding]:=1000000.0;
   fFraction[Sliding]:=0.25;
  end;
  if assigned(RoPE) then begin
   Params:=RoPE.Properties[LayerType] as TPasJSONItemObject;
   if assigned(Params) then begin
    fTheta[Sliding]:=TPasJSON.GetNumber(Params.Properties['rope_theta'],fTheta[Sliding]);
    fFraction[Sliding]:=TPasJSON.GetNumber(Params.Properties['partial_rotary_factor'],1.0);
   end;
  end;
 end;

end;

destructor TPasLLMGemma4Decoder.Destroy;
var Index:TPasLLMInt32;
begin

 Reset;
 for Index:=0 to length(fCache)-1 do begin
  fWeights.ReleaseState(fCache[Index].NormWeights);
 end;
 if assigned(fWeights) then begin
  fWeights.ReleaseState(fPerLayerNorm);
  fWeights.ReleaseState(fOutputNorm);
 end;
 fCache:=nil;

 inherited Destroy;

end;

function TPasLLMGemma4Decoder.Weight(const aHF,aGG:string):string;
begin
 result:=GemmaName(fWeights,HFModel+aHF,aGG);
end;

procedure TPasLLMGemma4Decoder.Reset;
var Index:TPasLLMInt32;
    Cache:PPasLLMGemma4Cache;
begin

 fLength:=0;
 for Index:=0 to length(fCache)-1 do begin
  Cache:=@fCache[Index];
  fWeights.ReleaseState(Cache^.Keys);
  fWeights.ReleaseState(Cache^.Values);
  Cache^.Keys:=nil;
  Cache^.Values:=nil;
  Cache^.Capacity:=0;
 end;

end;

// Preserve live KV rows before reallocating the host arrays of a device-backed cache.
procedure TPasLLMGemma4Decoder.GrowCache(var aCache:TPasLLMGemma4Cache;const aRow,aWidth:TPasLLMInt32);
var Capacity:TPasLLMInt32;
begin

 if aRow>=aCache.Capacity then begin
  fWeights.ReleaseState(aCache.Keys,true);
  fWeights.ReleaseState(aCache.Values,true);
  Capacity:=max(aRow+1,max(16,aCache.Capacity*2));
  if aCache.Sliding then begin
   Capacity:=min(Capacity,fWindow);
  end;
  SetLength(aCache.Keys,TPasLLMSizeInt(Capacity)*aWidth);
  SetLength(aCache.Values,TPasLLMSizeInt(Capacity)*aWidth);
  aCache.Capacity:=Capacity;
 end;

end;

function TPasLLMGemma4Decoder.Attend(const aLayer,aPosition:TPasLLMInt32;
                                     const aInput:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var HFPrefix,GGUFPrefix:string;
    Query,Key,Value,Scores,Context:TPasLLMFloatDynamicArray;
    Cache:PPasLLMGemma4Cache;
    Head,HeadWidth,KVHeads,KVWidth,Source,FirstPosition,Count,PositionIndex,CacheRow,Channel,Base,Offset:TPasLLMInt32;
    DotProduct:TPasLLMDouble;
    Sliding:boolean;

 function Name(const aHF,aGG:string):string;
 begin
  result:=Weight(HFPrefix+aHF+'.weight',GGUFPrefix+aGG+'.weight');
 end;

begin

 // Project the current query and apply the rotary parameters of this layer.
 HFPrefix:='layers.'+IntToStr(aLayer)+'.self_attn.';
 GGUFPrefix:='blk.'+IntToStr(aLayer)+'.';
 Query:=fWeights.Linear(Name('q_proj','attn_q'),aInput);
 HeadWidth:=length(Query) div fHeads;
 if (HeadWidth<=0) or (length(Query)<>(HeadWidth*fHeads)) then begin
  raise EConvertError.Create('Invalid Gemma 4 query dimensions');
 end;
 GemmaNorm(Query,fWeights.Read(Name('q_norm','attn_q_norm')),HeadWidth,fEpsilon);

 Cache:=@fCache[aLayer];
 Sliding:=Cache^.Sliding;
 for Head:=0 to fHeads-1 do begin
  GemmaRotate(Query,Head*HeadWidth,HeadWidth,aPosition,fTheta[Sliding],fFraction[Sliding]);
 end;

 // Shared layers read the most recent independent cache of the same type.
 Source:=Cache^.Source;
 Cache:=@fCache[Source];
 fWeights.ReleaseState(Cache^.Keys,true);
 fWeights.ReleaseState(Cache^.Values,true);
 if Source=aLayer then begin

  Key:=fWeights.Linear(Name('k_proj','attn_k'),aInput);
  Value:=fWeights.Linear(Name('v_proj','attn_v'),aInput);
  KVWidth:=length(Key);
  if (KVWidth<=0) or ((KVWidth mod HeadWidth)<>0) or (length(Value)<>KVWidth) then begin
   raise EConvertError.Create('Invalid Gemma 4 key/value dimensions');
  end;
  GemmaNorm(Key,fWeights.Read(Name('k_norm','attn_k_norm')),HeadWidth,fEpsilon);
  GemmaNorm(Value,nil,HeadWidth,fEpsilon);
  for Head:=0 to (KVWidth div HeadWidth)-1 do begin
   GemmaRotate(Key,Head*HeadWidth,HeadWidth,aPosition,fTheta[Sliding],fFraction[Sliding]);
  end;

  // A sliding layer writes into its ring, a full layer appends to its history.
  CacheRow:=aPosition;
  if Sliding then begin
   CacheRow:=CacheRow mod fWindow;
  end;
  GrowCache(Cache^,CacheRow,KVWidth);

  move(Key[0],Cache^.Keys[TPasLLMSizeInt(CacheRow)*KVWidth],KVWidth*SizeOf(TPasLLMFloat));
  move(Value[0],Cache^.Values[TPasLLMSizeInt(CacheRow)*KVWidth],KVWidth*SizeOf(TPasLLMFloat));

 end;

 // Select the range of visible tokens before normalizing each query head's scores.
 KVWidth:=length(Cache^.Keys) div Cache^.Capacity;
 KVHeads:=KVWidth div HeadWidth;
 if (KVHeads<=0) or ((fHeads mod KVHeads)<>0) then begin
  raise EConvertError.Create('Incompatible Gemma 4 grouped query heads');
 end;

 FirstPosition:=0;
 if Sliding then begin
  FirstPosition:=max(0,aPosition-fWindow+1);
 end;
 Count:=aPosition-FirstPosition+1;
 SetLength(Scores,Count);
 SetLength(Context,length(Query));

 for Head:=0 to fHeads-1 do begin
  Offset:=(Head div (fHeads div KVHeads))*HeadWidth;
  for PositionIndex:=0 to Count-1 do begin
   CacheRow:=FirstPosition+PositionIndex;
   if Sliding then begin
    CacheRow:=CacheRow mod fWindow;
   end;
   Base:=(CacheRow*KVWidth)+Offset;
   DotProduct:=0.0;
   for Channel:=0 to HeadWidth-1 do begin
    DotProduct:=DotProduct+(Query[(Head*HeadWidth)+Channel]*Cache^.Keys[Base+Channel]);
   end;
   Scores[PositionIndex]:=DotProduct;
  end;

  GemmaSoftmax(Scores,Count);
  for PositionIndex:=0 to Count-1 do begin
   CacheRow:=FirstPosition+PositionIndex;
   if Sliding then begin
    CacheRow:=CacheRow mod fWindow;
   end;
   Base:=(CacheRow*KVWidth)+Offset;
   for Channel:=0 to HeadWidth-1 do begin
    Context[(Head*HeadWidth)+Channel]:=Context[(Head*HeadWidth)+Channel]+
                                       (Scores[PositionIndex]*Cache^.Values[Base+Channel]);
   end;
  end;
 end;

 result:=fWeights.Linear(Name('o_proj','attn_output'),Context);

end;

// Record all resident GGUF decoder layers together so only the token input and final hidden state cross the device boundary.
function TPasLLMGemma4Decoder.DeviceLayers(const aPosition:TPasLLMInt32;const aLookup:TPasLLMFloatDynamicArray;
                                          var aHidden:TPasLLMFloatDynamicArray):boolean;
type TPasLLMGemma4DeviceLayer=record
      Query:TPasLLMPackedMatrix;
      Key:TPasLLMPackedMatrix;
      Value:TPasLLMPackedMatrix;
      Output:TPasLLMPackedMatrix;
      Gate:TPasLLMPackedMatrix;
      Up:TPasLLMPackedMatrix;
      Down:TPasLLMPackedMatrix;
      InputGate:TPasLLMPackedMatrix;
      Projection:TPasLLMPackedMatrix;
      Weights:TPasLLMGPUBuffer;
      Keys:TPasLLMGPUBuffer;
      Values:TPasLLMGPUBuffer;
      HeadWidth:TPasLLMInt32;
      KVWidth:TPasLLMInt32;
      CacheRow:TPasLLMInt32;
      Visible:TPasLLMInt32;
      AttentionTiles:TPasLLMInt32;
     end;
     PPasLLMGemma4DeviceLayer=^TPasLLMGemma4DeviceLayer;
     TPasLLMGemma4DeviceLayers=array of TPasLLMGemma4DeviceLayer;
var GPU:TPasLLMBackendGPU;
    Context:TPasLLMGPUContext;
    Layers:TPasLLMGemma4DeviceLayers;
    Layer:PPasLLMGemma4DeviceLayer;
    Cache:PPasLLMGemma4Cache;
    Prefix:string;
    Input,Scales:TPasLLMFloatDynamicArray;
    ScaleOffset:TPasLLMSizeInt;
    InputProjection:TPasLLMPackedMatrix;
    PerLayer,PerLayerNorm,OutputNorm:TPasLLMGPUBuffer;
    State,Residual,Normalized,Raw,Other,Queries,TileBuffer,AttentionOutput:TPasLLMGPUBuffer;
    Normalize,Combine,Activate,Attention,TiledAttention,Merge,AttentionKernel:TPasLLMGPUKernel;
    HeadWidth,PairCount,TableOffset:array[boolean] of TPasLLMInt32;
    Index,Pair,MaxRaw,MaxOther,MaxQuery,Tiles,MaxTileFloats,GroupsZ:TPasLLMInt32;
    TileFloats:TPasLLMInt64;
    Phase:TPasLLMDouble;
    Sliding:boolean;
    Epsilon,InputScale,LookupScale:TPasLLMFloat;

 function Matrix(const aName:string):TPasLLMPackedMatrix;
 begin
  result:=fWeights.CachedMatrix(Prefix+aName+'.weight');
 end;

 function Matches(const aMatrix:TPasLLMPackedMatrix;const aWidth,aRows:TPasLLMInt32):boolean;
 begin
  result:=assigned(aMatrix) and (not aMatrix.PermutedHeads) and (aMatrix.Width=aWidth) and
          (aMatrix.Rows>0) and ((aRows=0) or (aMatrix.Rows=aRows));
 end;

 procedure ReadNorm(const aName:string;const aWidth:TPasLLMInt32);
 var Values:TPasLLMFloatDynamicArray;
 begin

  Values:=fWeights.Read(Prefix+aName+'.weight');
  if length(Values)<>aWidth then begin
   raise EConvertError.Create('Invalid Gemma 4 '+Prefix+aName+' size');
  end;
  Move(Values[0],Scales[ScaleOffset],aWidth*SizeOf(TPasLLMFloat));
  inc(ScaleOffset,aWidth);

 end;

 procedure ProjectMatrix(const aMatrix:TPasLLMPackedMatrix;const aInput,aOutput:TPasLLMGPUBuffer);
 begin
  aMatrix.RecordProjection(GPU,aMatrix.ProjectionKernel(Context),aInput,aOutput);
  inc(Tiles,length(aMatrix.Tiles));
 end;

 procedure Norm(const aInput,aOutput:TPasLLMGPUBuffer;const aWidth,aRows,aNormOffset:TPasLLMInt32;
                const aOutputOffset,aPairs:TPasLLMUInt32;const aResidual:boolean=false;const aScale:TPasLLMFloat=1.0);
 begin
  GPU.RecordKernel(Normalize,[aInput,Layer^.Weights,fWeights.VectorInput,Residual,aOutput],
                   ['width','yOffset','wOffset','tableOffset','weighted','rotary','addResidual','epsilon','multiplier'],
                   [aWidth,aOutputOffset,max(0,aNormOffset),TableOffset[Sliding],ord(aNormOffset>=0),aPairs,
                    ord(aResidual),PPasLLMUInt32(@Epsilon)^,PPasLLMUInt32(@aScale)^],aRows);
 end;

 procedure Gate(const aOther:TPasLLMGPUBuffer;const aCount,aOffset:TPasLLMInt32);
 begin
  GPU.RecordKernel(Activate,[Raw,aOther,Raw],['rows','count','aCount1','aCount2','bCount1','bCount2','yCount1','yCount2','bOffset'],
                   [1,aCount,1,1,1,1,1,1,aOffset],(aCount+255) div 256);
 end;

begin

 result:=false;
 GPU:=fWeights.DeviceForLayer('blk.0.');
 if (not assigned(GPU)) or (not fWeights.GGUF) then begin
  exit;
 end;
 Context:=GPU.GPUContext;
 Context.Lock.Acquire;
 try
  InputProjection:=fWeights.CachedMatrix('per_layer_model_proj.weight');
  if not Matches(InputProjection,fWidth,length(aLookup)) then begin
   exit;
  end;

  SetLength(Layers,fDepth);
  HeadWidth[false]:=0;
  HeadWidth[true]:=0;
  MaxRaw:=max(fWidth,length(aLookup));
  MaxOther:=0;
  MaxQuery:=0;
  MaxTileFloats:=0;

  // The scalar path populates the packed matrix cache on first use and handles partial placement.
  for Index:=0 to length(Layers)-1 do begin

   Prefix:='blk.'+IntToStr(Index)+'.';
   Layer:=@Layers[Index];
   Cache:=@fCache[Index];
   Sliding:=Cache^.Sliding;
   Layer^.Query:=Matrix('attn_q');
   Layer^.Output:=Matrix('attn_output');
   Layer^.Gate:=Matrix('ffn_gate');
   Layer^.Up:=Matrix('ffn_up');
   Layer^.Down:=Matrix('ffn_down');
   Layer^.InputGate:=Matrix('inp_gate');
   Layer^.Projection:=Matrix('proj');

   if (not Matches(Layer^.Query,fWidth,0)) or (not Matches(Layer^.Output,Layer^.Query.Rows,fWidth)) or
      (not Matches(Layer^.Gate,fWidth,0)) or (not Matches(Layer^.Up,fWidth,Layer^.Gate.Rows)) or
      (not Matches(Layer^.Down,Layer^.Gate.Rows,fWidth)) or (not Matches(Layer^.InputGate,fWidth,fPerLayer)) or
      (not Matches(Layer^.Projection,fPerLayer,fWidth)) then begin
    exit;
   end;

   Layer^.HeadWidth:=Layer^.Query.Rows div fHeads;
   if (Layer^.HeadWidth<=0) or (Layer^.HeadWidth>512) or ((Layer^.HeadWidth and 1)<>0) or
      ((Layer^.HeadWidth*fHeads)<>Layer^.Query.Rows) or
      ((HeadWidth[Sliding]<>0) and (HeadWidth[Sliding]<>Layer^.HeadWidth)) then begin
    exit;
   end;
   HeadWidth[Sliding]:=Layer^.HeadWidth;

   if Cache^.Source=Index then begin
    Layer^.Key:=Matrix('attn_k');
    Layer^.Value:=Matrix('attn_v');
    if (not Matches(Layer^.Key,fWidth,0)) or (not Matches(Layer^.Value,fWidth,Layer^.Key.Rows)) then begin
     exit;
    end;
    Layer^.KVWidth:=Layer^.Key.Rows;
   end else begin
    Layer^.KVWidth:=Layers[Cache^.Source].KVWidth;
   end;
   if ((Layer^.KVWidth mod Layer^.HeadWidth)<>0) or ((Layer^.Query.Rows mod Layer^.KVWidth)<>0) then begin
    exit;
   end;

   Layer^.CacheRow:=aPosition;
   Layer^.Visible:=aPosition+1;
   if Sliding then begin
    Layer^.CacheRow:=aPosition mod fWindow;
    Layer^.Visible:=min(aPosition+1,fWindow);
   end;
   if (TPasLLMInt64(Layer^.Visible)*Layer^.KVWidth)>high(TPasLLMUInt32) then begin
    exit;
   end;

   // Wide heads read consecutive channels within each subgroup. Bound the partial-softmax workspace.
   if TGUSLCapability.SubgroupShuffle in Context.Capabilities then begin
    Layer^.AttentionTiles:=1+((Layer^.Visible-1) div 32);
    TileFloats:=(TPasLLMInt64(Layer^.AttentionTiles)*fHeads)*(Layer^.HeadWidth+2);
    if (Layer^.AttentionTiles<=65535) and (TileFloats<=(8 shl 20)) then begin
     MaxTileFloats:=max(MaxTileFloats,TPasLLMInt32(TileFloats));
    end else begin
     Layer^.AttentionTiles:=0;
    end;
   end;

   MaxRaw:=max(MaxRaw,max(fPerLayer,max(Layer^.Gate.Rows,Layer^.Query.Rows)));
   MaxOther:=max(MaxOther,max(Layer^.Gate.Rows,Layer^.Query.Rows));
   MaxQuery:=max(MaxQuery,Layer^.Query.Rows);

  end;

  // Allocate before recording. If a KV allocation fails the host resumes from the last submitted token.
  PerLayerNorm:=fWeights.StateBuffer(Context,fPerLayerNorm,false);
  OutputNorm:=fWeights.StateBuffer(Context,fOutputNorm,false);
  if (not assigned(PerLayerNorm)) or (not assigned(OutputNorm)) then begin
   exit;
  end;

  for Index:=0 to length(Layers)-1 do begin

   Prefix:='blk.'+IntToStr(Index)+'.';
   Layer:=@Layers[Index];
   Cache:=@fCache[Index];
   if not assigned(Cache^.NormWeights) then begin

    ScaleOffset:=0;
    SetLength(Scales,((5*fWidth)+((1+ord(Cache^.Source=Index))*Layer^.HeadWidth))+1);
    ReadNorm('attn_norm',fWidth);
    ReadNorm('post_attention_norm',fWidth);
    ReadNorm('ffn_norm',fWidth);
    ReadNorm('post_ffw_norm',fWidth);
    ReadNorm('post_norm',fWidth);
    ReadNorm('attn_q_norm',Layer^.HeadWidth);
    if Cache^.Source=Index then begin
     ReadNorm('attn_k_norm',Layer^.HeadWidth);
    end;
    ReadNorm('layer_output_scale',1);
    Cache^.OutputScale:=Scales[length(Scales)-1];
    Cache^.NormWeights:=Scales;
    Scales:=nil;

   end;

   Layer^.Weights:=fWeights.StateBuffer(Context,Cache^.NormWeights,false);
   if not assigned(Layer^.Weights) then begin
    exit;
   end;
   if Cache^.Source=Index then begin
    GrowCache(Cache^,Layer^.CacheRow,Layer^.KVWidth);
    Layer^.Keys:=fWeights.StateBuffer(Context,Cache^.Keys);
    Layer^.Values:=fWeights.StateBuffer(Context,Cache^.Values);
    if (not assigned(Layer^.Keys)) or (not assigned(Layer^.Values)) then begin
     exit;
    end;
   end else begin
    Layer^.Keys:=Layers[Cache^.Source].Keys;
    Layer^.Values:=Layers[Cache^.Source].Values;
   end;

  end;

  // Every layer of the same attention type uses the same rotary table for this position.
  SetLength(Input,fWidth+length(aLookup));
  Move(aHidden[0],Input[0],fWidth*SizeOf(TPasLLMFloat));
  Move(aLookup[0],Input[fWidth],length(aLookup)*SizeOf(TPasLLMFloat));
  for Sliding:=false to true do begin

   TableOffset[Sliding]:=length(Input);
   PairCount[Sliding]:=trunc((HeadWidth[Sliding] div 2)*fFraction[Sliding]);
   if (PairCount[Sliding]<0) or (PairCount[Sliding]>(HeadWidth[Sliding] div 2)) or
      ((HeadWidth[Sliding]>0) and (fTheta[Sliding]<=0.0)) then begin
    raise EConvertError.Create('Invalid Gemma 4 rotary dimensions');
   end;
   SetLength(Input,length(Input)+(PairCount[Sliding]*2));
   for Pair:=0 to PairCount[Sliding]-1 do begin
    Phase:=aPosition*power(fTheta[Sliding],-Pair/(HeadWidth[Sliding] div 2));
    Input[TableOffset[Sliding]+(Pair*2)]:=sin(Phase);
    Input[TableOffset[Sliding]+(Pair*2)+1]:=cos(Phase);
   end;

  end;

  // Reserve the shared workspace and resolve all non-projection pipelines before recording.
  fWeights.PrepareVectors(Context,Input,aHidden);
  State:=fWeights.Scratch(Context,0,fWidth);
  Normalized:=fWeights.Scratch(Context,1,fWidth);
  Raw:=fWeights.Scratch(Context,2,MaxRaw);
  Other:=fWeights.Scratch(Context,3,MaxOther);
  Queries:=fWeights.Scratch(Context,4,MaxQuery);
  PerLayer:=fWeights.Scratch(Context,6,length(aLookup));
  Activate:=Context.GetKernel('gated',['activation'],[1]);
  Normalize:=Context.GetKernel('gemmanorm',[],[]);
  Combine:=Context.GetKernel('gemmanorm',['perLayerInput'],[1]);
  Attention:=Context.GetKernel('attention',['unscaled'],[1]);
  TiledAttention:=nil;
  Merge:=nil;
  TileBuffer:=nil;
  if MaxTileFloats>0 then begin
   TiledAttention:=Context.GetKernel('attention',['groupSize','tiled','unscaled'],[128,1,1]);
   Merge:=Context.GetKernel('attentionmerge',[],[]);
   TileBuffer:=fWeights.Scratch(Context,5,MaxTileFloats);
  end;
  Epsilon:=fEpsilon;
  Tiles:=0;
  Residual:=fWeights.VectorInput;
  GPU.BeginKernelBatch;
  try
   // Normalize the projected embedding and mix in the token's learned row for each layer.
   InputScale:=1.0/sqrt(fWidth);
   LookupScale:=sqrt(fPerLayer);
   ProjectMatrix(InputProjection,fWeights.VectorInput,Raw);
   GPU.RecordKernel(Combine,[Raw,PerLayerNorm,fWeights.VectorInput,fWeights.VectorInput,PerLayer],
                    ['width','weighted','epsilon','inputScale','lookupOffset','lookupScale'],
                    [fPerLayer,1,PPasLLMUInt32(@Epsilon)^,PPasLLMUInt32(@InputScale)^,fWidth,PPasLLMUInt32(@LookupScale)^],fDepth);

   for Index:=0 to length(Layers)-1 do begin
    Layer:=@Layers[Index];
    Cache:=@fCache[Index];
    Sliding:=Cache^.Sliding;

    // Independent layers append normalized keys and values. Shared layers attend the same physical ring.
    Norm(Residual,Normalized,fWidth,1,0,0,0);
    ProjectMatrix(Layer^.Query,Normalized,Raw);
    Norm(Raw,Queries,Layer^.HeadWidth,fHeads,5*fWidth,0,PairCount[Sliding]);
    if Cache^.Source=Index then begin
     ProjectMatrix(Layer^.Key,Normalized,Raw);
     Norm(Raw,Layer^.Keys,Layer^.HeadWidth,Layer^.KVWidth div Layer^.HeadWidth,(5*fWidth)+Layer^.HeadWidth,
          TPasLLMUInt32(Layer^.CacheRow)*TPasLLMUInt32(Layer^.KVWidth),PairCount[Sliding]);
     ProjectMatrix(Layer^.Value,Normalized,Raw);
     Norm(Raw,Layer^.Values,Layer^.HeadWidth,Layer^.KVWidth div Layer^.HeadWidth,-1,
          TPasLLMUInt32(Layer^.CacheRow)*TPasLLMUInt32(Layer^.KVWidth),0);
    end;

    // Merge the normalized contributions from all visible key tiles for each query head.
    AttentionKernel:=Attention;
    AttentionOutput:=Other;
    GroupsZ:=(Layer^.HeadWidth+255) div 256;
    if Layer^.AttentionTiles>0 then begin
     AttentionKernel:=TiledAttention;
     AttentionOutput:=TileBuffer;
     GroupsZ:=Layer^.AttentionTiles;
    end;
    GPU.RecordKernel(AttentionKernel,[Queries,Layer^.Keys,Layer^.Values,AttentionOutput],
                     ['headDim','queryHeads','keyValueHeads','position','maximumSequenceLength','causal','columns','kStride','vStride'],
                     [Layer^.HeadWidth,fHeads,Layer^.KVWidth div Layer^.HeadWidth,Layer^.Visible-1,Layer^.Visible,1,1,
                      Layer^.KVWidth,Layer^.KVWidth],fHeads,1,GroupsZ);
    if Layer^.AttentionTiles>0 then begin
     GPU.RecordKernel(Merge,[TileBuffer,Other],['headDim','heads','count'],[Layer^.HeadWidth,fHeads,Layer^.AttentionTiles],fHeads);
    end;
    ProjectMatrix(Layer^.Output,Other,Raw);
    Norm(Raw,State,fWidth,1,fWidth,0,0,true);
    Residual:=State;

    // Feed-forward and per-layer embedding branches each restore the residual after normalization.
    Norm(State,Normalized,fWidth,1,2*fWidth,0,0);
    ProjectMatrix(Layer^.Gate,Normalized,Raw);
    ProjectMatrix(Layer^.Up,Normalized,Other);
    Gate(Other,Layer^.Gate.Rows,0);
    ProjectMatrix(Layer^.Down,Raw,Normalized);
    Norm(Normalized,State,fWidth,1,3*fWidth,0,0,true);

    ProjectMatrix(Layer^.InputGate,State,Raw);
    Gate(PerLayer,fPerLayer,Index*fPerLayer);
    ProjectMatrix(Layer^.Projection,Raw,Normalized);
    Norm(Normalized,State,fWidth,1,4*fWidth,0,0,true,Cache^.OutputScale);

   end;

   GPU.RecordKernel(Normalize,[State,OutputNorm,fWeights.VectorInput,State,fWeights.VectorOutput],['width','weighted','epsilon'],
                    [fWidth,1,PPasLLMUInt32(@Epsilon)^],1);
  except
   GPU.EndKernelBatch(false);
   raise;
  end;
  GPU.EndKernelBatch(true);

  Context.ReadBuffer(fWeights.VectorOutput,0,pointer(aHidden),fWidth*SizeOf(TPasLLMFloat));
  fWeights.CountResident(Tiles);
  result:=true;
 finally
  Context.Lock.Release;
 end;

end;

procedure TPasLLMGemma4Decoder.Step(const aToken,aPosition:TPasLLMInt32;const aRoPE:TPasLLMLanguagePosition;
                                    const aEmbedding:TPasLLMFloatDynamicArray;out aHidden:TPasLLMFloatDynamicArray);
var HFPrefix,GGUFPrefix:string;
    Hidden,Norm,Branch,Gate,Up,PerLayer,Lookup,Scale:TPasLLMFloatDynamicArray;
    Token,Layer,Index:TPasLLMInt32;
    LookupSize:TPasLLMInt64;
    Factor:TPasLLMDouble;

 function Name(const aHF,aGG:string):string;
 begin
  result:=Weight(HFPrefix+aHF+'.weight',GGUFPrefix+aGG+'.weight');
 end;

 procedure Normalize(var aValues:TPasLLMFloatDynamicArray;const aHF,aGG:string);
 begin
  GemmaNorm(aValues,fWeights.Read(Name(aHF,aGG)),fWidth,fEpsilon);
 end;

begin

 // Select the text row or the supplied image or audio embedding.
 if aPosition<>fLength then begin
  raise ERangeError.Create('Non-sequential Gemma 4 token position');
 end;
 Token:=aToken;
 if length(aEmbedding)>0 then begin
  Hidden:=copy(aEmbedding);
  Token:=0;
 end else begin
  Hidden:=fWeights.Slice(Weight('embed_tokens.weight','token_embd.weight'),TPasLLMInt64(Token)*fWidth,fWidth);
  Factor:=sqrt(fWidth);
  for Index:=0 to length(Hidden)-1 do begin
   Hidden[Index]:=Hidden[Index]*Factor;
  end;
 end;
 if length(Hidden)<>fWidth then begin
  raise EConvertError.Create('Invalid Gemma 4 input embedding');
 end;

 // Per-layer inputs combine the lookup row with a context projection of the actual embedding.
 if not assigned(fPerLayerNorm) then begin
  fPerLayerNorm:=fWeights.Read(Weight('per_layer_projection_norm.weight','per_layer_proj_norm.weight'));
  fOutputNorm:=fWeights.Read(Weight('norm.weight','output_norm.weight'));
 end;
 if (length(fPerLayerNorm)<>fPerLayer) or (length(fOutputNorm)<>fWidth) then begin
  raise EConvertError.Create('Invalid Gemma 4 input or output normalization shape');
 end;
 LookupSize:=TPasLLMInt64(fDepth)*fPerLayer;
 Lookup:=fWeights.Slice(Weight('embed_tokens_per_layer.weight','per_layer_token_embd.weight'),TPasLLMInt64(Token)*LookupSize,LookupSize);
 if length(Lookup)<>LookupSize then begin
  raise EConvertError.Create('Invalid Gemma 4 per-layer embedding');
 end;
 if DeviceLayers(aPosition,Lookup,Hidden) then begin
  aHidden:=Hidden;
  inc(fLength);
  exit;
 end;

 PerLayer:=fWeights.Linear(Weight('per_layer_model_projection.weight','per_layer_model_proj.weight'),Hidden);
 Factor:=1.0/sqrt(fWidth);
 for Index:=0 to length(PerLayer)-1 do begin
  PerLayer[Index]:=PerLayer[Index]*Factor;
 end;
 GemmaNorm(PerLayer,fPerLayerNorm,fPerLayer,fEpsilon);
 if length(PerLayer)<>LookupSize then begin
  raise EConvertError.Create('Invalid Gemma 4 per-layer projection');
 end;

 Factor:=sqrt(fPerLayer);
 for Index:=0 to length(PerLayer)-1 do begin
  PerLayer[Index]:=(PerLayer[Index]+(Lookup[Index]*Factor))*0.7071067811865475;
 end;

 for Layer:=0 to fDepth-1 do begin

  // Add the attention output to the running hidden state.
  HFPrefix:='layers.'+IntToStr(Layer)+'.';
  GGUFPrefix:='blk.'+IntToStr(Layer)+'.';
  Norm:=copy(Hidden);
  Normalize(Norm,'input_layernorm','attn_norm');
  Branch:=Attend(Layer,aPosition,Norm);
  Normalize(Branch,'post_attention_layernorm','post_attention_norm');
  GemmaResidual(Hidden,Branch);

  // Apply the gated MLP and restore the residual.
  Norm:=copy(Hidden);
  Normalize(Norm,'pre_feedforward_layernorm','ffn_norm');
  Gate:=fWeights.Linear(Name('mlp.gate_proj','ffn_gate'),Norm);
  Up:=fWeights.Linear(Name('mlp.up_proj','ffn_up'),Norm);
  for Index:=0 to length(Gate)-1 do begin
   Gate[Index]:=GemmaGELU(Gate[Index])*Up[Index];
  end;
  Branch:=fWeights.Linear(Name('mlp.down_proj','ffn_down'),Gate);
  Normalize(Branch,'post_feedforward_layernorm','post_ffw_norm');
  GemmaResidual(Hidden,Branch);

  // Mix the layer-specific embedding before applying the learned output scale.
  Gate:=fWeights.Linear(Name('per_layer_input_gate','inp_gate'),Hidden);
  if length(Gate)<>fPerLayer then begin
   raise EConvertError.Create('Invalid Gemma 4 per-layer input gate');
  end;
  for Index:=0 to fPerLayer-1 do begin
   Gate[Index]:=GemmaGELU(Gate[Index])*PerLayer[(Layer*fPerLayer)+Index];
  end;
  Branch:=fWeights.Linear(Name('per_layer_projection','proj'),Gate);
  Normalize(Branch,'post_per_layer_input_norm','post_norm');
  GemmaResidual(Hidden,Branch);

  Scale:=fWeights.Read(Weight(HFPrefix+'layer_scalar',GGUFPrefix+'layer_output_scale.weight'));
  for Index:=0 to fWidth-1 do begin
   Hidden[Index]:=Hidden[Index]*Scale[0];
  end;
 end;

 GemmaNorm(Hidden,fOutputNorm,fWidth,fEpsilon);
 aHidden:=Hidden;
 inc(fLength);

end;

function TPasLLMGemma4Decoder.Logits(const aHidden:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var Name:string;
    Cap:TPasLLMDouble;
    Parameter:TPasLLMFloat;
    GPU:TPasLLMBackendGPU;
    Context:TPasLLMGPUContext;
    Matrix:TPasLLMPackedMatrix;
    Raw:TPasLLMGPUBuffer;
    Project,Softcap:TPasLLMGPUKernel;
    Index:TPasLLMSizeInt;
begin

 Name:=GemmaName(fWeights,'lm_head.weight','output.weight');
 if not fWeights.Has(Name) then begin
  Name:=Weight('embed_tokens.weight','token_embd.weight');
 end;
 Cap:=TPasJSON.GetNumber(fConfig.Properties['final_logit_softcapping'],30.0);
 GPU:=fWeights.DeviceForLayer(Name);
 Matrix:=fWeights.CachedMatrix(Name);
 if (Cap>0.0) and assigned(GPU) and assigned(Matrix) and (Matrix.Width=length(aHidden)) and (not Matrix.PermutedHeads) then begin
  // Apply softcapping directly to the resident vocabulary projection before reading logits for the sampler.
  Context:=GPU.GPUContext;
  Context.Lock.Acquire;
  try
   result:=nil;
   SetLength(result,Matrix.Rows);
   fWeights.PrepareVectors(Context,aHidden,result);
   Raw:=fWeights.Scratch(Context,2,Matrix.Rows);
   Project:=Matrix.ProjectionKernel(Context);
   Softcap:=Context.GetKernel('unary',['operation'],[2]);
   Parameter:=Cap;
   GPU.BeginKernelBatch;
   try
    Matrix.RecordProjection(GPU,Project,fWeights.VectorInput,Raw);
    GPU.RecordKernel(Softcap,[Raw,fWeights.VectorOutput],['rows','count','aCount1','aCount2','yCount1','yCount2','parameter'],
                     [1,Matrix.Rows,1,1,1,1,PPasLLMUInt32(@Parameter)^],min(65535,(Matrix.Rows+255) div 256));
   except
    GPU.EndKernelBatch(false);
    raise;
   end;
   GPU.EndKernelBatch(true);
   Context.ReadBuffer(fWeights.VectorOutput,0,pointer(result),length(result)*SizeOf(TPasLLMFloat));
   fWeights.CountResident(length(Matrix.Tiles));
   exit;
  finally
   Context.Lock.Release;
  end;
 end;

 result:=fWeights.Linear(Name,aHidden);
 if Cap>0.0 then begin
  for Index:=0 to length(result)-1 do begin
   result[Index]:=Cap*tanh(result[Index]/Cap);
  end;
 end;

end;

function TPasLLMGemma4Decoder.EncodeImage(const aImage:TPasLLMLanguageImage):TPasLLMLanguageImageTokens;
begin
 result:=Gemma4Image(fWeights,fRootConfig.Properties['vision_config'] as TPasJSONItemObject,aImage);
end;

function TPasLLMGemma4Decoder.EncodeAudio(const aAudio:TPasLLMLanguageAudio):TPasLLMFloatDynamicArray;
begin
 result:=Gemma4Audio(fWeights,fRootConfig.Properties['audio_config'] as TPasJSONItemObject,aAudio);
end;

end.
