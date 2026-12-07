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
unit PasLLM.Loader.SafeTensors;
{$i PasLLM.inc}

interface

uses SysUtils,
     Classes,
     Math,
     PasLLM.Collections,
     PasJSON,
     PasLLM.Types,
     PasLLM.Tensor,
     PasLLM.SafeTensors,
     PasLLM.Loader.Native;

type { TPasLLMHuggingFaceTensorSource }
     // Values of a Hugging Face tensor, widened to F32 and optionally permuted from the half split rotary layout of
     // Hugging Face into the interleaved layout of the native format
     TPasLLMHuggingFaceTensorSource=class(TPasLLMNativeTensorSource)
      private
       fTensor:TPasLLMSafeTensorsTensor; // Source tensor
       fCountHeads:TPasLLMInt32; // Heads of a rotary permutation, 0 for none
       fRotaryDim:TPasLLMInt32; // Rotary dimension of a rotary permutation
      public
       constructor Create(const aTensor:TPasLLMSafeTensorsTensor;const aCountHeads,aRotaryDim:TPasLLMInt32); reintroduce;
       destructor Destroy; override;
       procedure Produce(var aValues:TPasLLMFloatDynamicArray); override;
     end;

     TPasLLMSafeTensorsList=array of TPasLLMSafeTensors;

     { TPasLLMHuggingFaceConverter }

     // Converts a Hugging Face model directory (config.json, tokenizer.json, safetensors files, sharded or not) into the
     // native format, the same way as tools/convert.py does for the supported architectures
     TPasLLMHuggingFaceConverter=class
      private
       fDirectory:TPasLLMUTF8String; // Model directory with trailing delimiter
       fDataType:TPasLLMTensorDataType; // Quantization type of the matrices
       fConfig:TPasJSONItemObject; // config.json
       fConfigItem:TPasJSONItem; // Owner of fConfig
       fTokenizerItem:TPasJSONItem; // tokenizer.json
       fTokenizerConfigItem:TPasJSONItem; // tokenizer_config.json, nil when missing
       fShards:TPasLLMSafeTensorsList; // Opened safetensors files
       fArchitecture:TPasLLMUTF8String; // Architecture name of the native format
       fWriter:TPasLLMNativeModelWriter; // Output
       fPrefix:TPasLLMUTF8String; // Prefix of the model tensor names, empty for bare models without a language model head
       function LoadJSON(const aFileName:TPasLLMUTF8String):TPasJSONItem;
       function ConfigItem(const aKey:TPasLLMUTF8String):TPasJSONItem;
       function ConfigInteger(const aKey:TPasLLMUTF8String;const aDefault:TPasLLMInt64):TPasLLMInt64;
       function ConfigFloat(const aKey:TPasLLMUTF8String;const aDefault:TPasLLMDouble):TPasLLMDouble;
       function HasConfig(const aKey:TPasLLMUTF8String):Boolean;
       function FindTensor(const aName:TPasLLMUTF8String):TPasLLMSafeTensorsTensor;
       function RequireTensor(const aName:TPasLLMUTF8String):TPasLLMSafeTensorsTensor;
       procedure OpenShards;
       procedure BuildMetaData;
       procedure BuildTokenizer;
       procedure AddMatrix(const aName,aSourceName:TPasLLMUTF8String;const aCountHeads,aRotaryDim:TPasLLMInt32);
       procedure AddVector(const aName,aSourceName:TPasLLMUTF8String;const aCountHeads,aRotaryDim:TPasLLMInt32);
       procedure BuildTensors;
      public
       constructor Create(const aDirectory:TPasLLMUTF8String;const aDataType:TPasLLMTensorDataType); reintroduce;
       destructor Destroy; override;
       class function IsModelDirectory(const aPath:TPasLLMUTF8String):Boolean; static;
       class function PythonFloat(const aValue:TPasLLMDouble):TPasLLMUTF8String; static;
       class function JSONValueToPython(const aItem:TPasJSONItem):TPasLLMUTF8String; static;
       procedure Convert(const aOutputFileName:TPasLLMUTF8String);
      public
       property Architecture:TPasLLMUTF8String read fArchitecture;
       property Writer:TPasLLMNativeModelWriter read fWriter;
     end;

implementation

type TArchitectureMapping=record
      HuggingFaceName:TPasLLMUTF8String;
      Name:TPasLLMUTF8String;
     end;

const ArchitectureMappings:array[0..7] of TArchitectureMapping=
       (
        (HuggingFaceName:'LlamaForCausalLM';Name:'llama'),
        (HuggingFaceName:'MistralForCausalLM';Name:'mistral'),
        (HuggingFaceName:'MixtralForCausalLM';Name:'mixtral'),
        (HuggingFaceName:'Qwen2ForCausalLM';Name:'qwen2'),
        (HuggingFaceName:'Qwen3ForCausalLM';Name:'qwen3'),
        (HuggingFaceName:'Qwen3MoeForCausalLM';Name:'qwen3moe'),
        (HuggingFaceName:'SmolLM3ForCausalLM';Name:'smollm3'),
        (HuggingFaceName:'Qwen3Model';Name:'qwen3')
       );

{ TPasLLMHuggingFaceTensorSource }

constructor TPasLLMHuggingFaceTensorSource.Create(const aTensor:TPasLLMSafeTensorsTensor;const aCountHeads,aRotaryDim:TPasLLMInt32);
begin
 inherited Create;
 fTensor:=aTensor;
 fCountHeads:=aCountHeads;
 fRotaryDim:=aRotaryDim;
end;

destructor TPasLLMHuggingFaceTensorSource.Destroy;
begin
 fTensor:=nil;
 inherited Destroy;
end;

// Within each head, row 2i takes row i and row 2i+1 takes row i+RotaryDim/2 of the rotary part; the remaining rows
// stay where they are
procedure TPasLLMHuggingFaceTensorSource.Produce(var aValues:TPasLLMFloatDynamicArray);
var CountRows,CountColumns,HeadDim,HalfRotaryDim,HeadIndex,RowIndex:TPasLLMSizeInt;
    Values,HeadRows:TPasLLMFloatDynamicArray;
    HeadBase:TPasLLMSizeInt;
begin
 Values:=fTensor.ReadAsFloats;
 if fCountHeads>0 then begin

  // Rows of the head dimension, each row with all columns of a matrix or a single value of a vector
  if length(fTensor.Shape)>1 then begin
   CountRows:=fTensor.Shape[0];
   CountColumns:=length(Values) div CountRows;
  end else begin
   CountRows:=length(Values);
   CountColumns:=1;
  end;
  HeadDim:=CountRows div fCountHeads;
  HalfRotaryDim:=fRotaryDim shr 1;
  if ((HeadDim*fCountHeads)<>CountRows) or (fRotaryDim>HeadDim) then begin
   raise EPasLLMLoader.Create('Tensor "'+fTensor.Name+'" does not split into '+IntToStr(fCountHeads)+' heads');
  end;

  HeadRows:=nil;
  try
   SetLength(HeadRows,HeadDim*CountColumns);
   for HeadIndex:=0 to fCountHeads-1 do begin
    HeadBase:=(HeadIndex*HeadDim)*CountColumns;
    Move(Values[HeadBase],HeadRows[0],(HeadDim*CountColumns)*SizeOf(TPasLLMFloat));
    for RowIndex:=0 to HalfRotaryDim-1 do begin
     Move(HeadRows[RowIndex*CountColumns],Values[HeadBase+((RowIndex*2)*CountColumns)],CountColumns*SizeOf(TPasLLMFloat));
     Move(HeadRows[(HalfRotaryDim+RowIndex)*CountColumns],Values[HeadBase+(((RowIndex*2)+1)*CountColumns)],CountColumns*SizeOf(TPasLLMFloat));
    end;
   end;
  finally
   HeadRows:=nil;
  end;

 end;
 aValues:=Values;
end;

{ TPasLLMHuggingFaceConverter }

constructor TPasLLMHuggingFaceConverter.Create(const aDirectory:TPasLLMUTF8String;const aDataType:TPasLLMTensorDataType);
begin
 inherited Create;
 fDirectory:=IncludeTrailingPathDelimiter(aDirectory);
 fDataType:=aDataType;
 fConfig:=nil;
 fConfigItem:=nil;
 fTokenizerItem:=nil;
 fTokenizerConfigItem:=nil;
 fShards:=nil;
 fArchitecture:='';
 fWriter:=TPasLLMNativeModelWriter.Create;
 fPrefix:='model.';
end;

destructor TPasLLMHuggingFaceConverter.Destroy;
var Index:TPasLLMInt32;
begin
 FreeAndNil(fWriter);
 for Index:=0 to length(fShards)-1 do begin
  FreeAndNil(fShards[Index]);
 end;
 fShards:=nil;
 FreeAndNil(fTokenizerConfigItem);
 FreeAndNil(fTokenizerItem);
 FreeAndNil(fConfigItem);
 fConfig:=nil;
 inherited Destroy;
end;

class function TPasLLMHuggingFaceConverter.IsModelDirectory(const aPath:TPasLLMUTF8String):Boolean;
begin
 result:=DirectoryExists(String(aPath)) and FileExists(String(IncludeTrailingPathDelimiter(aPath)+'config.json'));
end;

// Text of a float as Python prints it in the cases that occur in configurations: integral values with ".0", others in
// the shortest form that reads back to the same double
class function TPasLLMHuggingFaceConverter.PythonFloat(const aValue:TPasLLMDouble):TPasLLMUTF8String;
var Digits:TPasLLMInt32;
begin
 if (Frac(aValue)=0.0) and (abs(aValue)<1e16) then begin
  result:=TPasLLMUTF8String(IntToStr(Trunc(aValue)))+'.0';
 end else begin
  result:='';
  for Digits:=1 to 17 do begin
   result:=TPasLLMUTF8String(FloatToStrF(aValue,ffGeneral,Digits,0,TFormatSettings.Invariant));
   if StrToFloat(String(result),TFormatSettings.Invariant)=aValue then begin
    break;
   end;
  end;
  result:=TPasLLMUTF8String(LowerCase(String(result)));
 end;
end;

// Text of a JSON value as str() of the corresponding Python value
class function TPasLLMHuggingFaceConverter.JSONValueToPython(const aItem:TPasJSONItem):TPasLLMUTF8String;
var Index:TPasLLMInt32;
    Value:TPasLLMDouble;
begin
 if not assigned(aItem) then begin
  result:='None';
 end else if aItem is TPasJSONItemBoolean then begin
  if TPasJSONItemBoolean(aItem).Value then begin
   result:='True';
  end else begin
   result:='False';
  end;
 end else if aItem is TPasJSONItemNumber then begin
  Value:=TPasJSONItemNumber(aItem).Value;
  if (Frac(Value)=0.0) and (abs(Value)<1e15) then begin
   result:=TPasLLMUTF8String(IntToStr(Trunc(Value)));
  end else begin
   result:=PythonFloat(Value);
  end;
 end else if aItem is TPasJSONItemString then begin
  result:=TPasJSONItemString(aItem).Value;
 end else if aItem is TPasJSONItemArray then begin
  result:='[';
  for Index:=0 to TPasJSONItemArray(aItem).Count-1 do begin
   if Index>0 then begin
    result:=result+', ';
   end;
   if TPasJSONItemArray(aItem).Items[Index] is TPasJSONItemString then begin
    result:=result+''''+TPasJSONItemString(TPasJSONItemArray(aItem).Items[Index]).Value+'''';
   end else begin
    result:=result+JSONValueToPython(TPasJSONItemArray(aItem).Items[Index]);
   end;
  end;
  result:=result+']';
 end else begin
  result:=TPasJSON.Stringify(aItem);
 end;
end;

function TPasLLMHuggingFaceConverter.LoadJSON(const aFileName:TPasLLMUTF8String):TPasJSONItem;
var Stream:TFileStream;
begin
 Stream:=TFileStream.Create(String(aFileName),fmOpenRead or fmShareDenyWrite);
 try
  result:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
 finally
  FreeAndNil(Stream);
 end;
end;

function TPasLLMHuggingFaceConverter.ConfigItem(const aKey:TPasLLMUTF8String):TPasJSONItem;
begin
 result:=fConfig.Properties[aKey];
 if assigned(result) and (result is TPasJSONItemNull) then begin
  result:=nil;
 end;
end;

function TPasLLMHuggingFaceConverter.ConfigInteger(const aKey:TPasLLMUTF8String;const aDefault:TPasLLMInt64):TPasLLMInt64;
begin
 result:=TPasJSON.GetInt64(ConfigItem(aKey),aDefault);
end;

function TPasLLMHuggingFaceConverter.ConfigFloat(const aKey:TPasLLMUTF8String;const aDefault:TPasLLMDouble):TPasLLMDouble;
begin
 result:=TPasJSON.GetNumber(ConfigItem(aKey),aDefault);
end;

function TPasLLMHuggingFaceConverter.HasConfig(const aKey:TPasLLMUTF8String):Boolean;
begin
 result:=assigned(ConfigItem(aKey));
end;

// Tensor by its name in the layout with "model." prefix, which bare models store without the prefix
function TPasLLMHuggingFaceConverter.FindTensor(const aName:TPasLLMUTF8String):TPasLLMSafeTensorsTensor;
var Index:TPasLLMInt32;
    Name:TPasLLMUTF8String;
begin
 result:=nil;
 if (length(fPrefix)=0) and (Copy(aName,1,6)='model.') then begin
  Name:=Copy(aName,7,length(aName));
 end else begin
  Name:=aName;
 end;

 // Resolve the tensor name across the open shards.
 for Index:=0 to length(fShards)-1 do begin
  result:=fShards[Index].Find(Name);
  if assigned(result) then begin
   break;
  end;
 end;
end;

function TPasLLMHuggingFaceConverter.RequireTensor(const aName:TPasLLMUTF8String):TPasLLMSafeTensorsTensor;
begin
 result:=FindTensor(aName);
 if not assigned(result) then begin
  raise EPasLLMLoader.Create('Tensor "'+aName+'" missing in '+fDirectory);
 end;
end;

// All safetensors files of the directory, the shards of an index or a single file
procedure TPasLLMHuggingFaceConverter.OpenShards;
var SearchRecord:TSearchRec;
    Names:TStringList;
    Index:TPasLLMInt32;
begin
 Names:=TStringList.Create;
 try
  Names.Sorted:=true;
  if FindFirst(String(fDirectory)+'*.safetensors',faAnyFile,SearchRecord)=0 then begin
   try
    repeat
     Names.Add(SearchRecord.Name);
    until FindNext(SearchRecord)<>0;
   finally
    FindClose(SearchRecord);
   end;
  end;
  if Names.Count=0 then begin
   raise EPasLLMLoader.Create('No safetensors files in '+fDirectory);
  end;
  SetLength(fShards,Names.Count);
  for Index:=0 to Names.Count-1 do begin
   fShards[Index]:=nil;
  end;

  // Open each validated checkpoint shard.
  for Index:=0 to Names.Count-1 do begin
   fShards[Index]:=TPasLLMSafeTensors.Create;
   fShards[Index].LoadFromFile(fDirectory+TPasLLMUTF8String(Names[Index]));
  end;
 finally
  FreeAndNil(Names);
 end;
end;

procedure TPasLLMHuggingFaceConverter.BuildMetaData;
var HeadDim,CountLayers,MaximumSequenceLength,SlidingWindow,Interval:TPasLLMInt64;
    LayerIndex:TPasLLMInt32;
    Item,LayerTypes:TPasJSONItem;
    Text,TypeName:TPasLLMUTF8String;
    Activation:TPasLLMUTF8String;
begin

 // Base configuration
 fWriter.SetMetaData('palm','true');
 fWriter.SetMetaData('pasllm','true');
 fWriter.SetMetaData('arch',fArchitecture);
 fWriter.SetMetaData('dtype',TPasLLMUTF8String(UpperCase(String(TPasLLMNativeModelWriter.DataTypeName(fDataType)))));
 fWriter.SetMetaData('dim',IntToStr(ConfigInteger('hidden_size',0)));
 fWriter.SetMetaData('hidden_dim',IntToStr(ConfigInteger('intermediate_size',0)));
 if (fArchitecture='mixtral') or (fArchitecture='qwen3moe') then begin
  if HasConfig('moe_intermediate_size') then begin
   fWriter.SetMetaData('expert_hidden_dim',IntToStr(ConfigInteger('moe_intermediate_size',0)));
  end else begin
   fWriter.SetMetaData('expert_hidden_dim',IntToStr(ConfigInteger('intermediate_size',0)));
  end;
 end;

 // Derive the head dimension from the hidden width and attention layout.
 HeadDim:=ConfigInteger('head_dim',ConfigInteger('hidden_size',0) div ConfigInteger('num_attention_heads',1));
 CountLayers:=ConfigInteger('num_hidden_layers',0);
 if (CountLayers<0) or (CountLayers>High(TPasLLMInt32)) then begin
  raise EPasLLMLoader.Create('Invalid layer count '+IntToStr(CountLayers));
 end;
 MaximumSequenceLength:=ConfigInteger('max_position_embeddings',0);
 fWriter.SetMetaData('head_dim',IntToStr(HeadDim));
 fWriter.SetMetaData('n_layers',IntToStr(CountLayers));
 fWriter.SetMetaData('n_heads',IntToStr(ConfigInteger('num_attention_heads',0)));
 fWriter.SetMetaData('n_kv_heads',IntToStr(ConfigInteger('num_key_value_heads',ConfigInteger('num_attention_heads',0))));
 fWriter.SetMetaData('vocab_size',IntToStr(ConfigInteger('vocab_size',0)));
 fWriter.SetMetaData('max_seq_len',IntToStr(MaximumSequenceLength));
 if (fArchitecture='qwen2') or (fArchitecture='qwen3') or (fArchitecture='qwen3moe') then begin
  fWriter.SetMetaData('bos_token_id','-1');
 end else begin
  fWriter.SetMetaData('bos_token_id',JSONValueToPython(ConfigItem('bos_token_id')));
 end;
 fWriter.SetMetaData('eos_token_id',JSONValueToPython(ConfigItem('eos_token_id')));
 if HasConfig('rope_theta') then begin
  fWriter.SetMetaData('rope_theta',JSONValueToPython(ConfigItem('rope_theta')));
 end else begin
  fWriter.SetMetaData('rope_theta','10000.0');
 end;
 fWriter.SetMetaData('rotary_dim',IntToStr(Trunc(HeadDim*ConfigFloat('partial_rotary_factor',1.0))));
 fWriter.SetMetaData('norm_eps',JSONValueToPython(ConfigItem('rms_norm_eps')));
 fWriter.SetMetaData('norm_type','rmsnorm');

 // Optional switches of the configuration
 if HasConfig('attention_bias') then begin
  fWriter.SetMetaData('attention_bias',JSONValueToPython(ConfigItem('attention_bias')));
 end;
 if HasConfig('attention_dropout') then begin
  fWriter.SetMetaData('attention_dropout',PythonFloat(ConfigFloat('attention_dropout',0.0)));
 end;
 if HasConfig('qk_norm') then begin
  fWriter.SetMetaData('qk_norm',JSONValueToPython(ConfigItem('qk_norm')));
 end;
 if HasConfig('attn_logit_softcapping') then begin
  fWriter.SetMetaData('attn_logit_softcapping',PythonFloat(ConfigFloat('attn_logit_softcapping',0.0)));
 end;
 if HasConfig('final_logit_softcapping') then begin
  fWriter.SetMetaData('final_logit_softcapping',PythonFloat(ConfigFloat('final_logit_softcapping',0.0)));
 end;

 // Activation
 if HasConfig('hidden_act') then begin
  Activation:=TPasJSON.GetString(ConfigItem('hidden_act'),'');
 end else begin
  Activation:=TPasJSON.GetString(ConfigItem('hidden_activation'),'');
 end;

 // Normalize the activation names used by checkpoint configurations.
 if (Activation='gelu_pytorch_tanh') or (Activation='gelu_pytorch') or (Activation='gelu_tanh') then begin
  Activation:='gelu';
 end;
 if not ((Activation='gelu') or (Activation='silu') or (Activation='xielu') or (Activation='relu')) then begin
  raise EPasLLMLoader.Create('Unsupported activation "'+Activation+'"');
 end;
 fWriter.SetMetaData('act_type',Activation);
 if HasConfig('query_pre_attn_scalar') then begin
  fWriter.SetMetaData('query_pre_attn_scalar',PythonFloat(ConfigFloat('query_pre_attn_scalar',0.0)));
 end;

 // Sliding window layers
 LayerTypes:=ConfigItem('layer_types');
 if assigned(LayerTypes) and (LayerTypes is TPasJSONItemArray) then begin
  SlidingWindow:=ConfigInteger('sliding_window',MaximumSequenceLength);
  if (SlidingWindow<1) or (SlidingWindow>MaximumSequenceLength) then begin
   SlidingWindow:=MaximumSequenceLength;
  end;
  Text:='[';
  for LayerIndex:=0 to CountLayers-1 do begin
   if LayerIndex<TPasJSONItemArray(LayerTypes).Count then begin
    TypeName:=TPasJSON.GetString(TPasJSONItemArray(LayerTypes).Items[LayerIndex],'full_attention');
   end else begin
    TypeName:='full_attention';
   end;
   if (TypeName='none') or (TypeName='no_attention') then begin
    TypeName:='no_attention';
   end else if TypeName<>'sliding_attention' then begin
    TypeName:='full_attention';
   end;
   if LayerIndex>0 then begin
    Text:=Text+', ';
   end;
   Text:=Text+''''+TypeName+'''';
  end;
  fWriter.SetMetaData('attention_types',Text+']');
  Text:='[';
  for LayerIndex:=0 to CountLayers-1 do begin
   if LayerIndex>0 then begin
    Text:=Text+', ';
   end;
   if TPasJSON.GetString(TPasJSONItemArray(LayerTypes).Items[Min(LayerIndex,TPasJSONItemArray(LayerTypes).Count-1)],'')='sliding_attention' then begin
    Text:=Text+TPasLLMUTF8String(IntToStr(SlidingWindow));
   end else begin
    Text:=Text+TPasLLMUTF8String(IntToStr(MaximumSequenceLength));
   end;
  end;
  fWriter.SetMetaData('sliding_window_sizes',Text+']');
 end;

 // Architecture specific switches
 if (fArchitecture='qwen3') or (fArchitecture='qwen3moe') then begin
  fWriter.SetMetaData('qk_rmsnorm','true');
 end;
 if HasConfig('post_norm') then begin
  fWriter.SetMetaData('post_norm',JSONValueToPython(ConfigItem('post_norm')));
 end;

 // Read architecture-specific routing and attention options.
 if fArchitecture='mixtral' then begin
  fWriter.SetMetaData('n_experts',IntToStr(ConfigInteger('num_local_experts',0)));
  fWriter.SetMetaData('n_experts_active',IntToStr(ConfigInteger('num_experts_per_tok',0)));
 end else if fArchitecture='qwen3moe' then begin
  fWriter.SetMetaData('n_experts',IntToStr(ConfigInteger('num_experts',0)));
  fWriter.SetMetaData('n_experts_active',IntToStr(ConfigInteger('num_experts_per_tok',0)));
 end;
 if fArchitecture='smollm3' then begin
  Item:=ConfigItem('no_rope_layers');
  if assigned(Item) and (Item is TPasJSONItemArray) and (TPasJSONItemArray(Item).Count>0) then begin
   fWriter.SetMetaData('no_rope_layers',JSONValueToPython(Item));
  end else if HasConfig('no_rope_layer_interval') then begin
   Interval:=Max(1,ConfigInteger('no_rope_layer_interval',4));
   Text:='[';
   for LayerIndex:=0 to CountLayers-1 do begin
    if LayerIndex>0 then begin
     Text:=Text+', ';
    end;
    if (LayerIndex mod Interval)=0 then begin
     Text:=Text+'0';
    end else begin
     Text:=Text+'1';
    end;
   end;
   fWriter.SetMetaData('no_rope_layers',Text+']');
  end else begin
   fWriter.SetMetaData('no_rope_layers','None');
  end;
 end;

end;

procedure TPasLLMHuggingFaceConverter.BuildTokenizer;
type TTokenIDs=TPasLLMStringHashMap<TPasLLMInt64>;
var ModelItem,VocabularyItem,MergesItem,AddedItem,Item:TPasJSONItem;
    Vocabulary,Model:TPasJSONItemObject;
    TokenIDs:TTokenIDs;
    Tokens:TPasLLMUTF8StringDynamicArray;
    Scores:TPasLLMFloatDynamicArray;
    CountTokens,TokenID,SplitPosition:TPasLLMInt64;
    Index:TPasLLMSizeInt;
    ByteLevel:Boolean;
    Text,Left,Right:TPasLLMUTF8String;
    ChatTemplateFileName:TPasLLMUTF8String;
    Stream:TFileStream;
    ChatTemplate:TPasLLMRawByteString;
begin

 if not (assigned(fTokenizerItem) and (fTokenizerItem is TPasJSONItemObject)) then begin
  raise EPasLLMLoader.Create('Invalid tokenizer.json in '+fDirectory);
 end;

 // Resolve the tokenizer model before indexing its vocabulary.
 ModelItem:=TPasJSONItemObject(fTokenizerItem).Properties['model'];
 if not (assigned(ModelItem) and (ModelItem is TPasJSONItemObject)) then begin
  raise EPasLLMLoader.Create('tokenizer.json without model in '+fDirectory);
 end;
 Model:=TPasJSONItemObject(ModelItem);
 VocabularyItem:=Model.Properties['vocab'];
 if not (assigned(VocabularyItem) and (VocabularyItem is TPasJSONItemObject)) then begin
  raise EPasLLMLoader.Create('tokenizer.json without vocabulary in '+fDirectory);
 end;
 Vocabulary:=TPasJSONItemObject(VocabularyItem);
 ByteLevel:=not TPasJSON.GetBoolean(Model.Properties['byte_fallback'],false);

 // Tokens by id, from the vocabulary and the added tokens
 CountTokens:=ConfigInteger('vocab_size',0);
 if (CountTokens<0) or (CountTokens>(High(TPasLLMSizeInt) div SizeOf(TPasLLMUTF8String))) or
    (CountTokens>(High(TPasLLMSizeInt) div SizeOf(TPasLLMFloat))) then begin
  raise EPasLLMLoader.Create('Vocabulary exceeds addressable memory');
 end;
 Tokens:=nil;
 Scores:=nil;
 SetLength(Tokens,CountTokens);
 SetLength(Scores,CountTokens);
 for Index:=0 to CountTokens-1 do begin
  Tokens[Index]:='';
  Scores[Index]:=0.0;
 end;
 TokenIDs:=TTokenIDs.Create(-1);
 for Index:=0 to Vocabulary.Count-1 do begin
  TokenID:=TPasJSON.GetInt64(Vocabulary.Values[Index],-1);
  TokenIDs.Add(Vocabulary.Keys[Index],TokenID);
  if (TokenID>=0) and (TokenID<CountTokens) then begin
   Tokens[TokenID]:=Vocabulary.Keys[Index];
  end;
 end;

 // Merge the tokenizer's additional tokens into the vocabulary.
 AddedItem:=TPasJSONItemObject(fTokenizerItem).Properties['added_tokens'];
 if assigned(AddedItem) and (AddedItem is TPasJSONItemArray) then begin
  for Index:=0 to TPasJSONItemArray(AddedItem).Count-1 do begin
   Item:=TPasJSONItemArray(AddedItem).Items[Index];
   if assigned(Item) and (Item is TPasJSONItemObject) then begin
    TokenID:=TPasJSON.GetInt64(TPasJSONItemObject(Item).Properties['id'],-1);
    if (TokenID>=0) and (TokenID<CountTokens) then begin
     Tokens[TokenID]:=TPasJSON.GetString(TPasJSONItemObject(Item).Properties['content'],'');
    end;
   end;
  end;
 end;

 // Scores are the negative merge rank, so that earlier merges are preferred
 MergesItem:=Model.Properties['merges'];
 if assigned(MergesItem) and (MergesItem is TPasJSONItemArray) then begin
  for Index:=0 to TPasJSONItemArray(MergesItem).Count-1 do begin
   Item:=TPasJSONItemArray(MergesItem).Items[Index];
   if Item is TPasJSONItemArray then begin
    Left:=TPasJSON.GetString(TPasJSONItemArray(Item).Items[0],'');
    Right:=TPasJSON.GetString(TPasJSONItemArray(Item).Items[1],'');
   end else begin
    Text:=TPasJSON.GetString(Item,'');
    SplitPosition:=Pos(' ',String(Text));
    Left:=Copy(Text,1,SplitPosition-1);
    Right:=Copy(Text,SplitPosition+1,length(Text));
   end;
   if TokenIDs.TryGet(Left+Right,TokenID) then begin
    if (TokenID>=0) and (TokenID<CountTokens) and (Scores[TokenID]=0.0) then begin
     Scores[TokenID]:=-(1+Index);
    end;
   end;
  end;
 end;
 FreeAndNil(TokenIDs);

 // Token bytes: byte-level tokenizers map code points back to bytes, others turn the SentencePiece space into a space
 for Index:=0 to CountTokens-1 do begin
  Tokens[Index]:=TPasLLMNativeModelWriter.TokenBytes(Tokens[Index],ByteLevel);
 end;
 fWriter.AddTokenizer(Tokens,Scores);

 // Chat template and special tokens of tokenizer_config.json, chat_template.jinja takes precedence
 if assigned(fTokenizerConfigItem) and (fTokenizerConfigItem is TPasJSONItemObject) then begin
  Item:=TPasJSONItemObject(fTokenizerConfigItem).Properties['chat_template'];
  if assigned(Item) and (Item is TPasJSONItemString) then begin
   fWriter.SetMetaData('chat_template',TPasJSONItemString(Item).Value);
  end;
  Item:=TPasJSONItemObject(fTokenizerConfigItem).Properties['bos_token'];
  if assigned(Item) and (Item is TPasJSONItemString) then begin
   fWriter.SetMetaData('bos_token',TPasJSONItemString(Item).Value);
  end else if assigned(Item) and (Item is TPasJSONItemObject) then begin
   fWriter.SetMetaData('bos_token',TPasJSON.GetString(TPasJSONItemObject(Item).Properties['content'],''));
  end;
  Item:=TPasJSONItemObject(fTokenizerConfigItem).Properties['eos_token'];
  if assigned(Item) and (Item is TPasJSONItemString) then begin
   fWriter.SetMetaData('eos_token',TPasJSONItemString(Item).Value);
  end else if assigned(Item) and (Item is TPasJSONItemObject) then begin
   fWriter.SetMetaData('eos_token',TPasJSON.GetString(TPasJSONItemObject(Item).Properties['content'],''));
  end;
 end;

 // Load the standalone chat template when available.
 ChatTemplateFileName:=fDirectory+'chat_template.jinja';
 if FileExists(String(ChatTemplateFileName)) then begin
  Stream:=TFileStream.Create(String(ChatTemplateFileName),fmOpenRead or fmShareDenyWrite);
  try
   ChatTemplate:='';
   SetLength(ChatTemplate,Stream.Size);
   if Stream.Size>0 then begin
    Stream.ReadBuffer(ChatTemplate[1],Stream.Size);
   end;
   fWriter.SetMetaData('chat_template',TPasLLMUTF8String(ChatTemplate));
  finally
   FreeAndNil(Stream);
  end;
 end;

end;

procedure TPasLLMHuggingFaceConverter.AddMatrix(const aName,aSourceName:TPasLLMUTF8String;const aCountHeads,aRotaryDim:TPasLLMInt32);
var Tensor:TPasLLMSafeTensorsTensor;
begin
 Tensor:=RequireTensor(aSourceName);
 fWriter.AddTensor(aName,TPasLLMHuggingFaceTensorSource.Create(Tensor,aCountHeads,aRotaryDim),[Tensor.CountElements],fDataType);
end;

procedure TPasLLMHuggingFaceConverter.AddVector(const aName,aSourceName:TPasLLMUTF8String;const aCountHeads,aRotaryDim:TPasLLMInt32);
var Tensor:TPasLLMSafeTensorsTensor;
begin
 Tensor:=RequireTensor(aSourceName);
 fWriter.AddTensor(aName,TPasLLMHuggingFaceTensorSource.Create(Tensor,aCountHeads,aRotaryDim),[Tensor.CountElements],TPasLLMTensorDataType.F32);
end;

procedure TPasLLMHuggingFaceConverter.BuildTensors;
var LayerIndex,ExpertIndex,CountHeads,CountKeyValueHeads,RotaryDim,CountExperts:TPasLLMInt32;
    Prefix,ExpertPrefix:TPasLLMUTF8String;
    TieWordEmbeddings:Boolean;
begin

 CountHeads:=ConfigInteger('num_attention_heads',0);
 CountKeyValueHeads:=ConfigInteger('num_key_value_heads',CountHeads);
 RotaryDim:=StrToInt(String(fWriter.GetMetaData('rotary_dim','0')));

 AddMatrix('model.embed.weight','model.embed_tokens.weight',0,0);

 for LayerIndex:=0 to ConfigInteger('num_hidden_layers',0)-1 do begin

  Prefix:='model.layers.'+TPasLLMUTF8String(IntToStr(LayerIndex))+'.';

  // Attention, with queries and keys permuted into the interleaved rotary layout
  AddVector(Prefix+'attn.norm.weight',Prefix+'input_layernorm.weight',0,0);
  AddMatrix(Prefix+'attn.wq.weight',Prefix+'self_attn.q_proj.weight',CountHeads,RotaryDim);
  AddMatrix(Prefix+'attn.wk.weight',Prefix+'self_attn.k_proj.weight',CountKeyValueHeads,RotaryDim);
  AddMatrix(Prefix+'attn.wv.weight',Prefix+'self_attn.v_proj.weight',0,0);
  AddMatrix(Prefix+'attn.wo.weight',Prefix+'self_attn.o_proj.weight',0,0);
  if fArchitecture='qwen2' then begin
   AddVector(Prefix+'attn.wq.bias',Prefix+'self_attn.q_proj.bias',CountHeads,RotaryDim);
   AddVector(Prefix+'attn.wk.bias',Prefix+'self_attn.k_proj.bias',CountKeyValueHeads,RotaryDim);
   AddVector(Prefix+'attn.wv.bias',Prefix+'self_attn.v_proj.bias',0,0);
  end;
  if (fArchitecture='qwen3') or (fArchitecture='qwen3moe') then begin
   AddVector(Prefix+'attn.wq_norm.weight',Prefix+'self_attn.q_norm.weight',1,RotaryDim);
   AddVector(Prefix+'attn.wk_norm.weight',Prefix+'self_attn.k_norm.weight',1,RotaryDim);
  end;
  AddVector(Prefix+'mlp.norm.weight',Prefix+'post_attention_layernorm.weight',0,0);

  // Feed forward network, dense or one per expert
  if fArchitecture='mixtral' then begin
   CountExperts:=ConfigInteger('num_local_experts',0);
   AddMatrix(Prefix+'moegate.weight',Prefix+'block_sparse_moe.gate.weight',0,0);
   for ExpertIndex:=0 to CountExperts-1 do begin
    ExpertPrefix:=Prefix+'block_sparse_moe.experts.'+TPasLLMUTF8String(IntToStr(ExpertIndex))+'.';
    AddMatrix(Prefix+'mlp.experts.'+TPasLLMUTF8String(IntToStr(ExpertIndex))+'.w1.weight',ExpertPrefix+'w1.weight',0,0);
    AddMatrix(Prefix+'mlp.experts.'+TPasLLMUTF8String(IntToStr(ExpertIndex))+'.w2.weight',ExpertPrefix+'w2.weight',0,0);
    AddMatrix(Prefix+'mlp.experts.'+TPasLLMUTF8String(IntToStr(ExpertIndex))+'.w3.weight',ExpertPrefix+'w3.weight',0,0);
   end;
  end else if fArchitecture='qwen3moe' then begin
   CountExperts:=ConfigInteger('num_experts',0);
   AddMatrix(Prefix+'moegate.weight',Prefix+'mlp.gate.weight',0,0);
   for ExpertIndex:=0 to CountExperts-1 do begin
    ExpertPrefix:=Prefix+'mlp.experts.'+TPasLLMUTF8String(IntToStr(ExpertIndex))+'.';
    AddMatrix(ExpertPrefix+'w1.weight',ExpertPrefix+'gate_proj.weight',0,0);
    AddMatrix(ExpertPrefix+'w2.weight',ExpertPrefix+'down_proj.weight',0,0);
    AddMatrix(ExpertPrefix+'w3.weight',ExpertPrefix+'up_proj.weight',0,0);
   end;
  end else begin
   AddMatrix(Prefix+'mlp.w1.weight',Prefix+'mlp.gate_proj.weight',0,0);
   AddMatrix(Prefix+'mlp.w2.weight',Prefix+'mlp.down_proj.weight',0,0);
   AddMatrix(Prefix+'mlp.w3.weight',Prefix+'mlp.up_proj.weight',0,0);
  end;

 end;

 // Final normalization and an output matrix of its own unless tied to the embedding
 AddVector('model.norm.weight','model.norm.weight',0,0);
 TieWordEmbeddings:=TPasJSON.GetBoolean(ConfigItem('tie_word_embeddings'),false);
 if (not TieWordEmbeddings) and assigned(FindTensor('lm_head.weight')) then begin
  AddMatrix('model.output.weight','lm_head.weight',0,0);
 end;

end;

procedure TPasLLMHuggingFaceConverter.Convert(const aOutputFileName:TPasLLMUTF8String);
var ArchitecturesItem:TPasJSONItem;
    HuggingFaceArchitecture:TPasLLMUTF8String;
    Index:TPasLLMInt32;
begin

 // Configuration files
 fConfigItem:=LoadJSON(fDirectory+'config.json');
 if not (assigned(fConfigItem) and (fConfigItem is TPasJSONItemObject)) then begin
  raise EPasLLMLoader.Create('Invalid config.json in '+fDirectory);
 end;
 fConfig:=TPasJSONItemObject(fConfigItem);
 fTokenizerItem:=LoadJSON(fDirectory+'tokenizer.json');
 if FileExists(String(fDirectory+'tokenizer_config.json')) then begin
  fTokenizerConfigItem:=LoadJSON(fDirectory+'tokenizer_config.json');
 end;

 // Architecture
 ArchitecturesItem:=ConfigItem('architectures');
 if assigned(ArchitecturesItem) and (ArchitecturesItem is TPasJSONItemArray) and (TPasJSONItemArray(ArchitecturesItem).Count>0) then begin
  HuggingFaceArchitecture:=TPasJSON.GetString(TPasJSONItemArray(ArchitecturesItem).Items[0],'');
 end else begin
  HuggingFaceArchitecture:='';
 end;
 fArchitecture:='';
 for Index:=0 to length(ArchitectureMappings)-1 do begin
  if ArchitectureMappings[Index].HuggingFaceName=HuggingFaceArchitecture then begin
   fArchitecture:=ArchitectureMappings[Index].Name;
   break;
  end;
 end;
 if length(fArchitecture)=0 then begin
  raise EPasLLMLoader.Create('Architecture "'+HuggingFaceArchitecture+'" is not supported by the built-in converter, use tools/convert.py');
 end;

 // Metadata, tensors in the order of tools/convert.py, then the tokenizer at the end
 OpenShards;
 fPrefix:='model.';
 if not assigned(FindTensor('model.embed_tokens.weight')) then begin
  fPrefix:='';
 end;
 BuildMetaData;
 BuildTensors;
 BuildTokenizer;
 fWriter.SaveToFile(aOutputFileName);

end;

end.
