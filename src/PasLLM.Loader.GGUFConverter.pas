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
unit PasLLM.Loader.GGUFConverter;
{$i PasLLM.inc}

interface

uses SysUtils,
     Classes,
     Math,
     PasLLM.Collections,
     PasLLM.Types,
     PasLLM.Tensor,
     PasLLM.Loader.Native,
     PasLLM.Loader.GGUF;

type { TPasLLMGGUFTensorSource }
     // Dequantized values of a GGUF tensor, optionally permuted from the half split rotary layout into the interleaved
     // layout of the native format
     TPasLLMGGUFTensorSource=class(TPasLLMNativeTensorSource)
      private
       fTensor:TPasLLMGGUFTensor; // Source tensor
       fCountHeads:TPasLLMInt32; // Heads of a rotary permutation, 0 for none
       fRotaryDim:TPasLLMInt32; // Rotary dimension of a rotary permutation
      public
       constructor Create(const aTensor:TPasLLMGGUFTensor;const aCountHeads,aRotaryDim:TPasLLMInt32); reintroduce;
       destructor Destroy; override;
       procedure Produce(var aValues:TPasLLMFloatDynamicArray); override;
     end;

     { TPasLLMGGUFConverter }

     // Converts a GGUF model of the llama, qwen2 or qwen3 architecture into the native format. llama.cpp stores the
     // queries and keys of llama models already in the interleaved rotary layout, those of qwen2 and qwen3 in the half
     // split layout, which is permuted here as tools/convert.py does it for Hugging Face models
     TPasLLMGGUFConverter=class
      private
       fFileName:TPasLLMUTF8String; // GGUF file
       fDataType:TPasLLMTensorDataType; // Quantization type of the matrices
       fGGUF:TPasLLMGGUF; // Opened GGUF file
       fWriter:TPasLLMNativeModelWriter; // Output
       fArchitecture:TPasLLMUTF8String; // Architecture name, the same in GGUF and in the native format
       function Key(const aName:TPasLLMUTF8String):TPasLLMUTF8String;
       function RequireTensor(const aName:TPasLLMUTF8String):TPasLLMGGUFTensor;
       procedure AddMatrix(const aName,aSourceName:TPasLLMUTF8String;const aCountHeads,aRotaryDim:TPasLLMInt32);
       procedure AddVector(const aName,aSourceName:TPasLLMUTF8String;const aCountHeads,aRotaryDim:TPasLLMInt32);
       procedure BuildMetaData;
       procedure BuildTensors;
       procedure BuildTokenizer;
      public
       constructor Create(const aFileName:TPasLLMUTF8String;const aDataType:TPasLLMTensorDataType); reintroduce;
       destructor Destroy; override;
       procedure Convert(const aOutputFileName:TPasLLMUTF8String);
      public
       property Architecture:TPasLLMUTF8String read fArchitecture;
       property Writer:TPasLLMNativeModelWriter read fWriter;
     end;

implementation

{ TPasLLMGGUFTensorSource }

constructor TPasLLMGGUFTensorSource.Create(const aTensor:TPasLLMGGUFTensor;const aCountHeads,aRotaryDim:TPasLLMInt32);
begin
 inherited Create;
 fTensor:=aTensor;
 fCountHeads:=aCountHeads;
 fRotaryDim:=aRotaryDim;
end;

destructor TPasLLMGGUFTensorSource.Destroy;
begin
 fTensor:=nil;
 inherited Destroy;
end;

// Within each head, row 2i takes row i and row 2i+1 takes row i+RotaryDim/2 of the rotary part; rows are the outer
// GGUF dimension, columns the inner one
procedure TPasLLMGGUFTensorSource.Produce(var aValues:TPasLLMFloatDynamicArray);
var CountRows,CountColumns,HeadDim,HalfRotaryDim,HeadIndex,RowIndex,HeadBase:TPasLLMSizeInt;
    Values,HeadRows:TPasLLMFloatDynamicArray;
begin
 Values:=fTensor.ReadAsFloats;
 if fCountHeads>0 then begin
  if fTensor.CountDimensions>1 then begin
   CountColumns:=fTensor.Dimensions[0];
   CountRows:=length(Values) div CountColumns;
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

{ TPasLLMGGUFConverter }

constructor TPasLLMGGUFConverter.Create(const aFileName:TPasLLMUTF8String;const aDataType:TPasLLMTensorDataType);
begin
 inherited Create;
 fFileName:=aFileName;
 fDataType:=aDataType;
 fGGUF:=TPasLLMGGUF.Create;
 fWriter:=TPasLLMNativeModelWriter.Create;
 fArchitecture:='';
end;

destructor TPasLLMGGUFConverter.Destroy;
begin
 FreeAndNil(fWriter);
 FreeAndNil(fGGUF);
 inherited Destroy;
end;

// Metadata key of the architecture, such as llama.block_count
function TPasLLMGGUFConverter.Key(const aName:TPasLLMUTF8String):TPasLLMUTF8String;
begin
 result:=fArchitecture+'.'+aName;
end;

function TPasLLMGGUFConverter.RequireTensor(const aName:TPasLLMUTF8String):TPasLLMGGUFTensor;
begin
 result:=fGGUF.Find(aName);
 if not assigned(result) then begin
  raise EPasLLMLoader.Create('Tensor "'+aName+'" missing in '+fFileName);
 end;
end;

procedure TPasLLMGGUFConverter.AddMatrix(const aName,aSourceName:TPasLLMUTF8String;const aCountHeads,aRotaryDim:TPasLLMInt32);
var Tensor:TPasLLMGGUFTensor;
begin
 Tensor:=RequireTensor(aSourceName);
 fWriter.AddTensor(aName,TPasLLMGGUFTensorSource.Create(Tensor,aCountHeads,aRotaryDim),[Tensor.CountElements],fDataType);
end;

procedure TPasLLMGGUFConverter.AddVector(const aName,aSourceName:TPasLLMUTF8String;const aCountHeads,aRotaryDim:TPasLLMInt32);
var Tensor:TPasLLMGGUFTensor;
begin
 Tensor:=RequireTensor(aSourceName);
 fWriter.AddTensor(aName,TPasLLMGGUFTensorSource.Create(Tensor,aCountHeads,aRotaryDim),[Tensor.CountElements],TPasLLMTensorDataType.F32);
end;

procedure TPasLLMGGUFConverter.BuildMetaData;
var Dim,CountHeads,HeadDim,CountLayers:TPasLLMInt64;
    Tokens:TPasLLMUTF8StringDynamicArray;
    BOSTokenID,EOSTokenID:TPasLLMInt64;
begin
 Dim:=fGGUF.GetInteger(Key('embedding_length'),0);
 CountHeads:=fGGUF.GetInteger(Key('attention.head_count'),0);
 CountLayers:=fGGUF.GetInteger(Key('block_count'),0);
 if (Dim<=0) or (CountHeads<=0) or (CountLayers<=0) then begin
  raise EPasLLMLoader.Create('Incomplete '+fArchitecture+' configuration in '+fFileName);
 end;

 // Recover the attention head dimensions from the architecture metadata.
 HeadDim:=fGGUF.GetInteger(Key('attention.key_length'),Dim div CountHeads);
 Tokens:=fGGUF.GetStringArray('tokenizer.ggml.tokens');

 fWriter.SetMetaData('palm','true');
 fWriter.SetMetaData('pasllm','true');
 fWriter.SetMetaData('arch',fArchitecture);
 fWriter.SetMetaData('dtype',TPasLLMUTF8String(UpperCase(String(TPasLLMNativeModelWriter.DataTypeName(fDataType)))));
 fWriter.SetMetaData('dim',IntToStr(Dim));
 fWriter.SetMetaData('hidden_dim',IntToStr(fGGUF.GetInteger(Key('feed_forward_length'),0)));
 fWriter.SetMetaData('head_dim',IntToStr(HeadDim));
 fWriter.SetMetaData('n_layers',IntToStr(CountLayers));
 fWriter.SetMetaData('n_heads',IntToStr(CountHeads));
 fWriter.SetMetaData('n_kv_heads',IntToStr(fGGUF.GetInteger(Key('attention.head_count_kv'),CountHeads)));
 fWriter.SetMetaData('vocab_size',IntToStr(fGGUF.GetInteger(Key('vocab_size'),length(Tokens))));
 fWriter.SetMetaData('max_seq_len',IntToStr(fGGUF.GetInteger(Key('context_length'),2048)));
 BOSTokenID:=fGGUF.GetInteger('tokenizer.ggml.bos_token_id',-1);
 EOSTokenID:=fGGUF.GetInteger('tokenizer.ggml.eos_token_id',-1);
 if (fArchitecture='qwen2') or (fArchitecture='qwen3') then begin
  fWriter.SetMetaData('bos_token_id','-1');
 end else begin
  fWriter.SetMetaData('bos_token_id',IntToStr(BOSTokenID));
 end;
 fWriter.SetMetaData('eos_token_id',IntToStr(EOSTokenID));
 fWriter.SetMetaData('rope_theta',TPasLLMUTF8String(FloatToStr(fGGUF.GetFloat(Key('rope.freq_base'),10000.0),TFormatSettings.Invariant)));
 fWriter.SetMetaData('rotary_dim',IntToStr(fGGUF.GetInteger(Key('rope.dimension_count'),HeadDim)));
 fWriter.SetMetaData('norm_eps',TPasLLMUTF8String(FloatToStr(fGGUF.GetFloat(Key('attention.layer_norm_rms_epsilon'),1e-5),TFormatSettings.Invariant)));
 fWriter.SetMetaData('norm_type','rmsnorm');
 fWriter.SetMetaData('act_type','silu');
 if fArchitecture='qwen3' then begin
  fWriter.SetMetaData('qk_rmsnorm','true');
 end;

 // Chat template and special tokens
 if fGGUF.HasKey('tokenizer.chat_template') then begin
  fWriter.SetMetaData('chat_template',fGGUF.GetString('tokenizer.chat_template',''));
 end;
 if (BOSTokenID>=0) and (BOSTokenID<length(Tokens)) then begin
  fWriter.SetMetaData('bos_token',Tokens[BOSTokenID]);
 end;
 if (EOSTokenID>=0) and (EOSTokenID<length(Tokens)) then begin
  fWriter.SetMetaData('eos_token',Tokens[EOSTokenID]);
 end;
end;

procedure TPasLLMGGUFConverter.BuildTensors;
var LayerIndex,CountHeads,CountKeyValueHeads,RotaryDim,PermuteHeads,PermuteKeyValueHeads:TPasLLMInt32;
    Prefix,Source:TPasLLMUTF8String;
begin

 CountHeads:=StrToInt(String(fWriter.GetMetaData('n_heads','0')));
 CountKeyValueHeads:=StrToInt(String(fWriter.GetMetaData('n_kv_heads','0')));
 RotaryDim:=StrToInt(String(fWriter.GetMetaData('rotary_dim','0')));

 // llama.cpp leaves llama queries and keys interleaved and qwen ones in the half split layout
 if fArchitecture='llama' then begin
  PermuteHeads:=0;
  PermuteKeyValueHeads:=0;
 end else begin
  PermuteHeads:=CountHeads;
  PermuteKeyValueHeads:=CountKeyValueHeads;
 end;

 AddMatrix('model.embed.weight','token_embd.weight',0,0);

 for LayerIndex:=0 to StrToInt(String(fWriter.GetMetaData('n_layers','0')))-1 do begin
  Prefix:='model.layers.'+TPasLLMUTF8String(IntToStr(LayerIndex))+'.';
  Source:='blk.'+TPasLLMUTF8String(IntToStr(LayerIndex))+'.';
  AddVector(Prefix+'attn.norm.weight',Source+'attn_norm.weight',0,0);
  AddMatrix(Prefix+'attn.wq.weight',Source+'attn_q.weight',PermuteHeads,RotaryDim);
  AddMatrix(Prefix+'attn.wk.weight',Source+'attn_k.weight',PermuteKeyValueHeads,RotaryDim);
  AddMatrix(Prefix+'attn.wv.weight',Source+'attn_v.weight',0,0);
  AddMatrix(Prefix+'attn.wo.weight',Source+'attn_output.weight',0,0);
  if assigned(fGGUF.Find(Source+'attn_q.bias')) then begin
   AddVector(Prefix+'attn.wq.bias',Source+'attn_q.bias',PermuteHeads,RotaryDim);
   AddVector(Prefix+'attn.wk.bias',Source+'attn_k.bias',PermuteKeyValueHeads,RotaryDim);
   AddVector(Prefix+'attn.wv.bias',Source+'attn_v.bias',0,0);
  end;
  if fArchitecture='qwen3' then begin
   AddVector(Prefix+'attn.wq_norm.weight',Source+'attn_q_norm.weight',1,RotaryDim);
   AddVector(Prefix+'attn.wk_norm.weight',Source+'attn_k_norm.weight',1,RotaryDim);
  end;
  AddVector(Prefix+'mlp.norm.weight',Source+'ffn_norm.weight',0,0);
  AddMatrix(Prefix+'mlp.w1.weight',Source+'ffn_gate.weight',0,0);
  AddMatrix(Prefix+'mlp.w2.weight',Source+'ffn_down.weight',0,0);
  AddMatrix(Prefix+'mlp.w3.weight',Source+'ffn_up.weight',0,0);
 end;

 AddVector('model.norm.weight','output_norm.weight',0,0);
 if assigned(fGGUF.Find('output.weight')) then begin
  AddMatrix('model.output.weight','output.weight',0,0);
 end;

end;

procedure TPasLLMGGUFConverter.BuildTokenizer;
type TTokenIDs=TPasLLMStringHashMap<TPasLLMInt32>;
var Tokens,Merges:TPasLLMUTF8StringDynamicArray;
    GGUFScores:TPasLLMGGUFDoubleDynamicArray;
    Scores:TPasLLMFloatDynamicArray;
    TokenIDs:TTokenIDs;
    Index,TokenID,SplitPosition,CountTokens:TPasLLMInt32;
    ByteLevel:Boolean;
    Model:TPasLLMUTF8String;
begin
 Tokens:=fGGUF.GetStringArray('tokenizer.ggml.tokens');
 CountTokens:=StrToInt(String(fWriter.GetMetaData('vocab_size','0')));
 Model:=fGGUF.GetString('tokenizer.ggml.model','llama');
 ByteLevel:=Model='gpt2';
 Scores:=nil;
 SetLength(Scores,CountTokens);
 for Index:=0 to CountTokens-1 do begin
  Scores[Index]:=0.0;
 end;

 if ByteLevel then begin

  // Scores are the negative merge rank, as for Hugging Face tokenizers
  Merges:=fGGUF.GetStringArray('tokenizer.ggml.merges');
  TokenIDs:=TTokenIDs.Create(-1);
  try
   for Index:=0 to length(Tokens)-1 do begin
    TokenIDs.Add(Tokens[Index],Index);
   end;

   // Resolve each merge pair against the indexed vocabulary.
   for Index:=0 to length(Merges)-1 do begin
    SplitPosition:=Pos(' ',String(Merges[Index]));
    if (SplitPosition>0) and
       TokenIDs.TryGet(Copy(Merges[Index],1,SplitPosition-1)+Copy(Merges[Index],SplitPosition+1,length(Merges[Index])),TokenID) then begin
     if (TokenID<CountTokens) and (Scores[TokenID]=0.0) then begin
      Scores[TokenID]:=-(1+Index);
     end;
    end;
   end;
  finally
   FreeAndNil(TokenIDs);
  end;

 end else begin

  // SentencePiece scores as stored
  GGUFScores:=fGGUF.GetFloatArray('tokenizer.ggml.scores');
  for Index:=0 to Min(length(GGUFScores),CountTokens)-1 do begin
   Scores[Index]:=GGUFScores[Index];
  end;

 end;

 SetLength(Tokens,CountTokens);
 for Index:=0 to CountTokens-1 do begin
  Tokens[Index]:=TPasLLMNativeModelWriter.TokenBytes(Tokens[Index],ByteLevel);
 end;
 fWriter.AddTokenizer(Tokens,Scores);
end;

procedure TPasLLMGGUFConverter.Convert(const aOutputFileName:TPasLLMUTF8String);
begin
 fGGUF.LoadFromFile(fFileName);
 fArchitecture:=fGGUF.GetString('general.architecture','');
 if not ((fArchitecture='llama') or (fArchitecture='qwen2') or (fArchitecture='qwen3')) then begin
  raise EPasLLMLoader.Create('GGUF architecture "'+fArchitecture+'" is not supported by the built-in converter');
 end;

 // Reject unsupported expert architectures before converting any weights.
 if fGGUF.GetInteger(Key('expert_count'),0)>1 then begin
  raise EPasLLMLoader.Create('GGUF models with experts are not supported by the built-in converter yet');
 end;
 BuildMetaData;
 BuildTensors;
 BuildTokenizer;
 fWriter.SaveToFile(aOutputFileName);
end;

end.
