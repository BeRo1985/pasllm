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
unit PasLLM.Arch.StableDiffusion.CLIP;
{$i PasLLM.inc}

interface

uses PasMP,PasLLM.Types,PasLLM.Backend.GPU,PasLLM.Arch.StableDiffusion.Layers,PasLLM.Arch.ACEStep.LM.Grammar;

type TPasLLMStableDiffusionText=record
      Hidden:TPasLLMFloatDynamicArray;
      Pooled:TPasLLMFloatDynamicArray;
      Width:TPasLLMInt32;
      Tokens:TPasLLMInt32;
     end;

     { TPasLLMStableDiffusionCLIP }
     TPasLLMStableDiffusionCLIP=class(TPasLLMStableDiffusionLayers)
      private
       // Names the feature map of the base class here, as Delphi does not resolve nested types of an ancestor
       type TFeatureMap=TPasLLMStableDiffusionLayers.TFeatureMap;
      private
       fWidth:TPasLLMInt32;
       fDepth:TPasLLMInt32;
       fIntermediate:TPasLLMInt32;
       fHeads:TPasLLMInt32;
       fProjection:TPasLLMInt32;
       fPositions:TPasLLMInt32;
       fVocabularySize:TPasLLMInt32;
       fEOS:TPasLLMInt32;
       fEpsilon:TPasLLMFloat;
       fQuick:boolean;
       fProjected:boolean;
       fIdentityProjection:boolean;
       fTokenizer:TPasLLMBPEVocabulary;
       fStart:TPasLLMInt32;
       fEnd:TPasLLMInt32;
       fPad:TPasLLMInt32;
       procedure LoadTokenizer(const aDirectory:string);
      public
       constructor Create(const aDirectory,aTokenizerDirectory:string;const aPool:TPasMP=nil;const aBackend:TPasLLMBackendGPU=nil;
                          const aOriginalFile:string='';const aComponent:string='text_encoder');
       destructor Destroy; override;
       function Tokenize(const aPrompt:TPasLLMUTF8String):TPasLLMInt32DynamicArray;
       function Encode(const aIDs:TPasLLMInt32DynamicArray;const aPenultimate:boolean):TPasLLMStableDiffusionText;
       property Positions:TPasLLMInt32 read fPositions;
     end;

function PasLLMJoinCLIP(const aFirst,aSecond:TPasLLMStableDiffusionText;const aTargetWidth:TPasLLMInt32=0;
                        const aIncludeFirstPool:boolean=false):TPasLLMStableDiffusionText;

implementation

uses Classes,SysUtils,Math,PasJSON,FLRE,PUCU,PasLLM.Image,PasLLM.SafeTensors,PasLLM.Loader.GGUF,PasLLM.Arch.QwenHybrid.Vision;

function PasLLMJoinCLIP(const aFirst,aSecond:TPasLLMStableDiffusionText;const aTargetWidth:TPasLLMInt32;
                        const aIncludeFirstPool:boolean):TPasLLMStableDiffusionText;
var Row,Offset:TPasLLMInt32;
begin

 if (aFirst.Tokens<>aSecond.Tokens) or ((aTargetWidth>0) and (aTargetWidth<aFirst.Width+aSecond.Width)) then begin
  raise EPasLLMImage.Create('Incompatible joint CLIP outputs');
 end;
 result:=Default(TPasLLMStableDiffusionText);
 result.Tokens:=aFirst.Tokens;
 result.Width:=max(aTargetWidth,aFirst.Width+aSecond.Width);
 if aIncludeFirstPool then begin
  result.Pooled:=concat(aFirst.Pooled,aSecond.Pooled);
 end else begin
  result.Pooled:=aSecond.Pooled;
 end;

 // SD3 right-pads each joint CLIP row to the T5 width before appending the T5 token sequence.
 SetLength(result.Hidden,ElementCount(result.Width,result.Tokens,1));
 for Row:=0 to result.Tokens-1 do begin
  Offset:=Row*result.Width;
  Move(aFirst.Hidden[Row*aFirst.Width],result.Hidden[Offset],aFirst.Width*SizeOf(TPasLLMFloat));
  Move(aSecond.Hidden[Row*aSecond.Width],result.Hidden[Offset+aFirst.Width],aSecond.Width*SizeOf(TPasLLMFloat));
 end;

end;

function ReadObject(const aFile:string):TPasJSONItemObject;
var Stream:TFileStream;
    Item:TPasJSONItem;
begin

 Stream:=TFileStream.Create(aFile,fmOpenRead or fmShareDenyWrite);
 try
  Item:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
  if not (Item is TPasJSONItemObject) then begin
   Item.Free;
   raise EReadError.Create('Expected a JSON object in '+aFile);
  end;
  result:=TPasJSONItemObject(Item);
 finally
  Stream.Free;
 end;

end;

constructor TPasLLMStableDiffusionCLIP.Create(const aDirectory,aTokenizerDirectory:string;const aPool:TPasMP;const aBackend:TPasLLMBackendGPU;
                                             const aOriginalFile,aComponent:string);
var Config:TPasJSONItemObject;
    Activation:string;

 function Number(const aKey:string;const aDefault:TPasLLMInt32=-1):TPasLLMInt32;
 var Value:TPasLLMInt64;
 begin
  Value:=TPasJSON.GetInt64(Config.Properties[aKey],aDefault);
  if (Value<=0) or (Value>high(TPasLLMInt32)) then begin
   raise EConvertError.Create('Invalid CLIP '+aKey);
  end;
  result:=Value;
 end;

begin

 inherited Create;

 Config:=ReadObject(IncludeTrailingPathDelimiter(aDirectory)+'config.json');
 try
  if TPasJSON.GetString(Config.Properties['model_type'])<>'clip_text_model' then begin
   raise EConvertError.Create('Expected CLIP text encoder');
  end;

  fWidth:=Number('hidden_size');
  fDepth:=Number('num_hidden_layers');
  fIntermediate:=Number('intermediate_size');
  fHeads:=Number('num_attention_heads');
  // Early unprojected CLIP text checkpoints omit this optional Transformers setting.
  fProjection:=Number('projection_dim',512);
  fVocabularySize:=Number('vocab_size');
  fPositions:=Number('max_position_embeddings');
  fEOS:=TPasJSON.GetInt64(Config.Properties['eos_token_id'],2);
  fEpsilon:=TPasJSON.GetNumber(Config.Properties['layer_norm_eps'],1.0e-5);
  Activation:=TPasJSON.GetString(Config.Properties['hidden_act']);
  fQuick:=Activation='quick_gelu';

  if ((not fQuick) and (Activation<>'gelu')) or ((fWidth mod fHeads)<>0) or (fPositions<2) or (fEpsilon<=0) then begin
   raise EConvertError.Create('Unsupported CLIP text encoder configuration');
  end;
 finally
  Config.Free;
 end;

 if aOriginalFile<>'' then begin
  OpenOriginal(aOriginalFile,aComponent);
 end else begin
  OpenWeights(aDirectory,'model');
 end;
 fProjected:=assigned(FindWeight('text_projection.weight'));

 // SD3's bundled CLIP-L can omit the identity matrix for its pooled output.
 if (not fProjected) and (aOriginalFile<>'') and (aComponent='sd3_clip_l') then begin
  if fProjection<>fWidth then begin
   raise EConvertError.Create('Missing non-square SD3 CLIP-L projection');
  end;
  fIdentityProjection:=true;
  fProjected:=true;
 end;

 CreateLayers(aPool,aBackend);
 LoadTokenizer(IncludeTrailingPathDelimiter(aTokenizerDirectory));

end;

destructor TPasLLMStableDiffusionCLIP.Destroy;
begin

 FreeAndNil(fTokenizer);

 inherited Destroy;

end;

procedure TPasLLMStableDiffusionCLIP.LoadTokenizer(const aDirectory:string);
const MaximumMerges=48894;
var Vocab,Config:TPasJSONItemObject;
    Tokens,Merges:TPasLLMUTF8StringDynamicArray;
    Types:TPasLLMGGUFInt64DynamicArray;
    Lines:TStringList;
    Index:TPasLLMInt32;
    Value:TPasLLMInt64;
    Pad:TPasLLMUTF8String;
    PadItem:TPasJSONItem;
    LegacyTokens:boolean;

 function Padding(const aItem:TPasJSONItem;const aDefault:TPasLLMUTF8String):TPasLLMUTF8String;
 begin
  if aItem is TPasJSONItemObject then begin
   result:=TPasJSON.GetString(TPasJSONItemObject(aItem).Properties['content'],aDefault);
  end else begin
   result:=TPasJSON.GetString(aItem,aDefault);
  end;
 end;

begin

 Vocab:=ReadObject(aDirectory+'vocab.json');
 try
  if Vocab.Count<>fVocabularySize then begin
   raise EConvertError.Create('CLIP vocabulary size differs from its embeddings');
  end;

  SetLength(Tokens,Vocab.Count);
  SetLength(Types,Vocab.Count);
  for Index:=0 to Vocab.Count-1 do begin
   Value:=TPasJSON.GetInt64(Vocab.Values[Index],-1);
   if (Value<0) or (Value>=Vocab.Count) or (Tokens[Value]<>'') then begin
    raise EConvertError.Create('Invalid CLIP token ID');
   end;
   Tokens[Value]:=Vocab.Keys[Index];
  end;
 finally
  Vocab.Free;
 end;

 Lines:=TStringList.Create;
 try
  Lines.LoadFromFile(aDirectory+'merges.txt');
  if (Lines.Count=0) or (pos('#version',Lines[0])=0) then begin
   raise EConvertError.Create('Missing CLIP BPE merge header');
  end;

  SetLength(Merges,min(MaximumMerges,Lines.Count-1));
  for Index:=0 to high(Merges) do begin
   Merges[Index]:=Lines[Index+1];
  end;
 finally
  Lines.Free;
 end;

 Config:=ReadObject(aDirectory+'tokenizer_config.json');
 try
  Pad:=Padding(Config.Properties['pad_token'],'<|endoftext|>');
  LegacyTokens:=not assigned(Config.Properties['added_tokens_decoder']);
 finally
  Config.Free;
 end;

 // Older tokenizer exports keep the effective padding override in a separate token map.
 if LegacyTokens and FileExists(aDirectory+'special_tokens_map.json') then begin
  Config:=ReadObject(aDirectory+'special_tokens_map.json');
  try
   PadItem:=Config.Properties['pad_token'];
   if assigned(PadItem) then begin
    Pad:=Padding(PadItem,Pad);
   end;
  finally
   Config.Free;
  end;
 end;

 for Index:=0 to high(Tokens) do begin
  if (Tokens[Index]=Pad) or (Tokens[Index]='<|startoftext|>') or (Tokens[Index]='<|endoftext|>') then begin
   Types[Index]:=3;
  end;
 end;

 fTokenizer:=TPasLLMBPEVocabulary.CreateGGUF(Tokens,Merges,Types,fVocabularySize);
 fStart:=fTokenizer.Token('<|startoftext|>');
 fEnd:=fTokenizer.Token('<|endoftext|>');
 fPad:=fTokenizer.Token(Pad);

end;

function CleanPrompt(const aText:TPasLLMUTF8String):TPasLLMUTF8String;
var Position,First:TPasLLMInt32;
    Code,Category:TPasLLMUInt32;
    Han:boolean;
begin

 if not PUCUUTF8Validate(aText) then begin
  raise EConvertError.Create('Invalid UTF-8 CLIP prompt');
 end;

 // Match the multilingual BasicTokenizer used by the native Diffusers CLIP tokenizer.
 result:='';
 Position:=1;
 while Position<=length(aText) do begin

  First:=Position;
  Code:=PUCUUTF8CodeUnitGetCharAndInc(aText,Position);
  Category:=PUCUUnicodeGetCategoryFromTable(Code);
  if PUCUUnicodeIsWhiteSpace(Code) then begin
   result:=result+' ';
   continue;
  end;

  if (Code=$fffd) or (Category in [PUCUUnicodeCategoryCc,PUCUUnicodeCategoryCf]) then begin
   continue;
  end;

  Han:=((Code>=$3400) and (Code<=$4dbf)) or ((Code>=$4e00) and (Code<=$9fff)) or
       ((Code>=$f900) and (Code<=$faff)) or ((Code>=$20000) and (Code<=$2a6df)) or
       ((Code>=$2a700) and (Code<=$2ceaf)) or ((Code>=$2f800) and (Code<=$2fa1f));

  if Han then begin
   result:=result+' '+copy(aText,First,Position-First)+' ';
  end else begin
   result:=result+copy(aText,First,Position-First);
  end;

 end;

 result:=PUCUUTF8LowerCase(PUCUUTF8Normalize(result,true));

end;

function TPasLLMStableDiffusionCLIP.Tokenize(const aPrompt:TPasLLMUTF8String):TPasLLMInt32DynamicArray;
const Expression='<\|startoftext\|>|<\|endoftext\|>|''s|''t|''re|''ve|''m|''ll|''d|\p{L}+|\p{N}|[^\s\p{L}\p{N}]+';
var Clean:TPasLLMUTF8String;
    Pattern:TFLRE;
    Position,First,Token,Size,Used,Index:TPasLLMInt32;

 procedure Ordinary(const aText:TPasLLMUTF8String);
 var Captures:TFLRECaptures;
     Tokens:TPasLLMInt32DynamicArray;
     Start,Count:TPasLLMInt32;
 begin

  Start:=1;
  while (Used<(fPositions-1)) and (Start<=length(aText)) and Pattern.MatchNext(aText,Captures,Start) do begin
   Tokens:=fTokenizer.EncodePiece(copy(aText,Captures[0].Start,Captures[0].Length),'</w>');
   Start:=Captures[0].Start+Captures[0].Length;
   Count:=min(length(Tokens),(fPositions-1)-Used);
   if Count>0 then begin
    Move(Tokens[0],result[Used],Count*SizeOf(TPasLLMInt32));
    inc(Used,Count);
   end;
  end;

 end;

begin

 Clean:=CleanPrompt(aPrompt);
 result:=nil;
 SetLength(result,fPositions);
 result[0]:=fStart;
 Used:=1;
 Position:=1;
 First:=1;

 Pattern:=TFLRE.Create(Expression,[rfUTF8]);
 try
  // Hugging Face isolates added tokens first. CLIP-G even treats a literal exclamation point as its pad token.
  while (Used<(fPositions-1)) and (Position<=length(Clean)) do begin
   Token:=fTokenizer.LiteralAt(Clean,Position,Size);
   if Token>=0 then begin
    Ordinary(copy(Clean,First,Position-First));
    if Used<(fPositions-1) then begin
     result[Used]:=Token;
     inc(Used);
    end;
    inc(Position,Size);
    First:=Position;
   end else begin
    inc(Position);
   end;
  end;
  Ordinary(copy(Clean,First,MaxInt));
 finally
  Pattern.Free;
 end;

 result[Used]:=fEnd;
 for Index:=Used+1 to fPositions-1 do begin
  result[Index]:=fPad;
 end;

end;

function TPasLLMStableDiffusionCLIP.Encode(const aIDs:TPasLLMInt32DynamicArray;const aPenultimate:boolean):TPasLLMStableDiffusionText;
var Embeddings:TPasLLMSafeTensorsTensor;
    Hidden,Norm,Query,Key,Value,Attended,Branch,Pooled:TFeatureMap;
    RowValues,Positions:TPasLLMFloatDynamicArray;
    Row,Column,Offset,Layer,Index,PoolIndex:TPasLLMInt32;
    Prefix:string;
    Scalar:TPasLLMFloat;
begin

 if (length(aIDs)=0) or (length(aIDs)>fPositions) then begin
  raise EArgumentException.Create('Invalid CLIP token count');
 end;

 result:=Default(TPasLLMStableDiffusionText);
 Hidden.Width:=length(aIDs);
 Hidden.Height:=1;
 Hidden.Channels:=fWidth;
 SetLength(Hidden.Values,ElementCount(Hidden.Width,1,fWidth));
 Positions:=Parameter('text_model.embeddings.position_embedding.weight',[fPositions,fWidth]);
 Embeddings:=FindWeight('text_model.embeddings.token_embedding.weight');
 if (not assigned(Embeddings)) or (length(Embeddings.Shape)<>2) or (Embeddings.Shape[0]<>fVocabularySize) or
    (Embeddings.Shape[1]<>fWidth) then begin
  raise EConvertError.Create('Invalid CLIP token embedding table');
 end;

 PoolIndex:=0;
 for Row:=0 to high(aIDs) do begin

  if (aIDs[Row]<0) or (aIDs[Row]>=fVocabularySize) then begin
   raise EArgumentException.Create('Invalid CLIP token');
  end;
  Offset:=Row*fWidth;
  RowValues:=Embeddings.ReadAsFloats(TPasLLMInt64(aIDs[Row])*fWidth,fWidth);
  for Column:=0 to fWidth-1 do begin
   Hidden.Values[Offset+Column]:=RowValues[Column]+Positions[Offset+Column];
  end;

  // Legacy CLIP configs identify EOT by the largest token ID, even when padding repeats it.
  if fEOS=2 then begin
   if aIDs[Row]>aIDs[PoolIndex] then begin
    PoolIndex:=Row;
   end;
  end else if (aIDs[Row]=fEOS) and (aIDs[PoolIndex]<>fEOS) then begin
   PoolIndex:=Row;
  end;

 end;

 for Layer:=0 to fDepth-1 do begin

  if aPenultimate and (Layer=fDepth-1) then begin
   result.Hidden:=copy(Hidden.Values);
   if (not fProjected) and (not assigned(fLoRA)) then begin
    break;
   end;
  end;

  Prefix:='text_model.encoder.layers.'+IntToStr(Layer);
  Norm:=RowNorm(Hidden,Prefix+'.layer_norm1',fEpsilon);
  Query:=Convolve(Norm,Prefix+'.self_attn.q_proj',fWidth,1);
  Key:=Convolve(Norm,Prefix+'.self_attn.k_proj',fWidth,1);
  Value:=Convolve(Norm,Prefix+'.self_attn.v_proj',fWidth,1);
  Attended:=AttentionRows(Query,Key,Value,fHeads,true);
  Branch:=Convolve(Attended,Prefix+'.self_attn.out_proj',fWidth,1);
  for Index:=0 to high(Hidden.Values) do begin
   Hidden.Values[Index]:=Hidden.Values[Index]+Branch.Values[Index];
  end;

  Norm:=RowNorm(Hidden,Prefix+'.layer_norm2',fEpsilon);
  Branch:=Convolve(Norm,Prefix+'.mlp.fc1',fIntermediate,1);
  for Index:=0 to high(Branch.Values) do begin
   Scalar:=Branch.Values[Index];
   if fQuick then begin
    Branch.Values[Index]:=Scalar/(1.0+exp(min(80.0,-1.702*Scalar)));
   end else begin
    Branch.Values[Index]:=PasLLMVisionGELU(Scalar);
   end;
  end;

  Branch:=Convolve(Branch,Prefix+'.mlp.fc2',fWidth,1);
  for Index:=0 to high(Hidden.Values) do begin
   Hidden.Values[Index]:=Hidden.Values[Index]+Branch.Values[Index];
  end;

 end;

 result.Tokens:=Hidden.Width;
 result.Width:=fWidth;
 if (not aPenultimate) or fProjected then begin
  Hidden:=RowNorm(Hidden,'text_model.final_layer_norm',fEpsilon);
 end;
 if not aPenultimate then begin
  result.Hidden:=Hidden.Values;
 end;

 if fProjected then begin
  Pooled.Width:=1;
  Pooled.Height:=1;
  Pooled.Channels:=fWidth;
  Pooled.Values:=copy(Hidden.Values,PoolIndex*fWidth,fWidth);
  if not fIdentityProjection then begin
   Pooled:=Convolve(Pooled,'text_projection',fProjection,1,1,false);
  end;
  result.Pooled:=Pooled.Values;
 end;

end;

end.
