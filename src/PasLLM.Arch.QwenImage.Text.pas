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
unit PasLLM.Arch.QwenImage.Text;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.Image,PasLLM.SafeTensors,PasLLM.Language.Tokenizer,PasLLM.Arch.Language,PasLLM.Arch.ACEStep.Condition.Layers,
     PasLLM.Arch.QwenImage.Layers;

type TPasLLMQwenImageText=class(TPasLLMQwenImageComponent)
      private type
       TDecodeCache=record
        Keys:TPasLLMFloatDynamicArrayDynamicArray;
        Values:TPasLLMFloatDynamicArrayDynamicArray;
        Next:TPasLLMInt32;
       end;
       PDecodeCache=^TDecodeCache;
      private
       fTokens:TPasLLMLanguageTokenizer;
       fEmbed:TPasLLMSafeTensorsTensor;
       fPrefix:string;
       fDirectory:string;
       fTiedHead:boolean;
       fWidth:TPasLLMInt32;
       fKVWidth:TPasLLMInt32;
       fHeadSize:TPasLLMInt32;
       fFeedWidth:TPasLLMInt32;
       fDepth:TPasLLMInt32;
       fVocabulary:TPasLLMInt32;
       fTheta:TPasLLMFloat;
       fEpsilon:TPasLLMFloat;
       fRopeSections:array[0..2] of TPasLLMInt32;
       function Hidden(const aIDs:TPasLLMInt32DynamicArray;const aImages:array of TPasLLMLanguageImageTokens;
                       const aImageID:TPasLLMInt32;const aCache:PDecodeCache=nil):TPasLLMFloatDynamicArray;
       function ExpandImages(const aIDs:TPasLLMInt32DynamicArray;const aImages:array of TPasLLMLanguageImageTokens;
                             const aPadID:TPasLLMInt32):TPasLLMInt32DynamicArray;
      public
       constructor Create(const aDirectory,aTokenizerDirectory:string;const aOps:TPasLLMCondLayers);
       destructor Destroy; override;
       function Encode(const aPrompt:TPasLLMUTF8String;const aMaxLength:TPasLLMInt32=512):TPasLLMFloatDynamicArray;
       function EncodeEdit(const aPrompt:TPasLLMUTF8String;const aImages:array of TPasLLMLanguageImageTokens;
                           const aEditPlus:boolean):TPasLLMFloatDynamicArray;
       function Caption(const aImage:TPasLLMLanguageImageTokens;const aEnglish:boolean=true;
                        const aProgress:TPasLLMImageProgress=nil):TPasLLMUTF8String;
     end;

implementation

uses Classes,SysUtils,Math,PUCU,PasJSON,PasLLM.Arch.ACEStep.LM.Grammar;

function ReadSplitTokenizer(const aDirectory:string;const aSize:TPasLLMInt32):TPasLLMLanguageTokenizer;
type TTokenTypes=array of Int64;
var Tokens,Merges:TPasLLMUTF8StringDynamicArray;
    Types:TTokenTypes;
    Lines:TStringList;
    Path:string;
    First,Index:TPasLLMInt32;

 procedure ReadTokens(const aFileName:string;const aType:TPasLLMInt32);
 var Stream:TFileStream;
     Root:TPasJSONItem;
     Vocab:TPasJSONItemObject;
     Index:TPasLLMInt32;
     ID:TPasLLMInt64;
 begin

  Stream:=TFileStream.Create(aFileName,fmOpenRead or fmShareDenyWrite);
  try
   Root:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
   try
    Vocab:=Root as TPasJSONItemObject;
    for Index:=0 to Vocab.Count-1 do begin
     ID:=TPasJSON.GetInt64(Vocab.Values[Index],-1);
     if (ID<0) or (ID>=length(Tokens)) or ((Types[ID]<>5) and (Tokens[ID]<>Vocab.Keys[Index])) then begin
      raise EReadError.Create('Inconsistent Qwen-Image vocabulary ID in '+aFileName);
     end;
     Tokens[ID]:=Vocab.Keys[Index];
     Types[ID]:=aType;
    end;
   finally
    FreeAndNil(Root);
   end;
  finally
   FreeAndNil(Stream);
  end;

 end;

 procedure ReadAddedTokenTypes(const aFileName:string);
 var Stream:TFileStream;
     Root:TPasJSONItem;
     Added,Entry:TPasJSONItemObject;
     Index,ID:TPasLLMInt32;
 begin

  Stream:=TFileStream.Create(aFileName,fmOpenRead or fmShareDenyWrite);
  try
   Root:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
   try
    Added:=(Root as TPasJSONItemObject).Properties['added_tokens_decoder'] as TPasJSONItemObject;
    if assigned(Added) then begin
     for Index:=0 to Added.Count-1 do begin
      Entry:=Added.Values[Index] as TPasJSONItemObject;
      if (not TryStrToInt(Added.Keys[Index],ID)) or (ID<0) or (ID>=length(Tokens)) or
         (TPasJSON.GetString(Entry.Properties['content'])<>Tokens[ID]) then begin
       raise EReadError.Create('Inconsistent Qwen-Image added token metadata in '+aFileName);
      end;
      if TPasJSON.GetBoolean(Entry.Properties['special']) then begin
       Types[ID]:=3;
      end else begin
       Types[ID]:=4;
      end;
     end;
    end;
   finally
    FreeAndNil(Root);
   end;
  finally
   FreeAndNil(Stream);
  end;

 end;

begin

 Path:=IncludeTrailingPathDelimiter(aDirectory);
 if FileExists(Path+'tokenizer.json') then begin
  result:=TPasLLMLanguageTokenizer.CreateQwen3(Path+'tokenizer.json',aSize);
  exit;
 end;

 // Original tokenizer directories store the byte alphabet, ordered merges and special tokens separately.
 SetLength(Tokens,aSize);
 SetLength(Types,aSize);
 for Index:=0 to aSize-1 do begin
  Types[Index]:=5;
 end;
 ReadTokens(Path+'vocab.json',1);
 ReadTokens(Path+'added_tokens.json',3);
 if FileExists(Path+'tokenizer_config.json') then begin
  ReadAddedTokenTypes(Path+'tokenizer_config.json');
 end;

 Lines:=TStringList.Create;
 try
  Lines.LoadFromFile(Path+'merges.txt',TEncoding.UTF8);
  First:=0;
  if (Lines.Count>0) and (pos('#version:',Lines[0])=1) then begin
   First:=1;
  end;
  SetLength(Merges,Lines.Count-First);
  for Index:=First to Lines.Count-1 do begin
   Merges[Index-First]:=TPasLLMUTF8String(Lines[Index]);
  end;
 finally
  FreeAndNil(Lines);
 end;
 result:=TPasLLMLanguageTokenizer.CreateQwenVocabulary(TPasLLMBPEVocabulary.CreateGGUF(Tokens,Merges,Types,aSize,false,false));

end;

constructor TPasLLMQwenImageText.Create(const aDirectory,aTokenizerDirectory:string;const aOps:TPasLLMCondLayers);
const Prefixes:array[0..3] of string=('model.','model.language_model.','language_model.','');
var Stream:TFileStream;
    Root:TPasJSONItem;
    Config:TPasJSONItemObject;
    Scaling:TPasJSONItemObject;
    Sections:TPasJSONItemArray;
    Heads,KVHeads,Index:TPasLLMInt32;

 function Size(const aName:string;const aLimit:TPasLLMInt32):TPasLLMInt32;
 var Value:TPasLLMInt64;
 begin

  Value:=TPasJSON.GetInt64(Config.Properties[aName],-1);
  if (Value<1) or (Value>aLimit) then begin
   raise EReadError.Create('Invalid Qwen2.5-VL dimension '+aName);
  end;
  result:=Value;

 end;

begin

 inherited Create(aDirectory,aOps,'model');
 fDirectory:=IncludeTrailingPathDelimiter(aDirectory);

 Stream:=TFileStream.Create(IncludeTrailingPathDelimiter(aDirectory)+'config.json',fmOpenRead or fmShareDenyWrite);
 try
  Root:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
  try
   Config:=Root as TPasJSONItemObject;
   fTiedHead:=TPasJSON.GetBoolean(Config.Properties['tie_word_embeddings']);
   if Config.Properties['text_config'] is TPasJSONItemObject then begin
    Config:=Config.Properties['text_config'] as TPasJSONItemObject;
    fTiedHead:=TPasJSON.GetBoolean(Config.Properties['tie_word_embeddings'],fTiedHead);
   end;
   if (TPasJSON.GetString(Config.Properties['model_type'])<>'qwen2_5_vl_text') and
      (TPasJSON.GetString(Config.Properties['model_type'])<>'qwen2_5_vl') then begin
    raise EReadError.Create('Expected a Qwen2.5-VL text config');
   end;

   fWidth:=Size('hidden_size',32768);
   Heads:=Size('num_attention_heads',256);
   KVHeads:=Size('num_key_value_heads',256);
   fHeadSize:=fWidth div Heads;
   fFeedWidth:=Size('intermediate_size',131072);
   fDepth:=Size('num_hidden_layers',1024);
   fVocabulary:=Size('vocab_size',2097152);
   fTheta:=TPasJSON.GetNumber(Config.Properties['rope_theta'],1000000.0);
   fEpsilon:=TPasJSON.GetNumber(Config.Properties['rms_norm_eps'],1e-6);
   if ((fWidth mod Heads)<>0) or ((Heads mod KVHeads)<>0) or odd(fHeadSize) or (fHeadSize<2) or
      (fHeadSize>512) or (fTheta<=0) or (fEpsilon<=0) or TPasJSON.GetBoolean(Config.Properties['use_sliding_window']) then begin
    raise EReadError.Create('Unsupported Qwen2.5-VL text attention config');
   end;
   fKVWidth:=fHeadSize*KVHeads;
   Scaling:=Config.Properties['rope_scaling'] as TPasJSONItemObject;
   if assigned(Scaling) then begin
    Sections:=Scaling.Properties['mrope_section'] as TPasJSONItemArray;
    if assigned(Sections) then begin
     if Sections.Count<>3 then begin
      raise EReadError.Create('Qwen2.5-VL needs three mRoPE axes');
     end;
     for Index:=0 to 2 do begin
      fRopeSections[Index]:=TPasJSON.GetInt64(Sections.Items[Index],-1);
      if (fRopeSections[Index]<0) or (fRopeSections[Index]>(fHeadSize div 2)) then begin
       raise EReadError.Create('Invalid Qwen2.5-VL mRoPE band');
      end;
     end;
    end;
   end;
  finally
   FreeAndNil(Root);
  end;
 finally
  FreeAndNil(Stream);
 end;

 for Index:=low(Prefixes) to high(Prefixes) do begin
  fPrefix:=Prefixes[Index];
  if assigned(fWeights.Find(fPrefix+'embed_tokens.weight')) then begin
   break;
  end;
 end;
 fEmbed:=Tensor(fPrefix+'embed_tokens.weight',[fVocabulary,fWidth]);
 fTokens:=ReadSplitTokenizer(aTokenizerDirectory,fVocabulary);

end;

destructor TPasLLMQwenImageText.Destroy;
begin

 FreeAndNil(fTokens);

 inherited Destroy;

end;

function TPasLLMQwenImageText.Hidden(const aIDs:TPasLLMInt32DynamicArray;const aImages:array of TPasLLMLanguageImageTokens;
                                    const aImageID:TPasLLMInt32;const aCache:PDecodeCache):TPasLLMFloatDynamicArray;
var Rotary,Embedding,State,Q,K,V,FF,Gate:TPasLLMFloatDynamicArray;
    Prefix:string;
    Row,Layer,Index,PairIndex,Image,VisualRow,Next,Axis:TPasLLMInt32;
    Position:array[0..2] of TPasLLMInt32;
    Phase:TPasLLMDouble;

 procedure Append(var aDest:TPasLLMFloatDynamicArray;const aValues:TPasLLMFloatDynamicArray);
 var Offset:TPasLLMSizeInt;
 begin

  Offset:=length(aDest);
  if length(aValues)>high(TPasLLMInt32)-Offset then begin
   raise ERangeError.Create('Qwen2.5-VL caption cache exceeds the supported size');
  end;
  SetLength(aDest,Offset+length(aValues));
  Move(aValues[0],aDest[Offset],length(aValues)*SizeOf(TPasLLMFloat));

 end;

 procedure RotateHeads(var aValues:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32);
 var Row,Head,Offset,PairIndex,Index:TPasLLMInt32;
     X,Y,C,S:TPasLLMFloat;
 begin

  // Split-half rotation applies the temporal and spatial bands selected by the position table.
  for Row:=0 to high(aIDs) do begin
   for Head:=0 to (aWidth div fHeadSize)-1 do begin
    Offset:=(Row*aWidth)+(Head*fHeadSize);
    for PairIndex:=0 to (fHeadSize div 2)-1 do begin
     Index:=(Row*fHeadSize)+(2*PairIndex);
     C:=Rotary[Index];
     S:=Rotary[Index+1];
     X:=aValues[Offset+PairIndex];
     Y:=aValues[(Offset+PairIndex)+(fHeadSize div 2)];
     aValues[Offset+PairIndex]:=(X*C)-(Y*S);
     aValues[(Offset+PairIndex)+(fHeadSize div 2)]:=(Y*C)+(X*S);
    end;
   end;
  end;

 end;

begin

 result:=nil;
 SetLength(result,length(aIDs)*fWidth);
 SetLength(Rotary,length(aIDs)*fHeadSize);
 Image:=0;
 VisualRow:=0;
 Next:=0;
 if assigned(aCache) then begin
  Next:=aCache^.Next;
 end;
 for Row:=0 to high(aIDs) do begin
  if (aIDs[Row]<0) or (aIDs[Row]>=fVocabulary) then begin
   raise EReadError.Create('Qwen2.5-VL token outside embedding table');
  end;
  if aIDs[Row]=aImageID then begin
   if (Image>=length(aImages)) or (aImages[Image].Width<1) or (aImages[Image].Height<1) or
      (TPasLLMInt64(aImages[Image].Width)*aImages[Image].Height*fWidth<>length(aImages[Image].Values)) then begin
    raise EReadError.Create('Qwen2.5-VL visual tokens do not match the language model');
   end;
   Move(aImages[Image].Values[VisualRow*fWidth],result[Row*fWidth],fWidth*SizeOf(TPasLLMFloat));
   Position[0]:=Next;
   Position[1]:=Next+(VisualRow div aImages[Image].Width);
   Position[2]:=Next+(VisualRow mod aImages[Image].Width);
   inc(VisualRow);
   if VisualRow=aImages[Image].Width*aImages[Image].Height then begin
    inc(Next,max(aImages[Image].Width,aImages[Image].Height));
    VisualRow:=0;
    inc(Image);
   end;
  end else begin
   Embedding:=fEmbed.ReadAsFloats(TPasLLMInt64(aIDs[Row])*fWidth,fWidth);
   Move(Embedding[0],result[Row*fWidth],fWidth*SizeOf(TPasLLMFloat));
   for Axis:=0 to 2 do begin
    Position[Axis]:=Next;
   end;
   inc(Next);
  end;
  Axis:=0;
  for PairIndex:=0 to (fHeadSize div 2)-1 do begin
   if PairIndex>=fRopeSections[0]+fRopeSections[1] then begin
    Axis:=2;
   end else if PairIndex>=fRopeSections[0] then begin
    Axis:=1;
   end;
   Phase:=Position[Axis]*power(fTheta,(-2.0*PairIndex)/fHeadSize);
   Index:=(Row*fHeadSize)+(2*PairIndex);
   Rotary[Index]:=cos(Phase);
   Rotary[Index+1]:=sin(Phase);
  end;
 end;

 for Layer:=0 to fDepth-1 do begin
  Prefix:=fPrefix+'layers.'+IntToStr(Layer)+'.';
  State:=copy(result);
  RMSNorm(State,Tensor(Prefix+'input_layernorm.weight',[fWidth]).ReadAsFloats,fEpsilon);
  Q:=Linear(Prefix+'self_attn.q_proj',State,fWidth,fWidth);
  K:=Linear(Prefix+'self_attn.k_proj',State,fWidth,fKVWidth);
  V:=Linear(Prefix+'self_attn.v_proj',State,fWidth,fKVWidth);
  RotateHeads(Q,fWidth);
  RotateHeads(K,fKVWidth);
  if assigned(aCache) then begin
   Append(aCache^.Keys[Layer],K);
   Append(aCache^.Values[Layer],V);
   State:=Attend(Q,aCache^.Keys[Layer],aCache^.Values[Layer],fWidth,fHeadSize,true,fKVWidth);
  end else begin
   State:=Attend(Q,K,V,fWidth,fHeadSize,true,fKVWidth);
  end;
  State:=Linear(Prefix+'self_attn.o_proj',State,fWidth,fWidth,false);
  for Index:=0 to high(result) do begin
   result[Index]:=result[Index]+State[Index];
  end;

  State:=copy(result);
  RMSNorm(State,Tensor(Prefix+'post_attention_layernorm.weight',[fWidth]).ReadAsFloats,fEpsilon);
  FF:=Linear(Prefix+'mlp.up_proj',State,fWidth,fFeedWidth,false);
  Gate:=Linear(Prefix+'mlp.gate_proj',State,fWidth,fFeedWidth,false);
  SiLU(Gate);
  for Index:=0 to high(FF) do begin
   FF[Index]:=FF[Index]*Gate[Index];
  end;
  FF:=Linear(Prefix+'mlp.down_proj',FF,fFeedWidth,fWidth,false);
  for Index:=0 to high(result) do begin
   result[Index]:=result[Index]+FF[Index];
  end;
 end;

 RMSNorm(result,Tensor(fPrefix+'norm.weight',[fWidth]).ReadAsFloats,fEpsilon);
 if assigned(aCache) then begin
  aCache^.Next:=Next;
 end;

end;

function TPasLLMQwenImageText.Encode(const aPrompt:TPasLLMUTF8String;const aMaxLength:TPasLLMInt32):TPasLLMFloatDynamicArray;
const SystemMessage:TPasLLMUTF8String='<|im_start|>system'#10'Describe the image by detailing the color, shape, size, texture, quantity, '+
                                       'text, spatial relationships of the objects and background:<|im_end|>'#10;
      Drop=34;
      Maximum=1024;
var IDs:TPasLLMInt32DynamicArray;
begin

 if (aMaxLength<1) or (aMaxLength>Maximum) then begin
  raise ERangeError.Create('Qwen-Image prompt length must be between 1 and 1024');
 end;

 IDs:=fTokens.Encode(SystemMessage+'<|im_start|>user'#10+aPrompt+'<|im_end|>'#10'<|im_start|>assistant'#10);
 // Causal rows depend only on their prefix. Omit the rows the pipeline would discard after encoding.
 if length(IDs)>(aMaxLength+Drop) then begin
  SetLength(IDs,aMaxLength+Drop);
 end;
 if length(IDs)<=Drop then begin
  raise EReadError.Create('Qwen-Image prompt has no conditioning tokens');
 end;

 result:=Hidden(IDs,[],-1);
 result:=copy(result,Drop*fWidth,length(result)-(Drop*fWidth));

end;

function TPasLLMQwenImageText.EncodeEdit(const aPrompt:TPasLLMUTF8String;const aImages:array of TPasLLMLanguageImageTokens;
                                        const aEditPlus:boolean):TPasLLMFloatDynamicArray;
const SystemMessage:TPasLLMUTF8String='<|im_start|>system'#10'Describe the key features of the input image (color, shape, size, texture, objects, background), '+
                                      'then explain how the user''s text instruction should alter or modify the image. Generate a new image that meets the user''s '+
                                      'requirements while maintaining consistency with the original input where appropriate.<|im_end|>'#10'<|im_start|>user'#10;
      Placeholder:TPasLLMUTF8String='<|vision_start|><|image_pad|><|vision_end|>';
      Drop=64;
var MessageText:TPasLLMUTF8String;
    IDs,Expanded:TPasLLMInt32DynamicArray;
    Image,PadID:TPasLLMInt32;
begin

 if (length(aImages)=0) or ((not aEditPlus) and (length(aImages)<>1)) or
    ((fRopeSections[0]+fRopeSections[1]+fRopeSections[2])<>(fHeadSize div 2)) then begin
  raise EArgumentException.Create('Invalid Qwen2.5-VL edit reference count, sequence length or mRoPE config');
 end;
 PadID:=fTokens.Vocabulary.Token('<|image_pad|>');
 MessageText:=SystemMessage;
 for Image:=0 to high(aImages) do begin
  if aEditPlus then begin
   MessageText:=MessageText+'Picture '+TPasLLMUTF8String(IntToStr(Image+1))+': ';
  end;
  MessageText:=MessageText+Placeholder;
 end;
 IDs:=fTokens.Encode(MessageText+aPrompt+'<|im_end|>'#10'<|im_start|>assistant'#10);
 Expanded:=ExpandImages(IDs,aImages,PadID);
 if length(Expanded)<=Drop then begin
  raise EReadError.Create('Qwen2.5-VL edit prompt has no conditioning tokens');
 end;
 result:=Hidden(Expanded,aImages,PadID);
 result:=copy(result,Drop*fWidth,length(result)-(Drop*fWidth));

end;

function TPasLLMQwenImageText.ExpandImages(const aIDs:TPasLLMInt32DynamicArray;const aImages:array of TPasLLMLanguageImageTokens;
                                          const aPadID:TPasLLMInt32):TPasLLMInt32DynamicArray;
var Index,Image,Row,Count:TPasLLMInt32;
    Total:TPasLLMInt64;
begin

 // Replace each image marker with the actual number of merged patches before selecting the conditioning rows.
 Total:=length(aIDs)-length(aImages);
 for Image:=0 to high(aImages) do begin
  if (aImages[Image].Width<1) or (aImages[Image].Height<1) then begin
   raise EReadError.Create('Empty Qwen2.5-VL edit reference grid');
  end;
  inc(Total,TPasLLMInt64(aImages[Image].Width)*aImages[Image].Height);
  if Total>(high(TPasLLMInt32) div max(fWidth,fFeedWidth)) then begin
   raise ERangeError.Create('Qwen2.5-VL edit sequence exceeds the supported tensor size');
  end;
 end;
 result:=nil;
 SetLength(result,Total);
 Count:=0;
 Image:=0;
 for Index:=0 to high(aIDs) do begin
  if aIDs[Index]=aPadID then begin
   if (Image>=length(aImages)) or (aImages[Image].Width<1) or (aImages[Image].Height<1) then begin
    raise EReadError.Create('Unexpected Qwen2.5-VL visual placeholder');
   end;
   for Row:=0 to (aImages[Image].Width*aImages[Image].Height)-1 do begin
    result[Count]:=aPadID;
    inc(Count);
   end;
   inc(Image);
  end else if Count<length(result) then begin
   result[Count]:=aIDs[Index];
   inc(Count);
  end;
 end;
 if (Image<>length(aImages)) or (Count<>length(result)) then begin
  raise EReadError.Create('Invalid Qwen2.5-VL prompt after visual token replacement');
 end;

end;

function TPasLLMQwenImageText.Caption(const aImage:TPasLLMLanguageImageTokens;const aEnglish:boolean;
                                     const aProgress:TPasLLMImageProgress):TPasLLMUTF8String;
const Maximum=512;
      English:TPasLLMUTF8String=
       '<|im_start|>system'#10+
       'You are a helpful assistant.<|im_end|>'#10+
       '<|im_start|>user'#10+
       '# Image Annotator'#10+
       'You are a professional'#10+
       'image annotator. Please write an image caption based on the input image:'#10+
       '1. Write the caption using natural,'#10+
       'descriptive language without structured formats or rich text.'#10+
       '2. Enrich caption details by including: '#10+
       ' - Object'#10+
       'attributes, such as quantity, color, shape, size, material, state, position, actions, and so on'#10+
       ' - Vision Relations'#10+
       'between objects, such as spatial relations, functional relations, possessive relations, attachment relations, action'#10+
       'relations, comparative relations, causal relations, and so on'#10+
       ' - Environmental details, such as weather, lighting,'#10+
       'colors, textures, atmosphere, and so on'#10+
       ' - Identify the text clearly visible in the image, without translation or'#10+
       'explanation, and highlight it in the caption with quotation marks'#10+
       '3. Maintain authenticity and accuracy:'#10+
       ' - Avoid'#10+
       'generalizations'#10+
       ' - Describe all visible information in the image, while do not add information not explicitly shown in'#10+
       'the image'#10+
       '<|vision_start|><|image_pad|><|vision_end|><|im_end|>'#10+
       '<|im_start|>assistant'#10;
      Chinese:TPasLLMUTF8String=
       '<|im_start|>system'#10+
       'You are a helpful assistant.<|im_end|>'#10+
       '<|im_start|>user'#10+
       '# 图像标注器'#10+
       '你是一个专业的图像标注器。请基于输入图像，撰写图注:'#10+
       '1.'#10+
       '使用自然、描述性的语言撰写图注，不要使用结构化形式或富文本形式。'#10+
       '2. 通过加入以下内容，丰富图注细节：'#10+
       ' - 对象的属性：如数量、颜色、形状、大小、位置、材质、状态、动作等'#10+
       ' -'#10+
       '对象间的视觉关系：如空间关系、功能关系、动作关系、从属关系、比较关系、因果关系等'#10+
       ' - 环境细节：例如天气、光照、颜色、纹理、气氛等'#10+
       ' - 文字内容：识别图像中清晰可见的文字，不做翻译和解释，用引号在图注中强调'#10+
       '3.'#10+
       '保持真实性与准确性：'#10+
       ' - 不要使用笼统的描述'#10+
       ' -'#10+
       '描述图像中所有可见的信息，但不要加入没有在图像中出现的内容'#10+
       '<|vision_start|><|image_pad|><|vision_end|><|im_end|>'#10+
       '<|im_start|>assistant'#10;
var Cache:TDecodeCache;
    IDs:TPasLLMInt32DynamicArray;
    States,Last,Logits:TPasLLMFloatDynamicArray;
    Seen,Stop:TPasLLMUInt8DynamicArray;
    Stream:TFileStream;
    Root,EOS:TPasJSONItem;
    Config:TPasJSONItemObject;
    Penalty,Score,Highest:TPasLLMFloat;
    Projection:string;
    PadID,Index,Token,Step:TPasLLMInt32;

 procedure SetStop(const aToken:TPasLLMInt64);
 begin
  if (aToken>=0) and (aToken<length(Stop)) then begin
   Stop[aToken]:=1;
  end;
 end;

begin

 // The published generation config keeps a single logit after its repetition penalty.
 SetLength(Stop,fVocabulary);
 SetStop(fTokens.Vocabulary.Token('<|im_end|>'));
 Penalty:=1.0;
 if FileExists(fDirectory+'generation_config.json') then begin
  Stream:=TFileStream.Create(fDirectory+'generation_config.json',fmOpenRead or fmShareDenyWrite);
  try
   Root:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
   try
    Config:=Root as TPasJSONItemObject;
    Penalty:=TPasJSON.GetNumber(Config.Properties['repetition_penalty'],1);
    if (Penalty<=0) or (TPasJSON.GetBoolean(Config.Properties['do_sample']) and
       (TPasJSON.GetInt64(Config.Properties['top_k'],50)<>1)) then begin
     raise EReadError.Create('Qwen-Image-Layered captioning needs greedy or top-k=1 generation');
    end;
    EOS:=Config.Properties['eos_token_id'];
    if assigned(EOS) then begin
     FillChar(Stop[0],length(Stop),0);
     if EOS is TPasJSONItemArray then begin
      for Index:=0 to TPasJSONItemArray(EOS).Count-1 do begin
       SetStop(TPasJSON.GetInt64(TPasJSONItemArray(EOS).Items[Index],-1));
      end;
     end else begin
      SetStop(TPasJSON.GetInt64(EOS,-1));
     end;
    end;
   finally
    FreeAndNil(Root);
   end;
  finally
   FreeAndNil(Stream);
  end;
 end;

 Projection:='lm_head';
 if fTiedHead and (not assigned(fWeights.Find(Projection+'.weight'))) then begin
  Projection:=fPrefix+'embed_tokens';
 end;
 PadID:=fTokens.Vocabulary.Token('<|image_pad|>');
 if aEnglish then begin
  IDs:=fTokens.Encode(English);
 end else begin
  IDs:=fTokens.Encode(Chinese);
 end;
 IDs:=ExpandImages(IDs,[aImage],PadID);
 SetLength(Seen,fVocabulary);
 for Index:=0 to high(IDs) do begin
  Seen[IDs[Index]]:=1;
 end;

 Cache:=Default(TDecodeCache);
 SetLength(Cache.Keys,fDepth);
 SetLength(Cache.Values,fDepth);
 PasLLMImageReport(aProgress,TPasLLMImageStage.PromptUpsampler,0,Maximum);
 States:=Hidden(IDs,[aImage],PadID,@Cache);
 SetLength(IDs,1);
 result:='';
 for Step:=1 to Maximum do begin
  Last:=copy(States,length(States)-fWidth,fWidth);
  Logits:=Linear(Projection,Last,fWidth,fVocabulary,false);
  Token:=-1;
  Highest:=0;
  for Index:=0 to high(Logits) do begin
   Score:=Logits[Index];
   if Seen[Index]<>0 then begin
    if Score<0 then begin
     Score:=Score*Penalty;
    end else begin
     Score:=Score/Penalty;
    end;
   end;
   if (Token=-1) or (Score>Highest) then begin
    Highest:=Score;
    Token:=Index;
   end;
  end;
  if Stop[Token]<>0 then begin
   break;
  end;
  if not fTokens.Vocabulary.IsSpecial(Token) then begin
   result:=result+fTokens.Vocabulary.Text(Token);
  end;
  PasLLMImageReport(aProgress,TPasLLMImageStage.PromptUpsampler,Step,Maximum);
  if Step<Maximum then begin
   Seen[Token]:=1;
   IDs[0]:=Token;
   States:=Hidden(IDs,[],-1,@Cache);
  end;
 end;
 result:=PUCUUTF8Trim(result);

end;

end.
