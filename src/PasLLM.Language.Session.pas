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
unit PasLLM.Language.Session;
{$i PasLLM.inc}

interface

uses Classes,SysUtils,PasLLM.Types,PasLLM.Arch.Language,PasLLM.Loader.Language;

type TPasLLMLanguageInput=record
      Token,Next:TPasLLMInt32;
      Rope:TPasLLMLanguagePosition;
      Embedding:TPasLLMFloatDynamicArray;
     end;

     TPasLLMLanguageInputs=array of TPasLLMLanguageInput;

     TPasLLMLanguageSession=class
      private
       fFile:TPasLLMLanguageFile;
       fDecoder:TPasLLMLanguageDecoder;
       fWeights:TPasLLMLanguageWeights;
       fInputs:TPasLLMLanguageInputs;
       fCount,fLimit,fWidth:integer;
       fPromptBlockSize:TPasLLMInt32;
       fHidden:TPasLLMFloatDynamicArray;
       procedure Apply(const aInput:TPasLLMLanguageInput);
       procedure AppendEmbedding(const aToken:TPasLLMInt32;const aValues:TPasLLMFloatDynamicArray;const aOffset:TPasLLMSizeInt);
       function NextRope:integer;
      public
       constructor Create(const aFile:TPasLLMLanguageFile;const aWidth,aLimit:integer);
       destructor Destroy; override;
       procedure Reset;
       function Save(const aCount:integer):TPasLLMLanguageInputs;
       function CommonPrefix(const aTokens:array of TPasLLMInt32;const aLimit:integer):integer;
       procedure Restore(const aInputs:TPasLLMLanguageInputs);
       procedure Seek(const aPosition:integer);
       procedure Token(const aToken:integer);
       procedure TokenBlock(const aTokens:array of TPasLLMInt32;out aRows:TPasLLMFloatDynamicArrayDynamicArray);
       procedure Image(const aToken:integer;const aImage:TPasLLMLanguageImage);
       procedure Audio(const aToken:TPasLLMInt32;const aAudio:TPasLLMLanguageAudio);
       function Logits(const aHidden:TPasLLMFloatDynamicArray=nil):TPasLLMFloatDynamicArray;
       function Embedding(const aToken:integer):TPasLLMFloatDynamicArray;
       property Count:integer read fCount;
       property Hidden:TPasLLMFloatDynamicArray read fHidden;
       property PromptBlockSize:TPasLLMInt32 read fPromptBlockSize;
       property Weights:TPasLLMLanguageWeights read fWeights;
     end;

implementation

uses Math,PasJSON,PasLLM.Arch.QwenHybrid,PasLLM.Arch.QwenFlash,PasLLM.Arch.Inkling,PasLLM.Arch.LFM3,PasLLM.Arch.Ministral,
     PasLLM.Arch.Gemma4;

constructor TPasLLMLanguageSession.Create(const aFile:TPasLLMLanguageFile;const aWidth,aLimit:integer);
var DecoderClass:TPasLLMLanguageDecoderClass;
begin

 inherited Create;
 fFile:=aFile;
 fWidth:=aWidth;
 fLimit:=aLimit;
 fWeights:=fFile.NewWeights;

 if (fFile.Architecture='qwen3_5') or (fFile.Architecture='qwen3_5_moe') then begin
  DecoderClass:=TPasLLMQwenHybridDecoder;
 end else if (fFile.Architecture='qwen4_exp') or PasLLMIsQwen4(fFile.Architecture) then begin
  DecoderClass:=TPasLLMQwenFlashDecoder;
 end else if fFile.Architecture='lfm3' then begin
  DecoderClass:=TPasLLMLFM3Decoder;
 end else if fFile.Architecture='mistral3' then begin
  DecoderClass:=TPasLLMMinistralDecoder;
 end else if fFile.Architecture='gemma4' then begin
  DecoderClass:=TPasLLMGemma4Decoder;
 end else begin
  DecoderClass:=TPasLLMInklingDecoder;
 end;
 fDecoder:=DecoderClass.Create(fWeights,fFile.Config);

 // Bound the per-position residual banks held during a text prefill.
 if (fDecoder is TPasLLMMinistralDecoder) or
    (((fDecoder is TPasLLMInklingDecoder) or (fDecoder is TPasLLMLFM3Decoder)) and fWeights.GGUF) then begin
  fPromptBlockSize:=32;
 end else begin
  fPromptBlockSize:=1;
 end;

end;

destructor TPasLLMLanguageSession.Destroy;
begin
 fDecoder.Free;
 fWeights.Free;
 inherited Destroy;
end;

procedure TPasLLMLanguageSession.Reset;
begin

 fDecoder.Reset;
 fInputs:=nil;
 fCount:=0;
 fHidden:=nil;

end;

function TPasLLMLanguageSession.Save(const aCount:integer):TPasLLMLanguageInputs;
begin
 if (aCount<0) or (aCount>fCount) then begin
  raise ERangeError.Create('Cannot save an unevaluated position');
 end;
 result:=copy(fInputs,0,aCount);
end;

procedure TPasLLMLanguageSession.Restore(const aInputs:TPasLLMLanguageInputs);
var Index:integer;
begin

 Reset;
 for Index:=0 to high(aInputs) do begin
  Apply(aInputs[Index]);
 end;

end;

function TPasLLMLanguageSession.CommonPrefix(const aTokens:array of TPasLLMInt32;const aLimit:integer):integer;
var Limit:integer;
begin

 Limit:=min(fCount,min(length(aTokens),aLimit));
 result:=0;
 while (result<Limit) and (length(fInputs[result].Embedding)=0) and (fInputs[result].Token=aTokens[result]) do begin
  inc(result);
 end;

end;

procedure TPasLLMLanguageSession.Seek(const aPosition:integer);
begin

 if aPosition<>fCount then begin
  Restore(Save(aPosition));
 end;

end;

function TPasLLMLanguageSession.NextRope:integer;
begin
 if fCount>0 then begin
  result:=fInputs[fCount-1].Next;
 end else begin
  result:=0;
 end;
end;

procedure TPasLLMLanguageSession.Apply(const aInput:TPasLLMLanguageInput);
begin

 if fCount>=fLimit then begin
  raise ERangeError.Create('Language model context is full');
 end;
 if length(fInputs)<=fCount then begin
  SetLength(fInputs,min(Int64(fLimit),(Int64(fCount)*2)+16));
 end;

 try
  fDecoder.Step(aInput.Token,fCount,aInput.Rope,aInput.Embedding,fHidden);
  if length(fHidden)<>fWidth then begin
   raise EReadError.Create('Decoder returned an invalid hidden width');
  end;
 except
  // A failed layer may already have changed a recurrent state.
  Reset;
  raise;
 end;

 fInputs[fCount]:=aInput;
 inc(fCount);

end;

procedure TPasLLMLanguageSession.Token(const aToken:integer);
var Entry:TPasLLMLanguageInput;
    Axis,Position:integer;
begin

 Position:=NextRope;
 Entry:=Default(TPasLLMLanguageInput);
 Entry.Token:=aToken;
 for Axis:=0 to 2 do begin
  Entry.Rope[Axis]:=Position;
 end;
 Entry.Next:=Position+1;
 Apply(Entry);

end;

procedure TPasLLMLanguageSession.TokenBlock(const aTokens:array of TPasLLMInt32;out aRows:TPasLLMFloatDynamicArrayDynamicArray);
var Index,Axis,Next,Count:TPasLLMInt32;
    Entry:TPasLLMLanguageInput;
begin

 // Reserve the entire block before advancing any recurrent state.
 Count:=length(aTokens);
 if (Count<2) or (Count>fPromptBlockSize) or (Count>(fLimit-fCount)) then begin
  raise ERangeError.Create('Invalid language prompt block size');
 end;
 if (fCount+Count)>length(fInputs) then begin
  SetLength(fInputs,min(TPasLLMInt64(fLimit),(TPasLLMInt64(fCount)*2)+Count));
 end;

 Next:=NextRope;
 Entry:=Default(TPasLLMLanguageInput);
 try
  if fDecoder is TPasLLMLFM3Decoder then begin
   TPasLLMLFM3Decoder(fDecoder).StepBlock(aTokens,fCount,Next,aRows);
  end else if fDecoder is TPasLLMMinistralDecoder then begin
   TPasLLMMinistralDecoder(fDecoder).StepBlock(aTokens,fCount,Next,aRows);
  end else begin
   TPasLLMInklingDecoder(fDecoder).StepBlock(aTokens,fCount,aRows);
  end;
  if length(aRows)<>Count then begin
   raise EReadError.Create('Decoder returned an invalid prompt row count');
  end;

  // Record exactly the same history and rotary positions as individual text inputs.
  for Index:=0 to Count-1 do begin

   if length(aRows[Index])<>fWidth then begin
    raise EReadError.Create('Decoder returned an invalid hidden width');
   end;
   Entry.Token:=aTokens[Index];
   for Axis:=0 to 2 do begin
    Entry.Rope[Axis]:=Next;
   end;

   inc(Next);
   Entry.Next:=Next;
   fInputs[fCount+Index]:=Entry;

  end;
  fHidden:=aRows[Count-1];
  inc(fCount,Count);
 except
  // A failed layer may already have changed a recurrent state.
  Reset;
  raise;
 end;

end;

procedure TPasLLMLanguageSession.Image(const aToken:integer;const aImage:TPasLLMLanguageImage);
var Grid:TPasLLMLanguageImageTokens;
    Entry:TPasLLMLanguageInput;
    Cells,Positions:TPasLLMInt64;
    Start,Position,Row,Column:integer;
begin

 Grid:=fDecoder.EncodeImage(aImage);
 Cells:=Int64(Grid.Width)*Grid.Height;
 Positions:=Cells;
 if fFile.Architecture='mistral3' then begin
  inc(Positions,Grid.Height);
 end else if fFile.Architecture='gemma4' then begin
  inc(Positions,2);
 end;

 if (Grid.Width<=0) or (Grid.Height<=0) or
    (Positions>(fLimit-fCount)) or ((Cells*fWidth)<>length(Grid.Values)) then begin
  raise ERangeError.Create('Invalid image grid or insufficient language context');
 end;

 // Pixtral separates projected rows with learned text tokens. Gemma encloses each modality in delimiters.
 if (fFile.Architecture='mistral3') or (fFile.Architecture='gemma4') then begin

  if fFile.Architecture='gemma4' then begin
   Token(TPasJSON.GetInt64(fFile.Config.Properties['boi_token_id'],255999));
  end;

  Position:=0;
  for Row:=0 to Grid.Height-1 do begin
   for Column:=0 to Grid.Width-1 do begin
    AppendEmbedding(aToken,Grid.Values,Position);
    inc(Position,fWidth);
   end;

   if fFile.Architecture='mistral3' then begin
    if Row=Grid.Height-1 then begin
     Token(TPasJSON.GetInt64(fFile.Config.Properties['image_end_token_id'],13));
    end else begin
     Token(TPasJSON.GetInt64(fFile.Config.Properties['image_break_token_id'],12));
    end;
   end;
  end;

  if fFile.Architecture='gemma4' then begin
   Token(TPasJSON.GetInt64(fFile.Config.Properties['eoi_token_id'],258882));
  end;
  exit;

 end;

 Start:=NextRope;
 Position:=0;
 Entry:=Default(TPasLLMLanguageInput);
 Entry.Token:=aToken;
 for Row:=0 to Grid.Height-1 do begin
  for Column:=0 to Grid.Width-1 do begin
   Entry.Rope[0]:=Start;
   Entry.Rope[1]:=Start+Row;
   Entry.Rope[2]:=Start+Column;
   Entry.Next:=max(NextRope,Start+max(Row,Column)+1);
   Entry.Embedding:=copy(Grid.Values,Position,fWidth);
   Apply(Entry);
   inc(Position,fWidth);
  end;
 end;

end;

procedure TPasLLMLanguageSession.AppendEmbedding(const aToken:TPasLLMInt32;const aValues:TPasLLMFloatDynamicArray;const aOffset:TPasLLMSizeInt);
var Entry:TPasLLMLanguageInput;
    Axis,Position:TPasLLMInt32;
begin

 Position:=NextRope;
 Entry:=Default(TPasLLMLanguageInput);
 Entry.Token:=aToken;
 Entry.Next:=Position+1;
 for Axis:=0 to 2 do begin
  Entry.Rope[Axis]:=Position;
 end;

 Entry.Embedding:=copy(aValues,aOffset,fWidth);
 Apply(Entry);

end;

procedure TPasLLMLanguageSession.Audio(const aToken:TPasLLMInt32;const aAudio:TPasLLMLanguageAudio);
var Values:TPasLLMFloatDynamicArray;
    Offset:TPasLLMSizeInt;
begin

 Values:=fDecoder.EncodeAudio(aAudio);
 if (length(Values)=0) or ((length(Values) mod fWidth)<>0) or
    (((length(Values) div fWidth)+2)>(fLimit-fCount)) then begin
  raise ERangeError.Create('Invalid audio embeddings or insufficient language context');
 end;

 Token(TPasJSON.GetInt64(fFile.Config.Properties['boa_token_id'],256000));
 Offset:=0;
 while Offset<length(Values) do begin
  AppendEmbedding(aToken,Values,Offset);
  inc(Offset,fWidth);
 end;
 Token(TPasJSON.GetInt64(fFile.Config.Properties['eoa_token_id'],258883));

end;

function TPasLLMLanguageSession.Logits(const aHidden:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
begin
 if fCount=0 then begin
  raise ERangeError.Create('No language model output');
 end;
 if assigned(aHidden) then begin
  result:=fDecoder.Logits(aHidden);
 end else begin
  result:=fDecoder.Logits(fHidden);
 end;
end;

function TPasLLMLanguageSession.Embedding(const aToken:integer):TPasLLMFloatDynamicArray;
var Name:string;
begin

 if fWeights.GGUF then begin
  Name:='token_embd.weight';
 end else if fFile.Architecture='inkling2_loop' then begin
  Name:='model.llm.embed.weight';
 end else if fFile.Architecture='lfm3' then begin
  Name:='model.embed_tokens.weight';
 end else if fFile.Architecture='mistral3' then begin
  Name:='language_model.model.embed_tokens.weight';
 end else begin
  Name:='model.language_model.embed_tokens.weight';
  if PasLLMIsQwen4(fFile.Architecture) and (not fWeights.Has(Name)) then begin
   Name:='model.embed_tokens.weight';
  end;
 end;
 result:=fWeights.Slice(Name,Int64(aToken)*fWidth,fWidth);

end;

end.
