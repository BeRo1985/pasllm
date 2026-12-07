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
unit PasLLM.Language.Session;
{$i PasLLM.inc}

interface

uses Classes,SysUtils,PasLLM.Types,PasLLM.Arch.Language,PasLLM.Loader.Language;

type TPasLLMLanguageInput=record
      Token,Next:TPasLLMInt32;
      Rope:TPasLLMLanguagePosition;
      Embedding:TPasLLMFloatDynamicArray;
     end;
     PPasLLMLanguageInput=^TPasLLMLanguageInput;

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
       fSnapshots:TList;
       fSnapshotLimit:TPasLLMInt32;
       procedure Apply(const aInput:TPasLLMLanguageInput);
       procedure AppendEmbedding(const aToken:TPasLLMInt32;const aValues:TPasLLMFloatDynamicArray;const aOffset:TPasLLMSizeInt);
       function NextRope:integer;
       procedure DropSnapshots(const aPosition:TPasLLMInt32);
       procedure SetSnapshotLimit(const aValue:TPasLLMInt32);
       function GetSnapshotCount:TPasLLMInt32;
       function GetSnapshotBytes:TPasLLMInt64;
      public
       constructor Create(const aFile:TPasLLMLanguageFile;const aWidth,aLimit:integer);
       destructor Destroy; override;
       procedure Reset;
       function Save(const aCount:integer):TPasLLMLanguageInputs;
       function CommonPrefix(const aTokens:array of TPasLLMInt32;const aLimit:integer):integer;
       procedure Restore(const aInputs:TPasLLMLanguageInputs);
       procedure Seek(const aPosition:integer);
       function Rewind(const aPosition:TPasLLMInt32):TPasLLMInt32;
       function NeedsCheckpoints:boolean;
       procedure Checkpoint(const aPinned:boolean);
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
       // Snapshots kept at most, 0 turns them off. The newest pinned one survives the eviction of older ones.
       property SnapshotLimit:TPasLLMInt32 read fSnapshotLimit write SetSnapshotLimit;
       property SnapshotCount:TPasLLMInt32 read GetSnapshotCount;
       property SnapshotBytes:TPasLLMInt64 read GetSnapshotBytes;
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
 fSnapshots:=TList.Create;
 fSnapshotLimit:=2;

 // Bound the per-position residual banks held during a text prefill.
 if (fDecoder is TPasLLMMinistralDecoder) or (fDecoder is TPasLLMQwenHybridDecoder) or (fDecoder is TPasLLMGemma4Decoder) or
    (((fDecoder is TPasLLMInklingDecoder) or (fDecoder is TPasLLMLFM3Decoder)) and fWeights.GGUF) then begin
  fPromptBlockSize:=32;
 end else begin
  fPromptBlockSize:=1;
 end;

end;

destructor TPasLLMLanguageSession.Destroy;
begin
 DropSnapshots(-1);
 FreeAndNil(fSnapshots);
 fDecoder.Free;
 fWeights.Free;
 inherited Destroy;
end;

procedure TPasLLMLanguageSession.Reset;
begin

 DropSnapshots(-1);
 fDecoder.Reset;
 fInputs:=nil;
 fCount:=0;
 fHidden:=nil;

end;

// Frees the snapshots after aPosition, whose prefix is about to change, and those a placement change invalidated.
procedure TPasLLMLanguageSession.DropSnapshots(const aPosition:TPasLLMInt32);
var Index:TPasLLMInt32;
    Snapshot:TPasLLMLanguageSnapshot;
begin
 for Index:=fSnapshots.Count-1 downto 0 do begin
  Snapshot:=TPasLLMLanguageSnapshot(fSnapshots[Index]);
  if (Snapshot.Position>aPosition) or (not Snapshot.Valid) then begin
   fSnapshots.Delete(Index);
   FreeAndNil(Snapshot);
  end;
 end;
end;

procedure TPasLLMLanguageSession.SetSnapshotLimit(const aValue:TPasLLMInt32);
begin
 fSnapshotLimit:=max(0,aValue);
 while fSnapshots.Count>fSnapshotLimit do begin
  TPasLLMLanguageSnapshot(fSnapshots[0]).Free;
  fSnapshots.Delete(0);
 end;
end;

function TPasLLMLanguageSession.GetSnapshotCount:TPasLLMInt32;
begin
 result:=fSnapshots.Count;
end;

function TPasLLMLanguageSession.GetSnapshotBytes:TPasLLMInt64;
var Index:TPasLLMInt32;
    Snapshot:TPasLLMLanguageSnapshot;
begin
 result:=0;
 for Index:=0 to fSnapshots.Count-1 do begin
  Snapshot:=TPasLLMLanguageSnapshot(fSnapshots[Index]);
  inc(result,Snapshot.HostBytes+Snapshot.DeviceBytes);
 end;
end;

// Only decoders with state besides their key/value rows need snapshots, plain attention is shortened directly.
function TPasLLMLanguageSession.NeedsCheckpoints:boolean;
begin
 result:=(fSnapshotLimit>0) and (fDecoder.CachedPositions>=0) and (length(fDecoder.MutableStates)>0);
end;

// Keeps the decoder state of the current position for a later prompt that departs after it.
procedure TPasLLMLanguageSession.Checkpoint(const aPinned:boolean);
var Index,Newest,Victim:TPasLLMInt32;
    Snapshot:TPasLLMLanguageSnapshot;
begin

 if (fCount<=0) or (fDecoder.CachedPositions<>fCount) or (not NeedsCheckpoints) then begin
  exit;
 end;

 // A position already kept needs no second copy.
 DropSnapshots(fCount);
 for Index:=0 to fSnapshots.Count-1 do begin
  Snapshot:=TPasLLMLanguageSnapshot(fSnapshots[Index]);
  if Snapshot.Position=fCount then begin
   Snapshot.Pinned:=Snapshot.Pinned or aPinned;
   exit;
  end;
 end;

 Snapshot:=fDecoder.SaveSnapshot;
 if not assigned(Snapshot) then begin
  exit;
 end;
 Snapshot.Pinned:=aPinned;
 fSnapshots.Add(Snapshot);

 // Over the limit the oldest one goes, except the newest pinned one.
 while fSnapshots.Count>fSnapshotLimit do begin
  Newest:=-1;
  for Index:=fSnapshots.Count-1 downto 0 do begin
   if TPasLLMLanguageSnapshot(fSnapshots[Index]).Pinned then begin
    Newest:=Index;
    break;
   end;
  end;
  if Newest=0 then begin
   Victim:=1;
  end else begin
   Victim:=0;
  end;
  TPasLLMLanguageSnapshot(fSnapshots[Victim]).Free;
  fSnapshots.Delete(Victim);
 end;

end;

// Brings the decoder back to the longest prefix of at most aPosition it can resume from without a replay: plain
// attention shortens its key/value rows, other decoders restore the nearest snapshot or start again at 0. The inputs
// after the result stay for a replay, the position the decoder resumes from is the result.
function TPasLLMLanguageSession.Rewind(const aPosition:TPasLLMInt32):TPasLLMInt32;
var Index:TPasLLMInt32;
    Snapshot,Candidate:TPasLLMLanguageSnapshot;
begin

 if (aPosition<0) or (aPosition>fCount) then begin
  raise ERangeError.Create('Cannot rewind to an unevaluated position');
 end;
 if aPosition=fCount then begin
  result:=fCount;
  exit;
 end;

 DropSnapshots(aPosition);
 fHidden:=nil;
 try

  // Plain attention keeps every row before the position.
  if (aPosition>0) and (fDecoder.CachedPositions=fCount) and (length(fDecoder.MutableStates)=0) then begin
   fDecoder.Truncate(aPosition);
   fCount:=aPosition;
   result:=fCount;
   exit;
  end;

  // Recurrent and ring states come back from the newest snapshot at or before the position.
  Snapshot:=nil;
  for Index:=fSnapshots.Count-1 downto 0 do begin
   Candidate:=TPasLLMLanguageSnapshot(fSnapshots[Index]);
   if Candidate.Position<=aPosition then begin
    Snapshot:=Candidate;
    break;
   end;
  end;
  if assigned(Snapshot) and (fDecoder.CachedPositions=fCount) then begin
   fDecoder.RestoreSnapshot(Snapshot);
   fCount:=Snapshot.Position;
   result:=fCount;
   exit;
  end;

 except
  // A failed copy may already have changed a recurrent state.
  Reset;
  raise;
 end;

 // Without such a snapshot the decoder starts again at position 0.
 DropSnapshots(-1);
 fDecoder.Reset;
 fCount:=0;
 result:=0;

end;

function TPasLLMLanguageSession.Save(const aCount:integer):TPasLLMLanguageInputs;
begin
 if (aCount<0) or (aCount>fCount) then begin
  raise ERangeError.Create('Cannot save an unevaluated position');
 end;
 result:=copy(fInputs,0,aCount);
end;

// Keeps the evaluated prefix that equals the start of the inputs and evaluates the rest. Embedded inputs count as equal
// only when they share the same values array.
procedure TPasLLMLanguageSession.Restore(const aInputs:TPasLLMLanguageInputs);
var Index,Common,Limit:integer;
    Input:PPasLLMLanguageInput;
begin

 Limit:=min(fCount,length(aInputs));
 Common:=0;
 while Common<Limit do begin
  Input:=@fInputs[Common];
  if (Input^.Token<>aInputs[Common].Token) or (Input^.Next<>aInputs[Common].Next) or
     (Input^.Rope[0]<>aInputs[Common].Rope[0]) or (Input^.Rope[1]<>aInputs[Common].Rope[1]) or
     (Input^.Rope[2]<>aInputs[Common].Rope[2]) or (pointer(Input^.Embedding)<>pointer(aInputs[Common].Embedding)) then begin
   break;
  end;
  inc(Common);
 end;

 Seek(Common);
 for Index:=Common to length(aInputs)-1 do begin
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

// Resumes from the nearest kept state before aPosition and replays the inputs from there.
procedure TPasLLMLanguageSession.Seek(const aPosition:integer);
var Index:integer;
    Input:TPasLLMLanguageInput;
begin

 if aPosition<>fCount then begin
  if (aPosition<0) or (aPosition>fCount) then begin
   raise ERangeError.Create('Cannot seek to an unevaluated position');
  end;
  for Index:=Rewind(aPosition) to aPosition-1 do begin
   Input:=fInputs[Index];
   Apply(Input);
  end;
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
  end else if fDecoder is TPasLLMQwenHybridDecoder then begin
   TPasLLMQwenHybridDecoder(fDecoder).StepBlock(aTokens,fCount,Next,aRows);
  end else if fDecoder is TPasLLMGemma4Decoder then begin
   TPasLLMGemma4Decoder(fDecoder).StepBlock(aTokens,fCount,Next,aRows);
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
