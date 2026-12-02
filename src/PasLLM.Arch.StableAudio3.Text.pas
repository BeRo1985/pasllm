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
unit PasLLM.Arch.StableAudio3.Text;
{$i PasLLM.inc}

interface

uses PasMP,PasLLM.Types,PasLLM.Backend.Vulkan;

type TPasLLMStableAudio3TextResult=record
      States:TPasLLMFloatDynamicArray;
      Mask:TPasLLMInt32DynamicArray;
     end;

function PasLLMStableAudio3Tokens(const aRoot:string;const aPrompt:TPasLLMUTF8String):TPasLLMInt32DynamicArray;
function PasLLMStableAudio3Text(const aRoot:string;const aPrompt:TPasLLMUTF8String;const aPool:TPasMP;
                                const aGPU:TPasLLMBackendVulkan;const aProgress:TPasLLMCountProgress=nil):TPasLLMStableAudio3TextResult;

implementation

uses Classes,SysUtils,Math,PasJSON,PasLLM.Collections,PasLLM.Tensor,PasLLM.SafeTensors,PasLLM.Backend.CPU,
     PasLLM.Backend.GPU,PasLLM.Arch.ACEStep.Condition.Layers,PasLLM.Arch.ACEStep.Condition.GPU;

const TextLength=256;
      TextWidth=768;
      HeadWidth=64;
      HeadCount=12;
      LayerCount=12;
      FeedWidth=2048;
      VocabularySize=256000;
      WordSpace:TPasLLMUTF8String=#$e2#$96#$81;

type TPasLLMStableMerge=record
      Rank:TPasLLMInt32;
      Token:TPasLLMInt32;
     end;
     TPasLLMStableSymbol=record
      Token:TPasLLMInt32;
      Previous:TPasLLMInt32;
      Next:TPasLLMInt32;
     end;
     TPasLLMStableSymbols=array of TPasLLMStableSymbol;

     // Parse the large vocabulary and merge lists directly into their final representation.
     { TPasLLMStableJSON }
     TPasLLMStableJSON=class
      private
       fText:TPasLLMUTF8String;
       fPosition:TPasLLMSizeInt;
       function Next:AnsiChar;
       procedure SkipString;
       procedure SkipValue;
      public
       constructor Create(const aFile:string);
       destructor Destroy; override;
       procedure Expect(const aChar:AnsiChar);
       function Take(const aChar:AnsiChar):boolean;
       procedure Field(const aName:TPasLLMUTF8String);
       function ReadString:TPasLLMUTF8String;
       function ReadID:TPasLLMInt32;
       function ReadItem:TPasJSONItem;
     end;

     { TPasLLMStableVocabulary }
     TPasLLMStableVocabulary=class
      private
       fTokens:TPasLLMStringHashMap<TPasLLMInt32>;
       fRanks:TPasLLMHashMap<TPasLLMUInt64,TPasLLMStableMerge>;
       fAdded:TPasLLMStringHashMap<TPasLLMInt32>;
       fMaxSpecial:array[0..255] of TPasLLMInt32;
       fBytes:array[0..255] of TPasLLMInt32;
       fUnknown:TPasLLMInt32;
       function ID(const aText:TPasLLMUTF8String):TPasLLMInt32;
       function MatchAdded(const aText:TPasLLMUTF8String;const aPosition:TPasLLMSizeInt;
                           out aID:TPasLLMInt32):TPasLLMInt32;
       procedure EncodePiece(const aText:TPasLLMUTF8String;var aIDs:TPasLLMInt32DynamicArray;var aCount:TPasLLMInt32);
      public
       constructor Create(const aFile:string);
       destructor Destroy; override;
       function Encode(const aText:TPasLLMUTF8String):TPasLLMInt32DynamicArray;
     end;

{ TPasLLMStableJSON }

constructor TPasLLMStableJSON.Create(const aFile:string);
var Stream:TFileStream;
begin

 inherited Create;
 Stream:=TFileStream.Create(aFile,fmOpenRead or fmShareDenyWrite);
 try
  if (Stream.Size<2) or (Stream.Size>High(TPasLLMInt32)) then begin
   raise EReadError.Create('Invalid Stable Audio tokenizer size');
  end;
  SetLength(fText,Stream.Size);
  Stream.ReadBuffer(fText[1],length(fText));
 finally
  FreeAndNil(Stream);
 end;

 fPosition:=1;

end;

destructor TPasLLMStableJSON.Destroy;
begin
 inherited Destroy;
end;

function TPasLLMStableJSON.Next:AnsiChar;
begin

 while (fPosition<=length(fText)) and (fText[fPosition]<=#32) do begin
  inc(fPosition);
 end;

 if fPosition>length(fText) then begin
  raise EReadError.Create('Unexpected end of Stable Audio tokenizer');
 end;
 result:=fText[fPosition];

end;

function TPasLLMStableJSON.Take(const aChar:AnsiChar):boolean;
begin
 result:=Next=aChar;
 if result then begin
  inc(fPosition);
 end;
end;

procedure TPasLLMStableJSON.Expect(const aChar:AnsiChar);
begin
 if not Take(aChar) then begin
  raise EReadError.Create('Invalid Stable Audio tokenizer at '+IntToStr(fPosition));
 end;
end;

procedure TPasLLMStableJSON.SkipString;
begin

 inc(fPosition);
 while fPosition<=length(fText) do begin
  case fText[fPosition] of
   '"':begin
    inc(fPosition);
    exit;
   end;
   '\':begin
    inc(fPosition,2);
   end;
   else begin
    inc(fPosition);
   end;
  end;
 end;

 raise EReadError.Create('Unterminated tokenizer string');

end;

procedure TPasLLMStableJSON.SkipValue;
var Depth:TPasLLMInt32;
begin

 case Next of
  '{','[':begin

   Depth:=1;
   inc(fPosition);
   while (Depth>0) and (fPosition<=length(fText)) do begin
    case fText[fPosition] of
     '"':begin
      SkipString;
     end;
     '{','[':begin
      inc(Depth);
      inc(fPosition);
     end;
     '}',']':begin
      dec(Depth);
      inc(fPosition);
     end;
     else begin
      inc(fPosition);
     end;
    end;
   end;

   if Depth<>0 then begin
    raise EReadError.Create('Unterminated tokenizer object');
   end;

  end;
  '"':begin
   SkipString;
  end;
  else begin
   while (fPosition<=length(fText)) and not (fText[fPosition] in [#9,#10,#13,' ',',','}',']']) do begin
    inc(fPosition);
   end;
  end;
 end;

end;

function TPasLLMStableJSON.ReadItem:TPasJSONItem;
var Start:TPasLLMSizeInt;
begin
 Start:=fPosition;
 SkipValue;
 result:=TPasJSON.Parse(copy(fText,Start,fPosition-Start),[],TPasJSONEncoding.UTF8);
end;

function TPasLLMStableJSON.ReadString:TPasLLMUTF8String;
var Start:TPasLLMSizeInt;
    Item:TPasJSONItem;
begin

 Expect('"');
 Start:=fPosition;
 while fPosition<=length(fText) do begin
  case fText[fPosition] of
   '"':begin
    result:=copy(fText,Start,fPosition-Start);
    inc(fPosition);
    exit;
   end;
   '\':begin
    fPosition:=Start-1;
    Item:=ReadItem;
    try
     result:=TPasJSON.GetString(Item);
    finally
     FreeAndNil(Item);
    end;
    exit;
   end;
   else begin
    inc(fPosition);
   end;
  end;
 end;

 raise EReadError.Create('Unterminated tokenizer string');

end;

function TPasLLMStableJSON.ReadID:TPasLLMInt32;
begin

 if not (Next in ['0'..'9']) then begin
  raise EReadError.Create('Expected a numeric tokenizer ID');
 end;

 result:=0;
 while (fPosition<=length(fText)) and (fText[fPosition] in ['0'..'9']) do begin
  result:=(result*10)+(ord(fText[fPosition])-ord('0'));
  if result>=VocabularySize then begin
   raise EReadError.Create('Tokenizer ID outside the embedding table');
  end;
  inc(fPosition);
 end;

end;

// Select a named member without constructing a tree for its preceding siblings.
procedure TPasLLMStableJSON.Field(const aName:TPasLLMUTF8String);
var Name:TPasLLMUTF8String;
begin

 Expect('{');
 repeat
  Name:=ReadString;
  Expect(':');
  if Name=aName then begin
   exit;
  end;
  SkipValue;
 until not Take(',');

 raise EReadError.Create('Missing tokenizer field '+string(aName));

end;

function PairKey(const aLeft,aRight:TPasLLMInt32):TPasLLMUInt64;
begin
 result:=(TPasLLMUInt64(aLeft) shl 32) or TPasLLMUInt32(aRight);
end;

{ TPasLLMStableVocabulary }

constructor TPasLLMStableVocabulary.Create(const aFile:string);
var Reader:TPasLLMStableJSON;
    Added:TPasJSONItem;
    Entry:TPasJSONItemObject;
    Left,Right,Token:TPasLLMUTF8String;
    Model:TPasLLMSizeInt;
    Index,First,TokenID,Rank:TPasLLMInt32;
    Merge:TPasLLMStableMerge;
begin

 inherited Create;

 fTokens:=TPasLLMStringHashMap<TPasLLMInt32>.Create(-1);
 fAdded:=TPasLLMStringHashMap<TPasLLMInt32>.Create(-1);
 fRanks:=TPasLLMHashMap<TPasLLMUInt64,TPasLLMStableMerge>.Create(Default(TPasLLMStableMerge));
 Reader:=TPasLLMStableJSON.Create(aFile);
 try

  Reader.Field('added_tokens');
  Added:=Reader.ReadItem;
  try
   for Index:=0 to (Added as TPasJSONItemArray).Count-1 do begin
    Entry:=TPasJSONItemArray(Added).Items[Index] as TPasJSONItemObject;
    Token:=TPasJSON.GetString(Entry.Properties['content']);
    TokenID:=TPasJSON.GetInt64(Entry.Properties['id']);

    if (length(Token)=0) or ((TokenID<0) or (TokenID>=VocabularySize)) then begin
     raise EReadError.Create('Invalid literal in Stable Audio tokenizer');
    end;
    First:=ord(Token[1]);
    fMaxSpecial[First]:=max(fMaxSpecial[First],length(Token));
    fAdded.Add(Token,TokenID);
   end;
  finally
   FreeAndNil(Added);
  end;

  Reader.fPosition:=1;
  Reader.Field('model');
  Model:=Reader.fPosition;
  Reader.Field('vocab');
  Reader.Expect('{');
  repeat
   Token:=Reader.ReadString;
   Reader.Expect(':');
   TokenID:=Reader.ReadID;
   fTokens.Add(Token,TokenID);
  until not Reader.Take(',');
  Reader.Expect('}');

  Reader.fPosition:=Model;
  Reader.Field('merges');
  Reader.Expect('[');
  Rank:=0;
  repeat
   Reader.Expect('[');
   Left:=Reader.ReadString;
   Reader.Expect(',');
   Right:=Reader.ReadString;
   Reader.Expect(']');

   Merge.Token:=ID(Left+Right);
   Merge.Rank:=Rank;
   fRanks.Add(PairKey(ID(Left),ID(Right)),Merge);
   inc(Rank);
  until not Reader.Take(',');
  Reader.Expect(']');

 finally
  FreeAndNil(Reader);
 end;

 fUnknown:=ID('<unk>');
 ID(WordSpace);
 for Index:=0 to 255 do begin
  if not fTokens.TryGet(('<0x'+TPasLLMUTF8String(IntToHex(Index,2)))+'>',TokenID) then begin
   TokenID:=-1;
  end;
  fBytes[Index]:=TokenID;
 end;

end;

destructor TPasLLMStableVocabulary.Destroy;
begin
 FreeAndNil(fRanks);
 FreeAndNil(fAdded);
 FreeAndNil(fTokens);
 inherited Destroy;
end;

function TPasLLMStableVocabulary.ID(const aText:TPasLLMUTF8String):TPasLLMInt32;
begin
 if not fTokens.TryGet(aText,result) then begin
  raise EReadError.Create('Unknown symbol in Stable Audio vocabulary: '+string(aText));
 end;
end;

function TPasLLMStableVocabulary.MatchAdded(const aText:TPasLLMUTF8String;const aPosition:TPasLLMSizeInt;
                                            out aID:TPasLLMInt32):TPasLLMInt32;
begin

 result:=min(length(aText)-aPosition+1,fMaxSpecial[ord(aText[aPosition])]);
 while result>0 do begin
  if fAdded.TryGet(copy(aText,aPosition,result),aID) then begin
   exit;
  end;
  dec(result);
 end;

end;

// Merge by the checkpoint's pair priority, resolving equal ranks from left to right.
procedure TPasLLMStableVocabulary.EncodePiece(const aText:TPasLLMUTF8String;var aIDs:TPasLLMInt32DynamicArray;
                                             var aCount:TPasLLMInt32);
var Symbols:TPasLLMStableSymbols;
    Heap:TPasLLMUInt64DynamicArray;
    Symbol:TPasLLMUTF8String;
    Pair:TPasLLMStableMerge;
    Key,Last:TPasLLMUInt64;
    Size,Used,Position,Width,Index,ByteIndex,Left,Right,Slot,Child,Token:TPasLLMInt32;
    ByteFallback,PreviousUnknown:boolean;

 procedure Append(const aToken:TPasLLMInt32);
 begin
  Symbols[Used].Token:=aToken;
  Symbols[Used].Previous:=Used-1;
  Symbols[Used].Next:=Used+1;
  inc(Used);
 end;

 procedure Offer(const aLeft:TPasLLMInt32);
 var Candidate:TPasLLMUInt64;
     Merge:TPasLLMStableMerge;
     Item,Parent,Next:TPasLLMInt32;
 begin

  if aLeft<0 then begin
   exit;
  end;

  Next:=Symbols[aLeft].Next;
  if (Next<0) or (not fRanks.TryGet(PairKey(Symbols[aLeft].Token,Symbols[Next].Token),Merge)) then begin
   exit;
  end;

  Candidate:=PairKey(Merge.Rank,aLeft);
  if Size=length(Heap) then begin
   SetLength(Heap,(Size*2)+16);
  end;

  Item:=Size;
  inc(Size);
  while Item>0 do begin
   Parent:=(Item-1) div 2;
   if Heap[Parent]<=Candidate then begin
    break;
   end;
   Heap[Item]:=Heap[Parent];
   Item:=Parent;
  end;
  Heap[Item]:=Candidate;

 end;

begin

 if length(aText)=0 then begin
  exit;
 end;

 // The model replaces ASCII space by U+2581 and otherwise preserves the original code points.
 SetLength(Symbols,length(aText));
 Position:=1;
 Used:=0;
 PreviousUnknown:=false;
 while Position<=length(aText) do begin

  Width:=1;
  while ((Position+Width)<=length(aText)) and ((ord(aText[Position+Width]) and $c0)=$80) do begin
   inc(Width);
  end;

  if aText[Position]=' ' then begin
   Symbol:=WordSpace;
  end else begin
   Symbol:=copy(aText,Position,Width);
  end;

  if fTokens.TryGet(Symbol,Token) then begin
   Append(Token);
   PreviousUnknown:=false;
  end else begin

   // Some byte entries are ordinary symbols in the converted vocabulary (including tab).
   ByteFallback:=true;
   for ByteIndex:=1 to length(Symbol) do begin
    if fBytes[ord(Symbol[ByteIndex])]<0 then begin
     ByteFallback:=false;
     break;
    end;
   end;

   if ByteFallback then begin
    for ByteIndex:=1 to length(Symbol) do begin
     Append(fBytes[ord(Symbol[ByteIndex])]);
    end;
   end else if not PreviousUnknown then begin
    Append(fUnknown);
   end;
   PreviousUnknown:=not ByteFallback;

  end;
  inc(Position,Width);

 end;

 Symbols[Used-1].Next:=-1;
 Heap:=nil;
 Size:=0;
 for Index:=0 to Used-2 do begin
  Offer(Index);
 end;

 while Size>0 do begin

  // Pop the next-ranked pair and restore the binary heap.
  Key:=Heap[0];
  dec(Size);
  Last:=Heap[Size];
  Slot:=0;
  Child:=1;
  while Child<Size do begin
   if ((Child+1)<Size) and (Heap[Child+1]<Heap[Child]) then begin
    inc(Child);
   end;
   if Last<=Heap[Child] then begin
    break;
   end;
   Heap[Slot]:=Heap[Child];
   Slot:=Child;
   Child:=(Slot*2)+1;
  end;
  Heap[Slot]:=Last;

  // Discard candidates invalidated by a previous merge on either side.
  Left:=TPasLLMInt32(Key and $ffffffff);
  Right:=Symbols[Left].Next;
  if (Right<0) or (not fRanks.TryGet(PairKey(Symbols[Left].Token,Symbols[Right].Token),Pair)) then begin
   continue;
  end;
  if Pair.Rank<>TPasLLMInt32(Key shr 32) then begin
   continue;
  end;

  Symbols[Left].Token:=Pair.Token;
  Symbols[Left].Next:=Symbols[Right].Next;
  Symbols[Right].Next:=-1;
  if Symbols[Left].Next>=0 then begin
   Symbols[Symbols[Left].Next].Previous:=Left;
  end;

  Offer(Symbols[Left].Previous);
  Offer(Left);

 end;

 Index:=0;
 while (Index>=0) and (aCount<TextLength) do begin
  aIDs[aCount]:=Symbols[Index].Token;
  inc(aCount);
  Index:=Symbols[Index].Next;
 end;

end;

function TPasLLMStableVocabulary.Encode(const aText:TPasLLMUTF8String):TPasLLMInt32DynamicArray;
var Position,Start:TPasLLMSizeInt;
    Token,Count,Matched:TPasLLMInt32;
begin

 result:=nil;
 SetLength(result,TextLength);
 Count:=0;
 Position:=1;
 Start:=1;

 // Match literal tokens before normalizing spaces, including repeated tabs and newlines.
 while (Position<=length(aText)) and (Count<TextLength) do begin
  Matched:=MatchAdded(aText,Position,Token);
  if Matched=0 then begin
   inc(Position);
   continue;
  end;

  EncodePiece(copy(aText,Start,Position-Start),result,Count);
  if Count<TextLength then begin
   result[Count]:=Token;
   inc(Count);
  end;

  inc(Position,Matched);
  Start:=Position;
 end;

 if Count<TextLength then begin
  EncodePiece(copy(aText,Start,(length(aText)-Start)+1),result,Count);
 end;
 SetLength(result,Count);

end;

function PasLLMStableAudio3Tokens(const aRoot:string;const aPrompt:TPasLLMUTF8String):TPasLLMInt32DynamicArray;
var Vocabulary:TPasLLMStableVocabulary;
begin

 Vocabulary:=TPasLLMStableVocabulary.Create(IncludeTrailingPathDelimiter(aRoot)+'t5gemma-b-b-ul2/tokenizer.json');
 try
  result:=Vocabulary.Encode(aPrompt);
 finally
  FreeAndNil(Vocabulary);
 end;

end;

function Weight(const aFile:TPasLLMSafeTensorsCheckpoint;const aName:string;
                const aShape:array of TPasLLMInt32;const aType:TPasLLMSafeTensorsDataType):TPasLLMSafeTensorsTensor;
var Axis:TPasLLMInt32;
begin

 result:=aFile.Find(aName);
 if ((not assigned(result)) or (result.DataType<>aType)) or (length(result.Shape)<>length(aShape)) then begin
  raise EReadError.Create('Missing or incompatible Stable Audio text weight '+aName);
 end;

 for Axis:=0 to length(aShape)-1 do begin
  if result.Shape[Axis]<>aShape[Axis] then begin
   raise EReadError.Create('Unexpected Stable Audio text weight dimensions '+aName);
  end;
 end;

end;

function GemmaNorm(const aOps:TPasLLMCondLayers;const aFile:TPasLLMSafeTensorsCheckpoint;
                   const aName:string;const aInput:TPasLLMCondTensor):TPasLLMCondTensor;
var Values:TPasLLMFloatDynamicArray;
    Index:TPasLLMInt32;
begin

 Values:=Weight(aFile,aName+'.weight',[TextWidth],TPasLLMSafeTensorsDataType.BF16).ReadAsFloats;
 for Index:=0 to TextWidth-1 do begin
  Values[Index]:=1.0+Values[Index];
 end;
 result:=aOps.Norm(aInput,aOps.Load(Values,TextWidth));

end;

function Project(const aOps:TPasLLMCondLayers;const aFile:TPasLLMSafeTensorsCheckpoint;
                 const aName:string;const aInput:TPasLLMCondTensor;const aOutput:TPasLLMInt32):TPasLLMCondTensor;
var Tensor:TPasLLMTensor;
    Source:TPasLLMSafeTensorsTensor;
begin

 Source:=Weight(aFile,aName+'.weight',[aOutput,aInput.Width],TPasLLMSafeTensorsDataType.BF16);
 Tensor:=TPasLLMTensor.Create(aInput.Width*aOutput,TPasLLMTensorDataType.BF16);
 try
  Source.ReadData(Tensor.Values);
  result:=aOps.ProjectPacked(aInput,Tensor,nil);
 finally
  FreeAndNil(Tensor);
 end;

end;

function OutputTensor(const aOps:TPasLLMCondLayers;const aLike:TPasLLMCondTensor):TPasLLMCondTensor;
var Initial:TPasLLMFloatDynamicArray;
begin
 SetLength(Initial,aLike.Rows*aLike.Width);
 result:=aOps.Load(Initial,aLike.Width);
end;

function Rotate(const aOps:TPasLLMCondLayers;const aInput,aTable:TPasLLMCondTensor):TPasLLMCondTensor;
var GPU:TPasLLMBackendGPU;
    Row:TPasLLMInt32;
begin

 if aOps is TPasLLMCondLayersGPU then begin

  GPU:=TPasLLMCondLayersGPU(aOps).Backend;
  result:=OutputTensor(aOps,aInput);
  GPU.DispatchKernel('rope',[TPasLLMGPUBuffer(aInput.Buffer),TPasLLMGPUBuffer(result.Buffer),TPasLLMGPUBuffer(aTable.Buffer)],
                     ['headDim','heads','columns','nonInterleaved','aStride1','aStride2','yStride1','yStride2'],
                     [HeadWidth,HeadCount,aInput.Rows,1,HeadWidth,TextWidth,HeadWidth,TextWidth],1,HeadCount,aInput.Rows);

 end else begin

  result:=aInput;
  result.Values:=copy(aInput.Values);
  for Row:=0 to aInput.Rows-1 do begin
   CachedRoPEMultiHeads(@result.Values[Row*TextWidth],@aTable.Values[Row*HeadWidth],HeadCount,HeadWidth,HeadWidth,true);
  end;

 end;

end;

// All 256 context positions fit inside even the sliding layers' 4096-position window.
function Attend(const aOps:TPasLLMCondLayers;const aQuery,aKey,aValue:TPasLLMCondTensor):TPasLLMCondTensor;
const Softcap:TPasLLMFloat=50.0;
var GPU:TPasLLMBackendGPU;
    Row,KeyRow,Head,Channel,QueryOffset,KeyOffset:TPasLLMInt32;
    Scores:TPasLLMFloatDynamicArray;
    Score,MaxScore,Sum,Scale:TPasLLMFloat;
begin

 result:=OutputTensor(aOps,aQuery);
 if aOps is TPasLLMCondLayersGPU then begin

  GPU:=TPasLLMCondLayersGPU(aOps).Backend;
  GPU.DispatchKernel('attention',[TPasLLMGPUBuffer(aQuery.Buffer),TPasLLMGPUBuffer(aKey.Buffer),
                                  TPasLLMGPUBuffer(aValue.Buffer),TPasLLMGPUBuffer(result.Buffer)],
                     ['headDim','queryHeads','keyValueHeads','maximumSequenceLength','columns','qStride','kStride','vStride','yStride','softcap'],
                     [HeadWidth,HeadCount,HeadCount,aQuery.Rows,aQuery.Rows,TextWidth,TextWidth,TextWidth,TextWidth,
                      PPasLLMUInt32(@Softcap)^],HeadCount,aQuery.Rows,1);
  exit;

 end;

 SetLength(Scores,aKey.Rows);
 for Row:=0 to aQuery.Rows-1 do begin
  for Head:=0 to HeadCount-1 do begin

   // Scale and cap before softmax. Right padding is outside the compacted key sequence.
   QueryOffset:=(Row*TextWidth)+(Head*HeadWidth);
   MaxScore:=-MaxSingle;
   for KeyRow:=0 to aKey.Rows-1 do begin
    KeyOffset:=(KeyRow*TextWidth)+(Head*HeadWidth);
    Score:=0.0;
    for Channel:=0 to HeadWidth-1 do begin
     Score:=Score+(aQuery.Values[QueryOffset+Channel]*aKey.Values[KeyOffset+Channel]);
    end;
    Score:=Softcap*tanh((Score*0.125)/Softcap);
    Scores[KeyRow]:=Score;
    MaxScore:=max(MaxScore,Score);
   end;

   Sum:=0.0;
   for KeyRow:=0 to aKey.Rows-1 do begin
    Scores[KeyRow]:=exp(Scores[KeyRow]-MaxScore);
    Sum:=Sum+Scores[KeyRow];
   end;

   for KeyRow:=0 to aKey.Rows-1 do begin
    KeyOffset:=(KeyRow*TextWidth)+(Head*HeadWidth);
    Scale:=Scores[KeyRow]/Sum;
    for Channel:=0 to HeadWidth-1 do begin
     result.Values[QueryOffset+Channel]:=result.Values[QueryOffset+Channel]+(Scale*aValue.Values[KeyOffset+Channel]);
    end;
   end;

  end;
 end;

end;

function Gate(const aOps:TPasLLMCondLayers;const aGate,aUp:TPasLLMCondTensor):TPasLLMCondTensor;
var GPU:TPasLLMBackendGPU;
    Kernel:TPasLLMGPUKernel;
    Index:TPasLLMInt32;
begin

 result:=OutputTensor(aOps,aGate);
 if aOps is TPasLLMCondLayersGPU then begin

  GPU:=TPasLLMCondLayersGPU(aOps).Backend;
  Kernel:=GPU.GPUContext.GetKernel('gated',['activation'],[1]);
  GPU.BeginKernelBatch;
  try
   GPU.RecordKernel(Kernel,[TPasLLMGPUBuffer(aGate.Buffer),TPasLLMGPUBuffer(aUp.Buffer),TPasLLMGPUBuffer(result.Buffer)],
                    ['count','rows','aCount1','aCount2','aStride1','bCount1','bCount2','bStride1','yCount1','yCount2','yStride1'],
                    [FeedWidth,aGate.Rows,aGate.Rows,1,FeedWidth,aGate.Rows,1,FeedWidth,aGate.Rows,1,FeedWidth],
                    (FeedWidth+255) div 256,aGate.Rows);
  except
   GPU.EndKernelBatch(false);
   raise;
  end;
  GPU.EndKernelBatch(true);

 end else begin
  for Index:=0 to length(result.Values)-1 do begin
   result.Values[Index]:=GELU(aGate.Values[Index])*aUp.Values[Index];
  end;
 end;

end;

function EncodeLayer(const aOps:TPasLLMCondLayers;const aFile:TPasLLMSafeTensorsCheckpoint;const aLayer:TPasLLMInt32;
                     const aHidden,aRotary:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var Prefix,Attention,MLP:string;
    Input,Normalized,Query,Key,Value,Table,Branch,Residual,Up,Gated:TPasLLMCondTensor;
begin

 Prefix:=('model.encoder.layers.'+IntToStr(aLayer))+'.';
 Attention:=Prefix+'self_attn.';
 MLP:=Prefix+'mlp.';

 aOps.BeginLayer;
 try

  Input:=aOps.Load(aHidden,TextWidth);
  Table:=aOps.Load(aRotary,HeadWidth);
  Normalized:=GemmaNorm(aOps,aFile,Prefix+'pre_self_attn_layernorm',Input);
  Query:=Rotate(aOps,Project(aOps,aFile,Attention+'q_proj',Normalized,TextWidth),Table);
  Key:=Rotate(aOps,Project(aOps,aFile,Attention+'k_proj',Normalized,TextWidth),Table);
  Value:=Project(aOps,aFile,Attention+'v_proj',Normalized,TextWidth);
  Branch:=Project(aOps,aFile,Attention+'o_proj',Attend(aOps,Query,Key,Value),TextWidth);
  Residual:=aOps.Combine(Input,GemmaNorm(aOps,aFile,Prefix+'post_self_attn_layernorm',Branch),false);

  Normalized:=GemmaNorm(aOps,aFile,Prefix+'pre_feedforward_layernorm',Residual);
  Gated:=Project(aOps,aFile,MLP+'gate_proj',Normalized,FeedWidth);
  Up:=Project(aOps,aFile,MLP+'up_proj',Normalized,FeedWidth);
  Branch:=Project(aOps,aFile,MLP+'down_proj',Gate(aOps,Gated,Up),TextWidth);
  result:=aOps.Read(aOps.Combine(Residual,GemmaNorm(aOps,aFile,Prefix+'post_feedforward_layernorm',Branch),false));

 finally
  aOps.EndLayer;
 end;

end;

function PasLLMStableAudio3Text(const aRoot:string;const aPrompt:TPasLLMUTF8String;const aPool:TPasMP;
                                const aGPU:TPasLLMBackendVulkan;const aProgress:TPasLLMCountProgress):TPasLLMStableAudio3TextResult;
var IDs:TPasLLMInt32DynamicArray;
    FileName:string;
    Checkpoint:TPasLLMSafeTensorsCheckpoint;
    Embedding:TPasLLMSafeTensorsTensor;
    Padding,Hidden,Vector,Rotary:TPasLLMFloatDynamicArray;
    Ops:TPasLLMCondLayers;
    Row,Channel,Layer:TPasLLMInt32;
    Scale:TPasLLMFloat;
begin

 result:=Default(TPasLLMStableAudio3TextResult);
 if assigned(aProgress) then begin
  aProgress(0,LayerCount);
 end;

 IDs:=PasLLMStableAudio3Tokens(aRoot,aPrompt);
 SetLength(result.Mask,TextLength);
 SetLength(result.States,TextLength*TextWidth);

 // Padding has a learned row in the music checkpoint, including when every token is padded.
 FileName:=IncludeTrailingPathDelimiter(aRoot)+'model.safetensors';
 Checkpoint:=TPasLLMSafeTensorsCheckpoint.Create(FileName);
 try
  Padding:=Weight(Checkpoint,'conditioner.conditioners.prompt.padding_embedding',[TextWidth],TPasLLMSafeTensorsDataType.F32).ReadAsFloats;
 finally
  FreeAndNil(Checkpoint);
 end;

 for Row:=length(IDs) to TextLength-1 do begin
  Move(Padding[0],result.States[Row*TextWidth],TextWidth*SizeOf(TPasLLMFloat));
 end;

 if length(IDs)=0 then begin
  if assigned(aProgress) then begin
   aProgress(LayerCount,LayerCount);
  end;
  exit;
 end;

 Ops:=nil;
 FileName:=IncludeTrailingPathDelimiter(aRoot)+'t5gemma-b-b-ul2/model.safetensors';
 Checkpoint:=TPasLLMSafeTensorsCheckpoint.Create(FileName);
 try

  if assigned(aGPU) then begin
   Ops:=TPasLLMCondLayersGPU.Create(aGPU,aPool);
  end else begin
   Ops:=TPasLLMCondLayers.Create(aPool);
  end;

  // Fetch just the rows used by this prompt from the embedding table.
  Embedding:=Weight(Checkpoint,'model.encoder.embed_tokens.weight',[VocabularySize,TextWidth],TPasLLMSafeTensorsDataType.BF16);
  SetLength(Hidden,length(IDs)*TextWidth);
  SetLength(Rotary,length(IDs)*HeadWidth);
  Scale:=sqrt(TextWidth);
  for Row:=0 to length(IDs)-1 do begin
   result.Mask[Row]:=1;
   Vector:=Embedding.ReadAsFloats(TPasLLMInt64(IDs[Row])*TextWidth,TextWidth);
   for Channel:=0 to TextWidth-1 do begin
    Hidden[(Row*TextWidth)+Channel]:=Vector[Channel]*Scale;
   end;
   CachedRoPEPrepare(@Rotary[Row*HeadWidth],HeadWidth,Row,10000.0,HeadWidth);
  end;

  for Layer:=0 to LayerCount-1 do begin
   Hidden:=EncodeLayer(Ops,Checkpoint,Layer,Hidden,Rotary);
   if assigned(aProgress) then begin
    aProgress(Layer+1,LayerCount);
   end;
  end;

  Ops.BeginLayer;
  try
   Hidden:=Ops.Read(GemmaNorm(Ops,Checkpoint,'model.encoder.norm',Ops.Load(Hidden,TextWidth)));
  finally
   Ops.EndLayer;
  end;
  Move(Hidden[0],result.States[0],length(Hidden)*SizeOf(TPasLLMFloat));

 finally
  FreeAndNil(Ops);
  FreeAndNil(Checkpoint);
 end;

end;

end.
