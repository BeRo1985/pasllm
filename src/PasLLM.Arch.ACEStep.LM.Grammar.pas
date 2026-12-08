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
unit PasLLM.Arch.ACEStep.LM.Grammar;
{$i PasLLM.inc}

interface

uses SysUtils,Classes,PasJSON,PasLLM.Types,PasLLM.Collections;

type TPasLLMLMPhase=(Metadata,Codes);
     TPasLLMLMField=(Opening,BPM,Duration,KeyScale,Language,TimeSignature,Closing,Finished);
     TPasLLMLMTokenPaths=array of TPasLLMInt32DynamicArray;
     TPasLLMLMTokenMap=TPasLLMStringHashMap<TPasLLMInt32>;
     TPasLLMLMMergeMap=TPasLLMHashMap<TPasLLMUInt64,TPasLLMInt32>;

     // Token bytes, token IDs and merge ranks of a byte-pair vocabulary.
     { TPasLLMBPEVocabulary }
     TPasLLMBPEVocabulary=class
      private
       fTokens:TPasLLMUTF8StringDynamicArray;
       fIDs:TPasLLMLMTokenMap;
       fRanks:TPasLLMLMMergeMap;
       fUnicodePieces:boolean;
       fLiteral:array of boolean;
       fSpecial:array of boolean;
       fMaxLiteral:array[0..255] of integer;
       procedure AddLiteral(const aID:integer);
       procedure FillReservedTokens;
       function PairRank(const aLeft,aRight:TPasLLMInt32;out aRank:TPasLLMInt32):boolean;
       procedure MergeLongPiece(var aPieces:TPasLLMInt32DynamicArray;var aCount:TPasLLMInt32);
      public
       constructor Create(const aFile:string;const aSize:TPasLLMInt32;const aRawBytes:boolean=false;const aUnicodePieces:boolean=false;
                          const aTokenRanks:boolean=false);
       constructor CreateGGUF(const aTokens,aMerges:TPasLLMUTF8StringDynamicArray;const aTypes:array of Int64;const aSize:integer;
                              const aUnicodePieces:boolean=false;const aTokenRanks:boolean=false);
       constructor CreateTikToken(const aFile:string;const aSize:TPasLLMInt32;const aControlFile:string='');
       destructor Destroy; override;
       class function DecodeBase64(const aText:RawByteString):RawByteString; static;
       function Token(const aText:TPasLLMUTF8String):TPasLLMInt32;
       function TryToken(const aText:TPasLLMUTF8String;out aToken:TPasLLMInt32):boolean;
       function TryOrdinaryToken(const aText:TPasLLMUTF8String;out aToken:TPasLLMInt32):boolean;
       function IsSpecial(const aID:TPasLLMInt32):boolean;
       function Text(const aID:TPasLLMInt32):TPasLLMUTF8String;
       function EncodePiece(const aText:TPasLLMUTF8String;const aEndOfWord:TPasLLMUTF8String=''):TPasLLMInt32DynamicArray;
       function LiteralAt(const aText:TPasLLMUTF8String;const aPosition:integer;out aLength:integer):integer;
     end;

     // Extends text tokenization with the five-hertz audio-code vocabulary.
     { TPasLLMLMVocabulary }
     TPasLLMLMVocabulary=class(TPasLLMBPEVocabulary)
      private
       fCodes:TPasLLMInt32DynamicArray;
       fCodeByToken:TPasLLMInt32DynamicArray;
       fEOS:TPasLLMInt32;
      public
       constructor Create(const aFile:string;const aSize:TPasLLMInt32);
       destructor Destroy; override;
       function FieldTokens(const aText:TPasLLMUTF8String):TPasLLMInt32DynamicArray;
       function Code(const aToken:TPasLLMInt32):TPasLLMInt32;
       property Codes:TPasLLMInt32DynamicArray read fCodes;
       property EOS:TPasLLMInt32 read fEOS;
     end;

     // Tracks allowed tokens while decoding metadata and audio codes.
     { TPasLLMLMGrammar }
     TPasLLMLMGrammar=class
      private
       fVocabulary:TPasLLMLMVocabulary;
       fPhase:TPasLLMLMPhase;
       fField:TPasLLMLMField;
       fLabel:TPasLLMUTF8String;
       fPrefix:TPasLLMInt32DynamicArray;
       fPaths:array[TPasLLMLMField] of TPasLLMLMTokenPaths;
       fCount:TPasLLMInt32;
       fTarget:TPasLLMInt32;
       fDuration:TPasLLMInt32;
       procedure Enter(const aField:TPasLLMLMField);
      public
       constructor Create(const aVocabulary:TPasLLMLMVocabulary;const aPhase:TPasLLMLMPhase;const aSeconds:TPasLLMInt32;
                          const aKnownBPM:TPasLLMInt32=0);
       destructor Destroy; override;
       function Allowed(const aLogits:TPasLLMFloatDynamicArray):TPasLLMInt32DynamicArray;
       procedure Advance(const aToken:TPasLLMInt32);
       property Duration:TPasLLMInt32 read fDuration;
     end;

implementation

uses PasLLM.Loader.Native;

// Decodes standard Base64 text with optional padding, for the TikToken vocabularies.
class function TPasLLMBPEVocabulary.DecodeBase64(const aText:RawByteString):RawByteString;
var Index,Count,Bits,Value:TPasLLMInt32;
    Character:AnsiChar;
begin

 SetLength(result,((length(aText)*3) div 4)+3);
 Count:=0;
 Bits:=0;
 Value:=0;

 for Index:=1 to length(aText) do begin

  Character:=aText[Index];
  case Character of
   'A'..'Z':begin
    Value:=(Value shl 6) or (ord(Character)-ord('A'));
   end;
   'a'..'z':begin
    Value:=(Value shl 6) or ((ord(Character)-ord('a'))+26);
   end;
   '0'..'9':begin
    Value:=(Value shl 6) or ((ord(Character)-ord('0'))+52);
   end;
   '+':begin
    Value:=(Value shl 6) or 62;
   end;
   '/':begin
    Value:=(Value shl 6) or 63;
   end;
   else begin
    // Padding and whitespace end no group of their own.
    continue;
   end;
  end;

  // Each complete byte of the collected bits goes out.
  inc(Bits,6);
  if Bits>=8 then begin
   dec(Bits,8);
   inc(Count);
   result[Count]:=AnsiChar((Value shr Bits) and $ff);
   Value:=Value and ((1 shl Bits)-1);
  end;

 end;

 SetLength(result,Count);

end;

function MergeKey(const aLeft,aRight:TPasLLMInt32):TPasLLMUInt64;
begin
 result:=(TPasLLMUInt64(TPasLLMUInt32(aLeft)) shl 32) or TPasLLMUInt32(aRight);
end;

// Copy slices UTF8String by byte. Find the ASCII separator in the same units on both compilers.
function MergeSeparator(const aPair:TPasLLMUTF8String):TPasLLMSizeInt;
begin

 for result:=1 to length(aPair) do begin
  if aPair[result]=' ' then begin
   exit;
  end;
 end;

 result:=0;

end;

{ TPasLLMBPEVocabulary }

// Load token bytes and merge ranks from the tokenizer file.
constructor TPasLLMBPEVocabulary.Create(const aFile:string;const aSize:TPasLLMInt32;const aRawBytes,aUnicodePieces,aTokenRanks:boolean);
var Stream:TFileStream;
    Root:TPasJSONItem;
    Model,Vocab,Entry:TPasJSONItemObject;
    Added,Merges,Pair:TPasJSONItemArray;
    Index,Separator,ID:TPasLLMInt32;
    Left,Right,Joined:TPasLLMUTF8String;

 procedure Insert(const aText:TPasLLMUTF8String;const aID:TPasLLMInt32);
 begin
  if (aID<0) or (aID>=aSize) then begin
   raise EArgumentException.Create('Tokenizer ID outside the model vocabulary');
  end;
  fTokens[aID]:=aText;
  fIDs.Add(aText,aID);
 end;

begin

 inherited Create;
 fUnicodePieces:=aUnicodePieces;
 fIDs:=TPasLLMLMTokenMap.Create(-1);
 SetLength(fTokens,aSize);
 SetLength(fLiteral,aSize);
 SetLength(fSpecial,aSize);
 Stream:=TFileStream.Create(aFile,fmOpenRead or fmShareDenyWrite);

 try

  Root:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);

  try

   Model:=(Root as TPasJSONItemObject).Properties['model'] as TPasJSONItemObject;
   Vocab:=Model.Properties['vocab'] as TPasJSONItemObject;

   for Index:=0 to Vocab.Count-1 do begin
    if fUnicodePieces then begin
     Insert(Vocab.Keys[Index],TPasJSON.GetInt64(Vocab.Values[Index]));
    end else begin
     Insert(TPasLLMNativeModelWriter.TokenBytes(Vocab.Keys[Index],true,not aRawBytes),TPasJSON.GetInt64(Vocab.Values[Index]));
    end;
   end;

   // Special tokens are UTF-8 literals outside the byte-level BPE vocabulary.
   Added:=(Root as TPasJSONItemObject).Properties['added_tokens'] as TPasJSONItemArray;

   if assigned(Added) then begin
    for Index:=0 to Added.Count-1 do begin
     Entry:=Added.Items[Index] as TPasJSONItemObject;
     ID:=TPasJSON.GetInt64(Entry.Properties['id']);
     Insert(TPasJSON.GetString(Entry.Properties['content']),ID);
     AddLiteral(ID);
     fSpecial[ID]:=TPasJSON.GetBoolean(Entry.Properties['special']);
    end;
   end;

   // A ranked byte vocabulary gives each possible join its token ID as its priority.
   if aTokenRanks then begin
    FillReservedTokens;
    exit;
   end;

   // Retain pair ranks for encoding the metadata value alternatives.
   fRanks:=TPasLLMLMMergeMap.Create(-1);
   Merges:=Model.Properties['merges'] as TPasJSONItemArray;

   for Index:=0 to Merges.Count-1 do begin
    if Merges.Items[Index] is TPasJSONItemArray then begin
     Pair:=Merges.Items[Index] as TPasJSONItemArray;
     Left:=TPasJSON.GetString(Pair.Items[0]);
     Right:=TPasJSON.GetString(Pair.Items[1]);
    end else begin

     // Earlier tokenizer.json files join both byte-alphabet strings with an ASCII space.
     Joined:=TPasJSON.GetString(Merges.Items[Index]);
     Separator:=MergeSeparator(Joined);
     if (Separator<=1) or (Separator>=length(Joined)) then begin
      raise EReadError.Create('Invalid byte-pair merge');
     end;

     Left:=copy(Joined,1,Separator-1);
     Right:=copy(Joined,Separator+1,MaxInt);

    end;

    if not fUnicodePieces then begin
     Left:=TPasLLMNativeModelWriter.TokenBytes(Left,true,not aRawBytes);
     Right:=TPasLLMNativeModelWriter.TokenBytes(Right,true,not aRawBytes);
    end;
    fRanks.Add(MergeKey(Token(Left),Token(Right)),Index);
   end;

  finally
   Root.Free;
  end;

 finally
  Stream.Free;
 end;

end;

// Load the tokenizer's byte tokens and merge ranks.
constructor TPasLLMBPEVocabulary.CreateGGUF(const aTokens,aMerges:TPasLLMUTF8StringDynamicArray;
                                            const aTypes:array of Int64;const aSize:integer;const aUnicodePieces,aTokenRanks:boolean);
var Index,Separator:integer;
    Left,Right:TPasLLMUTF8String;
begin

 inherited Create;
 fUnicodePieces:=aUnicodePieces;
 if (length(aTokens)>aSize) or (length(aTypes)<>length(aTokens)) then begin
  raise EReadError.Create('Inconsistent GGUF tokenizer dimensions');
 end;
 fIDs:=TPasLLMLMTokenMap.Create(-1);
 SetLength(fTokens,aSize);
 SetLength(fLiteral,aSize);
 SetLength(fSpecial,aSize);

 for Index:=0 to high(aTokens) do begin
  fSpecial[Index]:=aTypes[Index] in [2,3,5];
  if aTypes[Index] in [3,4] then begin
   fTokens[Index]:=aTokens[Index];
   AddLiteral(Index);
  end else if fUnicodePieces then begin
   fTokens[Index]:=aTokens[Index];
  end else if aTypes[Index]<>5 then begin
   fTokens[Index]:=TPasLLMNativeModelWriter.TokenBytes(aTokens[Index],true,false);
  end;
  if fTokens[Index]<>'' then begin
   fIDs.Add(fTokens[Index],Index);
  end;
 end;

 // The GGUF and SafeTensors forms of a ranked byte vocabulary encode the same joins.
 if aTokenRanks then begin
  FillReservedTokens;
  exit;
 end;

 fRanks:=TPasLLMLMMergeMap.Create(-1);
 for Index:=0 to high(aMerges) do begin
  Separator:=MergeSeparator(aMerges[Index]);
  if (Separator<=1) or (Separator>=length(aMerges[Index])) then begin
   raise EReadError.Create('Invalid GGUF token merge');
  end;
  Left:=copy(aMerges[Index],1,Separator-1);
  Right:=copy(aMerges[Index],Separator+1,MaxInt);
  if not fUnicodePieces then begin
   Left:=TPasLLMNativeModelWriter.TokenBytes(Left,true,false);
   Right:=TPasLLMNativeModelWriter.TokenBytes(Right,true,false);
  end;
  fRanks.Add(MergeKey(Token(Left),Token(Right)),Index);
 end;

end;

// Name the unused control slots omitted by exports of the Qwen4 vocabulary.
procedure TPasLLMBPEVocabulary.FillReservedTokens;
var Index:TPasLLMInt32;
    Name:TPasLLMUTF8String;
begin

 for Index:=0 to length(fTokens)-1 do begin
  if fTokens[Index]='' then begin
   Name:='<|reserved_token_'+IntToStr(Index)+'|>';
   fTokens[Index]:=Name;
   fIDs.Add(Name,Index);
   AddLiteral(Index);
   fSpecial[Index]:=true;
  end;
 end;

end;

procedure TPasLLMBPEVocabulary.AddLiteral(const aID:integer);
var Key:byte;
begin

 if fTokens[aID]<>'' then begin
  fLiteral[aID]:=true;
  Key:=ord(fTokens[aID][1]);
  if length(fTokens[aID])>fMaxLiteral[Key] then begin
   fMaxLiteral[Key]:=length(fTokens[aID]);
  end;
 end;

end;

function TPasLLMBPEVocabulary.LiteralAt(const aText:TPasLLMUTF8String;const aPosition:integer;out aLength:integer):integer;
var Count,ID:integer;
begin

 Count:=fMaxLiteral[ord(aText[aPosition])];
 if Count>length(aText)-aPosition+1 then begin
  Count:=length(aText)-aPosition+1;
 end;
 while Count>0 do begin
  if TryToken(copy(aText,aPosition,Count),ID) and fLiteral[ID] then begin
   aLength:=Count;
   result:=ID;
   exit;
  end;
  dec(Count);
 end;

 aLength:=0;
 result:=-1;

end;

constructor TPasLLMBPEVocabulary.CreateTikToken(const aFile:string;const aSize:TPasLLMInt32;const aControlFile:string);
var Lines:TStringList;
    Stream:TFileStream;
    Root:TPasJSONItem;
    Added,Entry:TPasJSONItemObject;
    Index,Rank,Separator,Previous:TPasLLMInt32;
    Line:string;
    Bytes:AnsiString;
    Piece:TPasLLMUTF8String;
begin

 inherited Create;
 fIDs:=TPasLLMLMTokenMap.Create(-1);
 SetLength(fTokens,aSize);
 Lines:=TStringList.Create;

 try

  // TikToken stores arbitrary byte strings as base64 followed by their merge rank.
  Lines.LoadFromFile(aFile);

  if (Lines.Count>aSize) or ((aControlFile='') and (Lines.Count<>aSize)) then begin
   raise EReadError.Create('Unexpected TikToken vocabulary size');
  end;

  for Index:=0 to Lines.Count-1 do begin

   Line:=Lines[Index];
   Separator:=Pos(' ',Line);

   if ((((Separator<2) or (not TryStrToInt(copy(Line,Separator+1,MaxInt),Rank))) or
      (Rank<0)) or (Rank>=Lines.Count)) or (fTokens[Rank]<>'') then begin
    raise EReadError.Create('Invalid TikToken rank');
   end;

   Bytes:=DecodeBase64(copy(Line,1,Separator-1));
   SetString(Piece,PAnsiChar(Bytes),length(Bytes));

   if (Piece='') or fIDs.TryGet(Piece,Previous) then begin
    raise EReadError.Create('Invalid or duplicate TikToken byte sequence');
   end;

   fTokens[Rank]:=Piece;
   fIDs.Add(Piece,Rank);

  end;

  // The text model describes its control IDs separately from the mergeable bytes.
  if aControlFile<>'' then begin
   SetLength(fLiteral,aSize);
   SetLength(fSpecial,aSize);
   Stream:=TFileStream.Create(aControlFile,fmOpenRead or fmShareDenyWrite);
   try
    Root:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
    try
     Added:=(Root as TPasJSONItemObject).Properties['added_tokens_decoder'] as TPasJSONItemObject;
     if not assigned(Added) then begin
      raise EReadError.Create('Missing tokenizer control vocabulary');
     end;

     for Index:=0 to Added.Count-1 do begin
      Entry:=Added.Values[Index] as TPasJSONItemObject;
      Piece:=TPasJSON.GetString(Entry.Properties['content']);
      if (not TryStrToInt(Added.Keys[Index],Rank)) or (Rank<Lines.Count) or (Rank>=aSize) or
         (Piece='') or (fTokens[Rank]<>'') or fIDs.TryGet(Piece,Previous) then begin
       raise EReadError.Create('Invalid tokenizer control vocabulary');
      end;
      fTokens[Rank]:=Piece;
      fIDs.Add(Piece,Rank);
      AddLiteral(Rank);
      fSpecial[Rank]:=TPasJSON.GetBoolean(Entry.Properties['special'],true);
     end;
     FillReservedTokens;
    finally
     FreeAndNil(Root);
    end;
   finally
    FreeAndNil(Stream);
   end;
  end;

 finally
  FreeAndNil(Lines);
 end;

end;

destructor TPasLLMBPEVocabulary.Destroy;
begin
 FreeAndNil(fRanks);
 FreeAndNil(fIDs);
 inherited Destroy;
end;

function TPasLLMBPEVocabulary.Token(const aText:TPasLLMUTF8String):TPasLLMInt32;
begin
 if not fIDs.TryGet(aText,result) then begin
  raise EArgumentException.Create('Missing LM token '+string(aText));
 end;
end;

function TPasLLMBPEVocabulary.TryToken(const aText:TPasLLMUTF8String;out aToken:TPasLLMInt32):boolean;
begin
 result:=fIDs.TryGet(aText,aToken);
end;

function TPasLLMBPEVocabulary.TryOrdinaryToken(const aText:TPasLLMUTF8String;out aToken:TPasLLMInt32):boolean;
begin
 result:=fIDs.TryGet(aText,aToken) and ((length(fLiteral)=0) or (not fLiteral[aToken]));
end;

function TPasLLMBPEVocabulary.IsSpecial(const aID:TPasLLMInt32):boolean;
begin
 result:=(aID>=0) and (aID<length(fSpecial)) and fSpecial[aID];
end;

function TPasLLMBPEVocabulary.Text(const aID:TPasLLMInt32):TPasLLMUTF8String;
var ByteValue:TPasLLMInt32;
begin
 if (aID<0) or (aID>=length(fTokens)) then begin
  raise EArgumentException.Create('Invalid vocabulary ID');
 end;
 result:=fTokens[aID];
 if fUnicodePieces then begin
  if (length(result)=6) and (copy(result,1,3)='<0x') and (result[6]='>') and
     TryStrToInt('$'+copy(result,4,2),ByteValue) then begin
   result:=TPasLLMRawByteChar(ByteValue);
  end else begin
   result:=TPasLLMNativeModelWriter.TokenBytes(result,false,false);
  end;
 end;
end;

function TPasLLMBPEVocabulary.PairRank(const aLeft,aRight:TPasLLMInt32;out aRank:TPasLLMInt32):boolean;
begin
 if assigned(fRanks) then begin
  result:=fRanks.TryGet(MergeKey(aLeft,aRight),aRank);
 end else begin
  result:=TryOrdinaryToken(fTokens[aLeft]+fTokens[aRight],aRank);
 end;
end;

// Keep one heap entry per mergeable pair. Original left positions break rank ties after any number of merges.
procedure TPasLLMBPEVocabulary.MergeLongPiece(var aPieces:TPasLLMInt32DynamicArray;var aCount:TPasLLMInt32);
type TPasLLMBPELink=record
      Previous:TPasLLMInt32;
      Next:TPasLLMInt32;
      Rank:TPasLLMInt32;
      Slot:TPasLLMInt32;
     end;
     TPasLLMBPELinks=array of TPasLLMBPELink;
var Links:TPasLLMBPELinks;
    Heap:TPasLLMInt32DynamicArray;
    Count,Index,Left,Right,Next:TPasLLMInt32;

 function Earlier(const aLeft,aRight:TPasLLMInt32):boolean;
 begin
  result:=(Links[aLeft].Rank<Links[aRight].Rank) or ((Links[aLeft].Rank=Links[aRight].Rank) and (aLeft<aRight));
 end;

 procedure Put(const aSlot,aPosition:TPasLLMInt32);
 begin
  Heap[aSlot]:=aPosition;
  Links[aPosition].Slot:=aSlot;
 end;

 // Restore the heap and its reverse slot indices after an insertion, replacement or priority change.
 procedure Repair(const aSlot,aPosition:TPasLLMInt32);
 var Slot,Parent,Child:TPasLLMInt32;
 begin

  Slot:=aSlot;
  while Slot>0 do begin
   Parent:=(Slot-1) div 2;
   if not Earlier(aPosition,Heap[Parent]) then begin
    break;
   end;
   Put(Slot,Heap[Parent]);
   Slot:=Parent;
  end;

  while Slot<(Count div 2) do begin
   Child:=(Slot*2)+1;
   if ((Child+1)<Count) and Earlier(Heap[Child+1],Heap[Child]) then begin
    inc(Child);
   end;
   if not Earlier(Heap[Child],aPosition) then begin
    break;
   end;
   Put(Slot,Heap[Child]);
   Slot:=Child;
  end;

  Put(Slot,aPosition);

 end;

 procedure Remove(const aPosition:TPasLLMInt32);
 var Slot:TPasLLMInt32;
 begin
  Slot:=Links[aPosition].Slot;
  if Slot>=0 then begin
   Links[aPosition].Slot:=-1;
   dec(Count);
   if Slot<Count then begin
    Repair(Slot,Heap[Count]);
   end;
  end;
 end;

 procedure Refresh(const aPosition:TPasLLMInt32);
 var Rank,Slot,Right:TPasLLMInt32;
 begin

  Right:=Links[aPosition].Next;
  if (Right<0) or (not PairRank(aPieces[aPosition],aPieces[Right],Rank)) then begin
   Remove(aPosition);
   exit;
  end;

  Links[aPosition].Rank:=Rank;
  Slot:=Links[aPosition].Slot;
  if Slot<0 then begin
   Slot:=Count;
   inc(Count);
  end;
  Repair(Slot,aPosition);

 end;

begin

 // The linked sequence keeps stable positions, so no suffix needs to move during a merge.
{$ifdef cpu32}
 if aCount>(high(TPasLLMSizeInt) div SizeOf(TPasLLMBPELink)) then begin
  raise ERangeError.Create('BPE piece exceeds addressable link storage');
 end;
{$endif}
 SetLength(Links,aCount);
 SetLength(Heap,aCount-1);
 for Index:=0 to aCount-1 do begin
  Links[Index].Previous:=Index-1;
  Links[Index].Next:=Index+1;
  Links[Index].Slot:=-1;
 end;
 Links[aCount-1].Next:=-1;

 Count:=0;
 for Index:=0 to aCount-2 do begin
  Refresh(Index);
 end;

 // Only the two edges touching the merged symbol can acquire a different priority.
 while Count>0 do begin

  Left:=Heap[0];
  Right:=Links[Left].Next;
  if assigned(fRanks) then begin
   aPieces[Left]:=Token(fTokens[aPieces[Left]]+fTokens[aPieces[Right]]);
  end else begin
   aPieces[Left]:=Links[Left].Rank;
  end;

  Remove(Right);
  Next:=Links[Right].Next;
  Links[Left].Next:=Next;
  if Next>=0 then begin
   Links[Next].Previous:=Left;
  end;
  Refresh(Left);
  if Links[Left].Previous>=0 then begin
   Refresh(Links[Left].Previous);
  end;

 end;

 // Compact the surviving sequence in place once, after all merges.
 aCount:=0;
 Index:=0;
 while Index>=0 do begin
  aPieces[aCount]:=aPieces[Index];
  inc(aCount);
  Index:=Links[Index].Next;
 end;

end;

// Apply ranked byte-pair merges to a single pretokenized piece.
function TPasLLMBPEVocabulary.EncodePiece(const aText,aEndOfWord:TPasLLMUTF8String):TPasLLMInt32DynamicArray;
var Pieces:TPasLLMInt32DynamicArray;
    Count,Index,Best,Rank,Lowest,First,Next,ID:TPasLLMInt32;
    Symbol:TPasLLMUTF8String;
begin

 // Byte positions are one-based and retain a signed end sentinel.
 if length(aText)>{$ifdef cpu32}(high(TPasLLMSizeInt) div SizeOf(TPasLLMInt32)){$else}(high(TPasLLMInt32)-1){$endif} then begin
  raise ERangeError.Create('BPE piece exceeds addressable token storage');
 end;
 Count:=length(aText);
 SetLength(Pieces,Count);

 if fUnicodePieces then begin

  // Start with Unicode scalars and use byte fallback only for scalars outside the vocabulary.
  First:=1;
  Count:=0;
  while First<=length(aText) do begin
   Next:=First+1;
   while (Next<=length(aText)) and ((ord(aText[Next]) and $c0)=$80) do begin
    inc(Next);
   end;

   Symbol:=copy(aText,First,Next-First);
   if Symbol=' ' then begin
    Symbol:=#$e2#$96#$81;
   end;
   if TryToken(Symbol,ID) then begin
    Pieces[Count]:=ID;
    inc(Count);
   end else begin
    for Index:=First to Next-1 do begin
     Pieces[Count]:=Token('<0x'+IntToHex(ord(aText[Index]),2)+'>');
     inc(Count);
    end;
   end;

   First:=Next;
  end;

 end else begin
  for Index:=0 to Count-1 do begin
   Pieces[Index]:=Token(copy(aText,Index+1,1));
  end;
  // CLIP seeds BPE with a distinct final-byte token before applying the ordinary merge ranks.
  if (Count>0) and (aEndOfWord<>'') then begin
   Pieces[Count-1]:=Token(copy(aText,Count,1)+aEndOfWord);
  end;
 end;

 // Short words fit a tiny linear scan. Entire chat turns use local heap updates.
 if Count>16 then begin
  MergeLongPiece(Pieces,Count);
  SetLength(Pieces,Count);
  result:=Pieces;
  exit;
 end;

 while Count>1 do begin

  Lowest:=High(TPasLLMInt32);
  Best:=-1;

  for Index:=0 to Count-2 do begin

   if PairRank(Pieces[Index],Pieces[Index+1],Rank) and (Rank<Lowest) then begin
    Best:=Index;
    Lowest:=Rank;
   end;

  end;

  if Best<0 then begin
   break;
  end;

  Pieces[Best]:=Token(fTokens[Pieces[Best]]+fTokens[Pieces[Best+1]]);

  for Index:=Best+1 to Count-2 do begin
   Pieces[Index]:=Pieces[Index+1];
  end;

  dec(Count);

 end;

 SetLength(Pieces,Count);
 result:=Pieces;

end;

{ TPasLLMLMVocabulary }

// Map the language-model vocabulary onto audio codes and the end token.
constructor TPasLLMLMVocabulary.Create(const aFile:string;const aSize:TPasLLMInt32);
var Index,ID:TPasLLMInt32;
begin

 inherited Create(aFile,aSize);

 // Resolve every semantic code by name so callers receive codec indices independent of vocabulary order.
 fEOS:=Token('<|im_end|>');
 SetLength(fCodeByToken,aSize);
 FillChar(fCodeByToken[0],aSize*SizeOf(TPasLLMInt32),$ff);
 SetLength(fCodes,64000);

 for Index:=0 to length(fCodes)-1 do begin
  ID:=Token(('<|audio_code_'+IntToStr(Index))+'|>');
  fCodes[Index]:=ID;
  fCodeByToken[ID]:=Index;
 end;

end;

destructor TPasLLMLMVocabulary.Destroy;
begin
 inherited Destroy;
end;

function TPasLLMLMVocabulary.Code(const aToken:TPasLLMInt32):TPasLLMInt32;
begin
 if (aToken<0) or (aToken>=length(fCodeByToken)) then begin
  raise EArgumentException.Create('Invalid semantic token ID');
 end;
 result:=fCodeByToken[aToken];
end;

// Construct the token paths accepted for one metadata field.
function TPasLLMLMVocabulary.FieldTokens(const aText:TPasLLMUTF8String):TPasLLMInt32DynamicArray;
var First,Position:TPasLLMInt32;
    Kind:TPasLLMInt32;

 function Category(const aChar:AnsiChar):TPasLLMInt32;
 begin
  case aChar of
   'a'..'z','A'..'Z':begin
    result:=1;
   end;
   '0'..'9':begin
    result:=2;
   end;
   else begin
    result:=3;
   end;
  end;
 end;

begin

 result:=nil;
 Position:=1;

 while Position<=length(aText) do begin

  First:=Position;

  if ((aText[Position]=' ') and (Position<length(aText))) and (Category(aText[Position+1])<>2) then begin
   inc(Position);
  end;

  Kind:=Category(aText[Position]);
  inc(Position);

  // Qwen separates digits individually and attaches an optional preceding space to a word or symbol.
  if Kind<>2 then begin
   while ((Position<=length(aText)) and (aText[Position]<>' ')) and (Category(aText[Position])=Kind) do begin
    inc(Position);
   end;
  end;

  result:=Concat(result,EncodePiece(copy(aText,First,Position-First)));

 end;

end;

{ TPasLLMLMGrammar }

// Prepare the metadata fields and requested number of five-hertz audio codes.
constructor TPasLLMLMGrammar.Create(const aVocabulary:TPasLLMLMVocabulary;const aPhase:TPasLLMLMPhase;const aSeconds,aKnownBPM:TPasLLMInt32);
// Accepted ASCII and UTF-8 spellings for musical accidentals.
const AccidentalCount=5;
      Accidentals:array[0..AccidentalCount-1] of TPasLLMUTF8String=
       (
        '',
        '#',
        'b',
        #$e2#$99#$af,
        #$e2#$99#$ad
       );
      Languages='ar az bg bn ca cs da de el en es fa fi fr he hi hr ht hu id is it ja ko la lt ms ne nl no pa pl pt ro ru sa sk sr sv sw ta te th tl tr uk ur vi yue zh unknown';
var Index,Accidental:TPasLLMInt32;
    Note:AnsiChar;
    List:TStringList;
    Counts:array[TPasLLMLMField] of TPasLLMInt32;
    Field:TPasLLMLMField;

 procedure Add(const aField:TPasLLMLMField;const aValue:TPasLLMUTF8String);
 var Count:TPasLLMInt32;
 begin
  Count:=Counts[aField];
  if Count=length(fPaths[aField]) then begin
   SetLength(fPaths[aField],(Count*2)+16);
  end;

  // Store the complete token sequence for this field value.
  fPaths[aField][Count]:=fVocabulary.FieldTokens(' '+aValue);
  inc(Counts[aField]);
 end;

begin

 inherited Create;

 if ((not assigned(aVocabulary)) or (aSeconds<0)) or (aSeconds>(High(TPasLLMInt32) div 5)) then begin
  raise EArgumentException.Create('Invalid 5-Hz generation parameters');
 end;

 fVocabulary:=aVocabulary;
 fPhase:=aPhase;
 fTarget:=aSeconds*5;

 if fPhase=TPasLLMLMPhase.Codes then begin
  exit;
 end;

 // A value path is tokenized in field context, including its leading space.
 FillChar(Counts,SizeOf(Counts),#0);

 if aKnownBPM>0 then begin
  Add(TPasLLMLMField.BPM,IntToStr(aKnownBPM));
 end else begin
  for Index:=30 to 300 do begin
   Add(TPasLLMLMField.BPM,IntToStr(Index));
  end;
 end;

 for Index:=10 to 600 do begin
  Add(TPasLLMLMField.Duration,IntToStr(Index));
 end;

 // Enumerate each spelling and mode of the musical key.
 for Note:='A' to 'G' do begin
  for Accidental:=0 to length(Accidentals)-1 do begin
   Add(TPasLLMLMField.KeyScale,(Note+Accidentals[Accidental])+' major');
   Add(TPasLLMLMField.KeyScale,(Note+Accidentals[Accidental])+' minor');
  end;
 end;

 // Tokenize each language code as a separate value.
 List:=TStringList.Create;

 try
  ExtractStrings([' '],[],PChar(Languages),List);

  for Index:=0 to List.Count-1 do begin
   Add(TPasLLMLMField.Language,List[Index]);
  end;
 finally
  List.Free;
 end;

 // The time-signature field supports two, three, four or six beats.
 for Index:=2 to 6 do begin
  if Index<>5 then begin
   Add(TPasLLMLMField.TimeSignature,IntToStr(Index));
  end;
 end;

 // Trim the construction capacity before the grammar reads its value paths.
 for Field:=Low(TPasLLMLMField) to High(TPasLLMLMField) do begin
  SetLength(fPaths[Field],Counts[Field]);
 end;

 Enter(TPasLLMLMField.Opening);

end;

destructor TPasLLMLMGrammar.Destroy;
begin
 inherited Destroy;
end;

// Start a metadata field with its fixed label and an empty token prefix.
procedure TPasLLMLMGrammar.Enter(const aField:TPasLLMLMField);
// Field markers emitted by the metadata grammar.
const Labels:array[TPasLLMLMField] of TPasLLMUTF8String=
       (
        '<think>',
        'bpm:',
        'duration:',
        'keyscale:',
        'language:',
        'timesignature:',
        '',
        ''
       );
begin
 fField:=aField;
 fPrefix:=nil;
 fLabel:=Labels[fField];
end;

// Mark the next token IDs permitted by the current grammar state.
function TPasLLMLMGrammar.Allowed(const aLogits:TPasLLMFloatDynamicArray):TPasLLMInt32DynamicArray;
var Index,LengthPrefix,ID,Count,Best:TPasLLMInt32;
    Path:TPasLLMInt32DynamicArray;
    Seen:TPasLLMUInt8DynamicArray;
begin

 result:=nil;

 if fPhase=TPasLLMLMPhase.Codes then begin
  if fCount<fTarget then begin
   result:=fVocabulary.Codes;
  end else begin
   result:=TPasLLMInt32DynamicArray.Create(fVocabulary.EOS);
  end;

  exit;
 end;

 // For fixed labels the longest remaining prefix that is a single token is forced.
 if fLabel<>'' then begin
  for Index:=length(fLabel) downto 1 do begin
   if fVocabulary.fIDs.TryGet(copy(fLabel,1,Index),ID) then begin
    result:=TPasLLMInt32DynamicArray.Create(ID);
    exit;
   end;
  end;

  raise EArgumentException.Create('Cannot tokenize metadata label');
 end;

 if fField>=TPasLLMLMField.Closing then begin
  result:=TPasLLMInt32DynamicArray.Create(fVocabulary.EOS);
  exit;
 end;

 // Enumerate the next token of every legal value that still matches the generated prefix.
 LengthPrefix:=length(fPrefix);
 SetLength(Seen,length(aLogits));
 SetLength(result,length(fPaths[fField])+1);
 Count:=0;

 for Index:=0 to length(fPaths[fField])-1 do begin

  Path:=fPaths[fField][Index];

  if (length(Path)<LengthPrefix) or ((LengthPrefix>0) and (not CompareMem(Pointer(Path),Pointer(fPrefix),LengthPrefix*SizeOf(TPasLLMInt32)))) then begin
   continue;
  end;

  if length(Path)=LengthPrefix then begin
   ID:=fVocabulary.Token(#10);
  end else begin
   ID:=Path[LengthPrefix];
  end;

  if Seen[ID]=0 then begin
   Seen[ID]:=1;
   result[Count]:=ID;
   inc(Count);
  end;

 end;

 SetLength(result,Count);

 if Count=0 then begin
  raise EInvalidOp.Create('Metadata value has no continuation');
 end;

 // The language field chooses its most likely first token before sampling.
 if (fField=TPasLLMLMField.Language) and (LengthPrefix=0) then begin

  Best:=result[0];

  for Index:=1 to Count-1 do begin
   ID:=result[Index];

   if (aLogits[ID]>aLogits[Best]) or ((aLogits[ID]=aLogits[Best]) and (ID<Best)) then begin
    Best:=ID;
   end;
  end;

  result:=TPasLLMInt32DynamicArray.Create(Best);

 end;

end;

// Consume the selected token and advance to the next grammar state.
procedure TPasLLMLMGrammar.Advance(const aToken:TPasLLMInt32);
var Index:TPasLLMInt32;
    Value:TPasLLMUTF8String;
begin

 if fPhase=TPasLLMLMPhase.Codes then begin
  inc(fCount);
 end else if fLabel<>'' then begin

  Delete(fLabel,1,length(fVocabulary.Text(aToken)));

  if (fField=TPasLLMLMField.Opening) and (fLabel='') then begin
   if aToken=fVocabulary.Token(#10) then begin
    Enter(TPasLLMLMField.BPM);
   end else begin
    fLabel:=#10;
   end;
  end;

 end else if aToken=fVocabulary.Token(#10) then begin

  // Publish the inferred seconds only after the last digit of the duration field.
  if fField=TPasLLMLMField.Duration then begin

   Value:='';

   for Index:=0 to length(fPrefix)-1 do begin
    Value:=Value+fVocabulary.Text(fPrefix[Index]);
   end;

   fDuration:=StrToInt(Trim(Value));

  end;

  Enter(succ(fField));

 end else if aToken=fVocabulary.EOS then begin
  Enter(TPasLLMLMField.Finished);
 end else begin
  fPrefix:=Concat(fPrefix,TPasLLMInt32DynamicArray.Create(aToken));
 end;

end;

end.
