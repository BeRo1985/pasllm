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
unit PasLLM.Arch.StableDiffusion.Unigram;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.Collections;

type { TPasLLMStableDiffusionUnigram }
     TPasLLMStableDiffusionUnigram=class
      private
       fPieces:TPasLLMStringHashMap<TPasLLMInt32>;
       fAdded:TPasLLMStringHashMap<TPasLLMInt32>;
       fScores:TPasLLMFloatDynamicArray;
       fUnknown:TPasLLMInt32;
       fEnd:TPasLLMInt32;
       fPad:TPasLLMInt32;
       fMaxPiece:TPasLLMInt32;
       fAddedPrefix:array[0..255] of TPasLLMInt32;
       fUnknownScore:TPasLLMDouble;
       fMarker:TPasLLMUTF8String;
       fTrie:TPasLLMUInt32DynamicArray;
       fReplacements:TPasLLMRawByteString;
       procedure LoadCharsMap(const aEncoded:TPasLLMRawByteString);
       function ReplacePrefix(const aText:TPasLLMUTF8String;const aFirst,aLimit:TPasLLMInt32;out aValue:TPasLLMUTF8String):boolean;
       function Normalize(const aText:TPasLLMUTF8String):TPasLLMUTF8String;
       procedure EncodeWord(const aWord:TPasLLMUTF8String;var aTokens:TPasLLMInt32DynamicArray;var aCount:TPasLLMInt32);
       procedure EncodePart(const aText:TPasLLMUTF8String;var aTokens:TPasLLMInt32DynamicArray;var aCount:TPasLLMInt32);
      public
       constructor Create(const aFile:string);
       destructor Destroy; override;
       function Encode(const aPrompt:TPasLLMUTF8String;const aLength:TPasLLMInt32):TPasLLMInt32DynamicArray;
     end;

implementation

uses Classes,SysUtils,Math,PasJSON,PUCU,PasLLM.Arch.ACEStep.LM.Grammar;

constructor TPasLLMStableDiffusionUnigram.Create(const aFile:string);
var Stream:TFileStream;
    Root:TPasJSONItem;
    Config,Model,Entry,Pre:TPasJSONItemObject;
    Vocab,Pair,Added,Normalizers:TPasJSONItemArray;
    Index,ID:TPasLLMInt32;
    Token:TPasLLMUTF8String;
begin

 inherited Create;

 fPieces:=TPasLLMStringHashMap<TPasLLMInt32>.Create(-1);
 fAdded:=TPasLLMStringHashMap<TPasLLMInt32>.Create(-1);
 Stream:=TFileStream.Create(aFile,fmOpenRead or fmShareDenyWrite);
 try
  Root:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
  try
   Config:=Root as TPasJSONItemObject;
   Model:=Config.Properties['model'] as TPasJSONItemObject;
   Pre:=Config.Properties['pre_tokenizer'] as TPasJSONItemObject;
   if (TPasJSON.GetString(Model.Properties['type'])<>'Unigram') or
      (TPasJSON.GetString(Pre.Properties['type'])<>'Metaspace') or
      (TPasJSON.GetString(Pre.Properties['prepend_scheme'],'always')<>'always') or
      TPasJSON.GetBoolean(Model.Properties['byte_fallback']) then begin
    raise EConvertError.Create('Expected a T5 metaspace Unigram tokenizer');
   end;
   fMarker:=TPasJSON.GetString(Pre.Properties['replacement']);
   if fMarker='' then begin
    raise EConvertError.Create('Missing T5 metaspace');
   end;

   Vocab:=Model.Properties['vocab'] as TPasJSONItemArray;
   SetLength(fScores,Vocab.Count);
   fUnknown:=TPasJSON.GetInt64(Model.Properties['unk_id'],2);
   if (fUnknown<0) or (fUnknown>=Vocab.Count) then begin
    raise EConvertError.Create('Invalid T5 unknown token');
   end;

   fUnknownScore:=0.0;
   for Index:=0 to Vocab.Count-1 do begin
    Pair:=Vocab.Items[Index] as TPasJSONItemArray;
    Token:=TPasJSON.GetString(Pair.Items[0]);
    fScores[Index]:=TPasJSON.GetNumber(Pair.Items[1]);
    fUnknownScore:=min(fUnknownScore,fScores[Index]);
    fPieces.Add(Token,Index);
    fMaxPiece:=max(fMaxPiece,length(Token));
   end;
   fUnknownScore:=fUnknownScore-10.0;

   // Added tokens split the raw text before the sentence-piece normalizer and Viterbi search.
   Added:=Config.Properties['added_tokens'] as TPasJSONItemArray;
   for Index:=0 to Added.Count-1 do begin
    Entry:=Added.Items[Index] as TPasJSONItemObject;
    Token:=TPasJSON.GetString(Entry.Properties['content']);
    ID:=TPasJSON.GetInt64(Entry.Properties['id'],-1);
    if (Token='') or (ID<0) then begin
     raise EConvertError.Create('Invalid T5 added token');
    end;
    fAdded.Add(Token,ID);
    fAddedPrefix[ord(Token[1])]:=max(fAddedPrefix[ord(Token[1])],length(Token));
   end;
   if (not fPieces.TryGet('</s>',fEnd)) or (not fPieces.TryGet('<pad>',fPad)) then begin
    raise EConvertError.Create('Missing T5 EOS or padding token');
   end;

   Entry:=Config.Properties['normalizer'] as TPasJSONItemObject;
   if TPasJSON.GetString(Entry.Properties['type'])<>'Sequence' then begin
    raise EConvertError.Create('Expected a T5 tokenizer normalization sequence');
   end;
   Normalizers:=Entry.Properties['normalizers'] as TPasJSONItemArray;
   for Index:=0 to Normalizers.Count-1 do begin
    Entry:=Normalizers.Items[Index] as TPasJSONItemObject;
    Token:=TPasJSON.GetString(Entry.Properties['type']);
    if Token='Precompiled' then begin
     LoadCharsMap(TPasJSON.GetString(Entry.Properties['precompiled_charsmap']));
    end else if Token='Strip' then begin
     if TPasJSON.GetBoolean(Entry.Properties['strip_left'],false) or (not TPasJSON.GetBoolean(Entry.Properties['strip_right'],true)) then begin
      raise EConvertError.Create('Unsupported T5 whitespace stripping');
     end;
    end else if Token='Replace' then begin
     if (TPasJSON.GetString((Entry.Properties['pattern'] as TPasJSONItemObject).Properties['Regex'])<>' {2,}') or
        (TPasJSON.GetString(Entry.Properties['content'])<>fMarker) then begin
      raise EConvertError.Create('Unsupported T5 whitespace substitution');
     end;
    end else begin
     raise EConvertError.Create('Unsupported T5 tokenizer normalizer '+Token);
    end;
   end;

  finally
   Root.Free;
  end;
 finally
  Stream.Free;
 end;

end;

destructor TPasLLMStableDiffusionUnigram.Destroy;
begin

 FreeAndNil(fAdded);
 FreeAndNil(fPieces);

 inherited Destroy;

end;

procedure TPasLLMStableDiffusionUnigram.LoadCharsMap(const aEncoded:TPasLLMRawByteString);
var Decoded:TPasLLMRawByteString;
    Size:TPasLLMUInt32;
    Index:TPasLLMInt32;

 function ReadLE(const aPosition:TPasLLMInt32):TPasLLMUInt32;
 begin
  result:=ord(Decoded[aPosition]) or (ord(Decoded[aPosition+1]) shl 8) or
          (ord(Decoded[aPosition+2]) shl 16) or (TPasLLMUInt32(ord(Decoded[aPosition+3])) shl 24);
 end;

begin

 Decoded:=TPasLLMBPEVocabulary.DecodeBase64(aEncoded);
 if length(Decoded)<8 then begin
  raise EConvertError.Create('Truncated SentencePiece character map');
 end;
 Size:=ReadLE(1);
 if (Size<4) or ((Size mod 4)<>0) or (Size>TPasLLMUInt32(length(Decoded)-4)) then begin
  raise EConvertError.Create('Invalid SentencePiece character map');
 end;

 SetLength(fTrie,Size div 4);
 for Index:=0 to high(fTrie) do begin
  fTrie[Index]:=ReadLE(5+(Index*4));
 end;
 fReplacements:=copy(Decoded,Size+5,MaxInt);

end;

function TPasLLMStableDiffusionUnigram.ReplacePrefix(const aText:TPasLLMUTF8String;const aFirst,aLimit:TPasLLMInt32;
                                                    out aValue:TPasLLMUTF8String):boolean;
var Position,Node,ByteValue,First,Last:TPasLLMUInt32;
    Entry:TPasLLMUInt32;

 function Offset(const aEntry:TPasLLMUInt32):TPasLLMUInt32;
 begin
  result:=(aEntry shr 10) shl ((aEntry and $200) shr 6);
 end;

begin

 result:=false;
 if length(fTrie)=0 then begin
  exit;
 end;

 Node:=Offset(fTrie[0]);
 for Position:=aFirst to aLimit-1 do begin
  ByteValue:=ord(aText[Position]);
  Node:=Node xor ByteValue;
  if (ByteValue=0) or (Node>=TPasLLMUInt32(length(fTrie))) then begin
   exit;
  end;
  Entry:=fTrie[Node];
  if (Entry and $800000ff)<>ByteValue then begin
   exit;
  end;

  Node:=Node xor Offset(Entry);
  if (Entry and $100)<>0 then begin
   if Node>=TPasLLMUInt32(length(fTrie)) then begin
    raise EConvertError.Create('Invalid SentencePiece trie leaf');
   end;
   First:=(fTrie[Node] and $7fffffff)+1;
   Last:=First;
   while (Last<=TPasLLMUInt32(length(fReplacements))) and (fReplacements[Last]<>#0) do begin
    inc(Last);
   end;
   if Last>TPasLLMUInt32(length(fReplacements)) then begin
    raise EConvertError.Create('Unterminated SentencePiece normalization string');
   end;
   aValue:=copy(fReplacements,First,Last-First);
   result:=true;
   exit;
  end;
 end;

end;

function TPasLLMStableDiffusionUnigram.Normalize(const aText:TPasLLMUTF8String):TPasLLMUTF8String;
var First,Next,Last,Probe:TPasLLMInt32;
    Code,NextCode,Category:TPasLLMUInt32;
    Replacement:TPasLLMUTF8String;
begin

 result:='';
 First:=1;
 while First<=length(aText) do begin

  // The tokenizers precompiled normalizer tries a short grapheme before its individual scalars.
  Next:=First;
  Code:=PUCUUTF8CodeUnitGetCharAndInc(aText,Next);
  Last:=Next;
  while Last<=length(aText) do begin
   Probe:=Last;
   NextCode:=PUCUUTF8CodeUnitGetCharAndInc(aText,Probe);
   Category:=PUCUUnicodeGetCategoryFromTable(NextCode);
   if (not (Category in [PUCUUnicodeCategoryMn,PUCUUnicodeCategoryMc,PUCUUnicodeCategoryMe])) and
      (NextCode<>$200d) and (not ((Code=13) and (NextCode=10))) then begin
    break;
   end;
   Last:=Probe;
  end;

  if ((Last-First)<6) and ReplacePrefix(aText,First,Last,Replacement) then begin
   result:=result+Replacement;
   First:=Last;
  end else begin
   while First<Last do begin
    Next:=First;
    PUCUUTF8CodeUnitGetCharAndInc(aText,Next);
    if ReplacePrefix(aText,First,Next,Replacement) then begin
     result:=result+Replacement;
    end else begin
     result:=result+copy(aText,First,Next-First);
    end;
    First:=Next;
   end;
  end;

 end;

end;

procedure TPasLLMStableDiffusionUnigram.EncodeWord(const aWord:TPasLLMUTF8String;var aTokens:TPasLLMInt32DynamicArray;var aCount:TPasLLMInt32);
type TNode=record
      Score:TPasLLMDouble;
      Previous:TPasLLMInt32;
      ID:TPasLLMInt32;
     end;
     TNodes=array of TNode;
var Nodes:TNodes;
    Backward:TPasLLMInt32DynamicArray;
    First,Next,Limit,Size,ID,Last,Used,Index:TPasLLMInt32;
    HasScalar:boolean;

 procedure Offer(const aEnd,aID:TPasLLMInt32;const aScore:TPasLLMDouble);
 var Score:TPasLLMDouble;
 begin
  Score:=Nodes[First].Score+aScore;
  if (Nodes[aEnd].Previous=0) or (Score>Nodes[aEnd].Score) then begin
   Nodes[aEnd].Previous:=First;
   Nodes[aEnd].Score:=Score;
   Nodes[aEnd].ID:=aID;
  end;
 end;

begin

 // Viterbi maximizes the sum of piece scores; unknowns cost ten log units below the least likely piece.
 SetLength(Nodes,length(aWord)+2);
 First:=1;
 while First<=length(aWord) do begin
  Next:=First;
  PUCUUTF8CodeUnitGetCharAndInc(aWord,Next);
  HasScalar:=false;

  if (First=1) or (Nodes[First].Previous<>0) then begin
   Limit:=min(fMaxPiece,(length(aWord)-First)+1);
   for Size:=Next-First to Limit do begin
    if fPieces.TryGet(copy(aWord,First,Size),ID) then begin
     Offer(First+Size,ID,fScores[ID]);
     HasScalar:=HasScalar or (Size=(Next-First));
    end;
   end;
   if not HasScalar then begin
    Offer(Next,fUnknown,fUnknownScore);
   end;
  end;
  First:=Next;
 end;

 First:=length(aWord)+1;
 SetLength(Backward,length(aWord));
 Used:=0;
 Last:=-1;
 while First>1 do begin
  ID:=Nodes[First].ID;
  if (ID<>fUnknown) or (Last<>fUnknown) then begin
   Backward[Used]:=ID;
   inc(Used);
  end;
  Last:=ID;
  First:=Nodes[First].Previous;
 end;

 for Index:=Used-1 downto 0 do begin
  if aCount>=length(aTokens)-1 then begin
   break;
  end;
  aTokens[aCount]:=Backward[Index];
  inc(aCount);
 end;

end;

procedure TPasLLMStableDiffusionUnigram.EncodePart(const aText:TPasLLMUTF8String;var aTokens:TPasLLMInt32DynamicArray;var aCount:TPasLLMInt32);
var Clean:TPasLLMUTF8String;
    Position,First:TPasLLMInt32;
begin

 Clean:=Normalize(aText);
 Position:=1;
 while (Position<=length(Clean)) and (aCount<length(aTokens)-1) do begin

  // Spaces and existing metaspace markers separate words. Each nonempty word gets one leading marker.
  if Clean[Position]=' ' then begin
   inc(Position);
   continue;
  end;
  if copy(Clean,Position,length(fMarker))=fMarker then begin
   inc(Position,length(fMarker));
   continue;
  end;

  First:=Position;
  while (Position<=length(Clean)) and (Clean[Position]<>' ') and (copy(Clean,Position,length(fMarker))<>fMarker) do begin
   inc(Position);
  end;

  EncodeWord(fMarker+copy(Clean,First,Position-First),aTokens,aCount);

 end;

end;

function TPasLLMStableDiffusionUnigram.Encode(const aPrompt:TPasLLMUTF8String;const aLength:TPasLLMInt32):TPasLLMInt32DynamicArray;
var First,Position,Size,Used,ID:TPasLLMInt32;
begin

 if (not PUCUUTF8Validate(aPrompt)) or (aLength<1) then begin
  raise EArgumentException.Create('T5 needs valid UTF-8 and a positive token limit');
 end;

 result:=nil;
 SetLength(result,aLength);
 Used:=0;
 Position:=1;
 First:=1;

 while (Position<=length(aPrompt)) and (Used<aLength-1) do begin
  Size:=min(fAddedPrefix[ord(aPrompt[Position])],(length(aPrompt)-Position)+1);
  while (Size>0) and (not fAdded.TryGet(copy(aPrompt,Position,Size),ID)) do begin
   dec(Size);
  end;

  if Size>0 then begin
   EncodePart(copy(aPrompt,First,Position-First),result,Used);
   if Used<aLength-1 then begin
    result[Used]:=ID;
    inc(Used);
   end;

   inc(Position,Size);
   First:=Position;
  end else begin
   inc(Position);
  end;
 end;

 EncodePart(copy(aPrompt,First,MaxInt),result,Used);
 result[Used]:=fEnd;
 for Position:=Used+1 to high(result) do begin
  result[Position]:=fPad;
 end;

end;

end.
