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
unit PasLLM.Language.Tokenizer;
{$i PasLLM.inc}

interface

uses SysUtils,FLRE,PasLLM.Types,PasLLM.Loader.Language,PasLLM.Arch.ACEStep.LM.Grammar;

type TPasLLMLanguageTokenizer=class
      private
       fVocabulary:TPasLLMBPEVocabulary;
       fArchitecture:string;
       fPattern:TFLRE;
       function CreatePattern:TFLRE;
      public
       constructor Create(const aFile:TPasLLMLanguageFile;const aSize:integer);
       constructor CreateQwen3(const aTokenizerFile:string;const aSize:TPasLLMInt32);
       // Takes ownership of a byte-level vocabulary from a separate vocab/merges distribution.
       constructor CreateQwenVocabulary(const aVocabulary:TPasLLMBPEVocabulary);
       destructor Destroy; override;
       // The tokens of a text; with aLimit above zero only its first aLimit tokens, the same as those of the whole text,
       // without encoding the rest.
       function Encode(const aText:TPasLLMUTF8String;const aAllowSpecial:boolean=true;const aLimit:TPasLLMInt32=0):TPasLLMInt32DynamicArray;
       property Vocabulary:TPasLLMBPEVocabulary read fVocabulary;
     end;

implementation

uses Math,PUCU;

constructor TPasLLMLanguageTokenizer.Create(const aFile:TPasLLMLanguageFile;const aSize:integer);
var Merges:TPasLLMUTF8StringDynamicArray;
    TokenRanks:boolean;
begin

 inherited Create;
 fArchitecture:=aFile.Architecture;
 TokenRanks:=PasLLMIsQwen4(fArchitecture);

 if assigned(aFile.Header) then begin
  Merges:=nil;
  if not TokenRanks then begin
   Merges:=aFile.Header.GetStringArray('tokenizer.ggml.merges');
  end;
  fVocabulary:=TPasLLMBPEVocabulary.CreateGGUF(aFile.Header.GetStringArray('tokenizer.ggml.tokens'),Merges,
                                               aFile.Header.GetIntegerArray('tokenizer.ggml.token_type'),aSize,
                                               fArchitecture='gemma4',TokenRanks);
 end else if TokenRanks and FileExists(aFile.Directory+'tiktoken.model') then begin
  fVocabulary:=TPasLLMBPEVocabulary.CreateTikToken(aFile.Directory+'tiktoken.model',aSize,aFile.Directory+'tokenizer_config.json');
 end else begin
  fVocabulary:=TPasLLMBPEVocabulary.Create(aFile.TokenizerDirectory+'tokenizer.json',aSize,true,fArchitecture='gemma4',TokenRanks);
 end;
 fPattern:=CreatePattern;

end;

constructor TPasLLMLanguageTokenizer.CreateQwen3(const aTokenizerFile:string;const aSize:TPasLLMInt32);
begin

 inherited Create;

 fArchitecture:='qwen3';
 fVocabulary:=TPasLLMBPEVocabulary.Create(aTokenizerFile,aSize,true);
 fPattern:=CreatePattern;

end;

constructor TPasLLMLanguageTokenizer.CreateQwenVocabulary(const aVocabulary:TPasLLMBPEVocabulary);
begin

 inherited Create;

 if not assigned(aVocabulary) then begin
  raise EArgumentException.Create('A Qwen BPE vocabulary is required');
 end;
 fArchitecture:='qwen3';
 fVocabulary:=aVocabulary;
 fPattern:=CreatePattern;

end;

destructor TPasLLMLanguageTokenizer.Destroy;
begin
 fPattern.Free;
 fVocabulary.Free;
 inherited Destroy;
end;

// A tokenizer keeps its architecture and compiled pattern for its entire lifetime.
function TPasLLMLanguageTokenizer.CreatePattern:TFLRE;
const WhiteSpace='\p{Z}\x09-\x0d\x{85}';
      Prefix='[^\r\n\p{L}\p{N}]?';
      Upper='[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]';
      Lower='[\p{Ll}\p{Lm}\p{Lo}\p{M}]';
      Contractions='(?i:''s|''t|''re|''ve|''m|''ll|''d)';
      SpaceTail='|['+WhiteSpace+']*[\r\n]+|(['+WhiteSpace+']+)';
      Inkling=Prefix+Upper+'*'+Lower+'+'+Contractions+'?|'+Prefix+Upper+'+'+Lower+'*'+Contractions+
              '?|\p{N}{1,3}| ?[^'+WhiteSpace+'\p{L}\p{N}]+[\r\n/]*'+SpaceTail;
      Qwen=Contractions+'|'+Prefix+'[\p{L}\p{M}]+|\p{N}| ?[^'+WhiteSpace+'\p{L}\p{M}\p{N}]+[\r\n]*'+SpaceTail;
      Qwen3=Contractions+'|'+Prefix+'\p{L}+|\p{N}| ?[^'+WhiteSpace+'\p{L}\p{N}]+[\r\n]*'+SpaceTail;
      Liquid=Contractions+'|'+Prefix+'\p{L}+|\p{N}{1,3}| ?[^'+WhiteSpace+'\p{L}\p{N}]+[\r\n]*'+SpaceTail;
      Tekken=Prefix+Upper+'*'+Lower+'+|'+Prefix+Upper+'+'+Lower+'*|\p{N}| ?[^'+WhiteSpace+'\p{L}\p{N}]+[\r\n/]*'+SpaceTail;
begin

 if fArchitecture='inkling2_loop' then begin
  result:=TFLRE.Create(Inkling,[rfUTF8]);
 end else if fArchitecture='lfm3' then begin
  result:=TFLRE.Create(Liquid,[rfUTF8]);
 end else if fArchitecture='mistral3' then begin
  result:=TFLRE.Create(Tekken,[rfUTF8]);
 end else if fArchitecture='qwen3' then begin
  result:=TFLRE.Create(Qwen3,[rfUTF8]);
 end else if fArchitecture='gemma4' then begin
  result:=nil;
 end else begin
  result:=TFLRE.Create(Qwen,[rfUTF8]);
 end;

end;

function TPasLLMLanguageTokenizer.Encode(const aText:TPasLLMUTF8String;const aAllowSpecial:boolean;const aLimit:TPasLLMInt32):TPasLLMInt32DynamicArray;
var First,Next,ID,Size,Used:TPasLLMInt32;
    Output:TPasLLMInt32DynamicArray;
    TokenRanks:boolean;

 procedure Append(const aIDs:array of TPasLLMInt32);
 var Capacity,Limit:Int64;
 begin

  if length(aIDs)>0 then begin
   Limit:=Min(Int64(High(integer)),Int64(High(NativeInt) div SizeOf(TPasLLMInt32)));
   if length(aIDs)>Limit-Used then begin
    raise ERangeError.Create('Token count exceeds addressable memory');
   end;

   if length(Output)<Used+length(aIDs) then begin
    Capacity:=Max(Int64(Used)+length(aIDs),(Int64(length(Output))*2)+64);
    SetLength(Output,Min(Capacity,Limit));
   end;

   Move(aIDs[0],Output[Used],length(aIDs)*SizeOf(TPasLLMInt32));
   inc(Used,length(aIDs));
  end;

 end;

 procedure Ordinary(const aPiece:TPasLLMUTF8String);
 var Piece:TPasLLMUTF8String;
     Posn,Count,Last,WholeID:integer;
     Segment:TPasLLMUTF8String;
     Captures:TFLRECaptures;
 begin

  if fArchitecture='gemma4' then begin
   Append(fVocabulary.EncodePiece(aPiece));
   exit;
  end;

  if TokenRanks or (fArchitecture='inkling2_loop') or (fArchitecture='lfm3') or (fArchitecture='mistral3') then begin
   Piece:=aPiece;
  end else begin
   Piece:=PUCUUTF8Normalize(aPiece,true);
  end;
  Posn:=1;
  while (Posn<=length(Piece)) and ((aLimit<=0) or (Used<aLimit)) do begin
   if not fPattern.Match(Piece,Captures,Posn) or (Captures[0].Start<>Posn) or (Captures[0].Length<1) then begin
    raise EConvertError.Create('Failed to split UTF-8 language input');
   end;

   Count:=Captures[0].Length;
   if (Captures[1].Length>0) and (Posn+Count<=length(Piece)) then begin
    Last:=(Posn+Count)-1;
    while (ord(Piece[Last]) and $c0)=$80 do begin
     dec(Last);
    end;
    if Last>Posn then begin
     Count:=Last-Posn;
    end;
   end;

   Segment:=copy(Piece,Posn,Count);
   if TokenRanks and fVocabulary.TryOrdinaryToken(Segment,WholeID) then begin
    Append([WholeID]);
   end else if ((fArchitecture='lfm3') or (fArchitecture='mistral3')) and fVocabulary.TryToken(Segment,WholeID) then begin
    Append([WholeID]);
   end else begin
    Append(fVocabulary.EncodePiece(Segment));
   end;
   inc(Posn,Count);
  end;

 end;

begin

 if not PUCUUTF8Validate(aText) then begin
  raise EConvertError.Create('Invalid UTF-8 language input');
 end;
 TokenRanks:=PasLLMIsQwen4(fArchitecture);

 First:=1;
 Next:=1;
 Used:=0;
 while aAllowSpecial and (Next<=length(aText)) and ((aLimit<=0) or (Used<aLimit)) do begin
  ID:=fVocabulary.LiteralAt(aText,Next,Size);
  if ID<0 then begin
   inc(Next);
  end else begin
   Ordinary(copy(aText,First,Next-First));
   Append([ID]);
   inc(Next,Size);
   First:=Next;
  end;
 end;

 // The rest of the text, and with a limit only as many tokens as it allows
 if (aLimit<=0) or (Used<aLimit) then begin
  Ordinary(copy(aText,First,MaxInt));
 end;
 if (aLimit>0) and (Used>aLimit) then begin
  Used:=aLimit;
 end;
 SetLength(Output,Used);
 result:=Output;

end;

end.
