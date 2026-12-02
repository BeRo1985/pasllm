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
unit PasLLM.Arch.MiniMaxMusic3.Prompt;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.Arch.ACEStep.LM.Grammar;

function PasLLMMiniMaxPrompt(const aVocabulary:TPasLLMBPEVocabulary;const aCaption,aLyrics:TPasLLMUTF8String):TPasLLMInt32DynamicArray;

implementation

uses SysUtils,FLRE,PUCU,PasLLM.Music.Input;

const White='\p{Z}\x09-\x0d\x1c-\x1f\x{85}';

function Substitute(const aText,aPattern,aReplacement:TPasLLMUTF8String):TPasLLMUTF8String;
var Pattern:TFLRE;
begin
 Pattern:=TFLRE.Create(aPattern,[rfUTF8]);
 try
  result:=Pattern.Replace(aText,aReplacement);
 finally
  FreeAndNil(Pattern);
 end;
end;

// Caption markup may contain a field name and its value inside a single tag.
function CaptionTag(const aData:pointer;const aInput:PFLRERawByteChar;const aLength:TFLRESizeInt;
                    const aCaptures:TFLRECaptures):TFLRERawByteString;
var Inner:TPasLLMUTF8String;
begin
 SetString(Inner,aInput+aCaptures[1].Start,aCaptures[1].Length);
 Inner:=Substitute(Inner,'^['+White+']+|['+White+']+$','');
 result:=Substitute(Inner,'^([^'+White+']+)['+White+']+','$1 is ');
end;

function SectionTag(const aData:pointer;const aInput:PFLRERawByteChar;const aLength:TFLRESizeInt;
                    const aCaptures:TFLRECaptures):TFLRERawByteString;
var Tag:TPasLLMUTF8String;
begin
 SetString(Tag,aInput+aCaptures[0].Start,aCaptures[0].Length);
 result:=MusicLower(Tag,false);
end;

// Remove matching single-star delimiters only when they are not adjacent to other stars.
function Italics(const aLine:TPasLLMUTF8String):TPasLLMUTF8String;
var First,Opening,Closing:TPasLLMSizeInt;
begin

 result:='';
 First:=1;
 Opening:=Pos('*',aLine);
 while Opening>0 do begin

  Closing:=Pos('*',aLine,Opening+1);
  if Closing=0 then begin
   break;
  end;

  if ((Opening=1) or (aLine[Opening-1]<>'*')) and ((Closing>Opening+1) and
     ((Closing=length(aLine)) or (aLine[Closing+1]<>'*'))) then begin
   result:=(result+copy(aLine,First,Opening-First))+copy(aLine,Opening+1,(Closing-Opening)-1);
   First:=Closing+1;
   Opening:=Pos('*',aLine,First);
  end else begin
   Opening:=Closing;
  end;

 end;
 result:=result+copy(aLine,First,MaxInt);

end;

function CleanCaption(const aCaption:TPasLLMUTF8String):TPasLLMUTF8String;
var Pattern:TFLRE;
    Text,Line,Updated:TPasLLMUTF8String;
    First,Stop:TPasLLMSizeInt;
begin

 Pattern:=TFLRE.Create('<\|([^|]*)\|>',[rfUTF8]);
 try
  Text:=Pattern.ReplaceCallback(aCaption,nil,CaptionTag);
 finally
  FreeAndNil(Pattern);
 end;

 // Split at Unicode line boundaries before stripping line-local Markdown.
 Text:=Substitute(Text,'\r\n|[\r\x0b\x0c\x1c-\x1e\x{85}\x{2028}\x{2029}]',#10);
 result:='';
 First:=1;
 while First<=length(Text) do begin

  Stop:=Pos(#10,Text,First);
  if Stop=0 then begin
   Stop:=length(Text)+1;
  end;
  Line:=copy(Text,First,Stop-First);

  Line:=Substitute(Line,'^['+White+']{0,3}#{1,6}['+White+']+','');
  Line:=Substitute(Line,'^['+White+']*[*+-]['+White+']+','');
  Line:=Substitute(Line,'^['+White+']*\*['+White+']+','');
  while Pos('**',Line)>0 do begin
   Updated:=Substitute(Line,'\*\*([^*]+)\*\*','$1');
   if Updated=Line then begin
    break;
   end;
   Line:=Updated;
  end;
  Line:=Substitute(Italics(Line),'['+White+']+$','');

  if First>1 then begin
   result:=result+#10;
  end;
  result:=result+Line;
  First:=Stop+1;

 end;

 // Collapse repeated empty lines after removing horizontal rules, bullets and indentation.
 result:=Substitute(result,'(?m)^['+White+']*[-*_]{3,}['+White+']*$','');
 result:=Substitute(result,'\x{2022} |    ','');
 result:=Substitute(result,'\n{2,}',#10);

end;

function NormalizeLyrics(const aLyrics:TPasLLMUTF8String):TPasLLMUTF8String;
var Pattern:TFLRE;
    Captures:TFLRECaptures;
    First,Stop:TPasLLMSizeInt;
    Line:TPasLLMUTF8String;
begin

 // A line beginning with section tags contributes only those consecutive tags.
 Pattern:=TFLRE.Create('^[ \t]*((?:\[[^\]]+\][ \t]*)+)',[rfUTF8]);
 try
  result:='';
  First:=1;
  while First<=length(aLyrics)+1 do begin

   Stop:=Pos(#10,aLyrics,First);
   if Stop=0 then begin
    Stop:=length(aLyrics)+1;
   end;
   Line:=copy(aLyrics,First,Stop-First);
   if (Line<>'') and Pattern.Match(Line,Captures) then begin
    Line:=Trim(copy(Line,Captures[1].Start,Captures[1].Length));
   end;

   if First>1 then begin
    result:=result+#10;
   end;
   result:=result+Line;
   First:=Stop+1;

  end;
 finally
  FreeAndNil(Pattern);
 end;

 // Preserve the case of sung words and lowercase only the section names.
 result:=Substitute(result,'\] ',']'+#10);
 result:=Substitute(result,' \[',#10+'[');
 result:=Substitute(result,' \^ ',#10);
 Pattern:=TFLRE.Create('\[([^\]]+)\]',[rfUTF8]);
 try
  result:=('[start]'+#10)+Pattern.ReplaceCallback(result,nil,SectionTag);
 finally
  FreeAndNil(Pattern);
 end;

end;

function PasLLMMiniMaxPrompt(const aVocabulary:TPasLLMBPEVocabulary;const aCaption,aLyrics:TPasLLMUTF8String):TPasLLMInt32DynamicArray;
var Text:TPasLLMUTF8String;
    Blank:TFLRE;
    Captures:TFLRECaptures;
begin

 if (not PUCUUTF8Validate(aCaption)) or (not PUCUUTF8Validate(aLyrics)) then begin
  raise EArgumentException.Create('Invalid UTF-8 in MiniMax Music 3 prompt');
 end;

 Blank:=TFLRE.Create('^['+White+']*$',[rfUTF8]);
 try
  if ((aCaption='') or (aLyrics='')) or (Blank.Match(aCaption,Captures) or Blank.Match(aLyrics,Captures)) then begin
   raise EArgumentException.Create('MiniMax Music 3 requires a caption and lyrics');
  end;
 finally
  FreeAndNil(Blank);
 end;

 Text:=('<|im_start|><|caption_start|>'+CleanCaption(aCaption))+'<|caption_end|><|lyrics_start|>';
 Text:=(Text+NormalizeLyrics(aLyrics))+'<|lyrics_end|><|im_end|><|audio_start|>';
 result:=MusicQwenTokens(aVocabulary,Text,5000);

end;

end.
