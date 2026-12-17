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
unit PasLLM.Music.Flash.Score;
{$i PasLLM.inc}

// ABC score processing moves keys, chord symbols and notes while tracking accidentals within each bar.
interface

uses Classes,SysUtils,PasLLM.Types;

// The score can supply missing tempo, key and meter values to the plan.
type TPasLLMFlashScoreInfo=record
      Tempo:TPasLLMUTF8String;
      Key:TPasLLMUTF8String;
      Meter:TPasLLMUTF8String;
     end;

// The semitone shift applies to the whole score and the octave shift only to the vocal voice.
function PasLLMFlashScore(const aText:TPasLLMUTF8String;const aSemitones,aOctaves:TPasLLMInt32;
                          out aInfo:TPasLLMFlashScoreInfo):TPasLLMUTF8String;

implementation

uses Math;

// Diatonic spelling relates natural pitch classes to positions on the circle of fifths.
const Letters='CDEFGAB';
      Natural:array[0..6] of TPasLLMInt32=(0,2,4,5,7,9,11);
      Fifths:array[0..6] of TPasLLMInt32=(0,2,4,-1,1,3,5);
      Signs:array[-2..2] of string=('__','_','=','^','^^');

// Source and destination keys determine the diatonic step displacement.
type TPasLLMFlashKey=record
      Signature:TPasLLMInt32;
      Steps:TPasLLMInt32;
      Target:TPasLLMInt32;
     end;
     // Accidentals are tracked separately for each octave and note name.
     TPasLLMFlashBar=array[-16..16,0..6] of TPasLLMInt32;

// The signature determines the initial accidental before any note changes it.
function Accidental(const aSignature,aLetter:TPasLLMInt32):TPasLLMInt32;
begin
 result:=0;
 if (aSignature>0) and (Pos(Letters[aLetter+1],'FCGDAEB')<=aSignature) then begin
  result:=1;
 end else if (aSignature<0) and (Pos(Letters[aLetter+1],'BEADGCF')<=-aSignature) then begin
  result:=-1;
 end;
end;

// Keep the target signature between five flats and six sharps. The number
// of diatonic steps fixes both the spelling and octave of transposed notes.
function MoveKey(const aValue:string;const aShift:TPasLLMInt32;out aKey:TPasLLMFlashKey;
                 out aName:TPasLLMUTF8String):string;
var Letter,Alter,Index,Mode,NewLetter,Delta,Octaves:TPasLLMInt32;
    Value,Suffix,Kind,Root:string;
begin

 // The tonic letter can carry a sharp or flat before the mode suffix.
 result:=aValue;
 FillChar(aKey,SizeOf(TPasLLMFlashKey),#0);
 aName:='';
 Value:=Trim(aValue);
 if (Value='') or (Pos(Value[1],Letters)=0) then begin
  if aShift<>0 then begin
   raise EArgumentException.Create('Cannot transpose a score without a tonal key');
  end;
  exit;
 end;
 Letter:=Pos(Value[1],Letters)-1;
 Index:=2;
 Alter:=0;
 if (Index<=length(Value)) and CharInSet(Value[Index],['#','b']) then begin
  Alter:=1-(2*ord(Value[Index]='b'));
  inc(Index);
 end;

 // Each mode offsets the major signature by a fixed number of fifths.
 Suffix:=Trim(copy(Value,Index,MaxInt));
 Kind:=LowerCase(copy(Suffix,1,3));
 Mode:=0;
 if (Kind='m') or (Kind='min') or (Kind='aeo') then begin
  Mode:=-3;
 end else if Kind='dor' then begin
  Mode:=-2;
 end else if Kind='phr' then begin
  Mode:=-4;
 end else if Kind='lyd' then begin
  Mode:=1;
 end else if Kind='mix' then begin
  Mode:=-1;
 end else if Kind='loc' then begin
  Mode:=-5;
 end;
 aKey.Signature:=Fifths[Letter]+(Alter*7)+Mode;
 aKey.Target:=aKey.Signature;

 // The target letter determines how many octave boundaries the shift crosses.
 NewLetter:=Letter;
 Delta:=Alter;
 if aShift<>0 then begin
  aKey.Target:=((aKey.Signature+(7*aShift)+125) mod 12)-5;
  for Index:=0 to 6 do begin
   if ((aKey.Target-Mode-Fifths[Index]) mod 7)=0 then begin
    NewLetter:=Index;
    Delta:=(aKey.Target-Mode-Fifths[Index]) div 7;
    break;
   end;
  end;
  Octaves:=(Natural[Letter]+Alter+aShift-Natural[NewLetter]-Delta) div 12;
  aKey.Steps:=(NewLetter-Letter)+(7*Octaves);
 end;

 // The rewritten key retains the original mode suffix.
 Root:=Letters[NewLetter+1];
 if Delta>0 then begin
  Root:=Root+'#';
 end else if Delta<0 then begin
  Root:=Root+'b';
 end;
 if aShift<>0 then begin
  result:=Root+Suffix;
 end;
 if (Mode=0) or (Mode=-3) then begin
  aName:=TPasLLMUTF8String(StringReplace(Root,'b','♭',[]));
  if Mode=-3 then begin
   aName:=aName+' minor';
  end else begin
   aName:=aName+' major';
  end;
 end;
end;

// Quoted chord symbols can contain a separate bass note after a slash.
function MoveChord(const aText:string;const aShift,aSteps:TPasLLMInt32):string;
var Index,Letter,Target,Delta:TPasLLMInt32;
begin

 // Only the chord root and slash bass move to a new pitch class.
 result:='';
 Index:=1;
 while Index<=length(aText) do begin
  Letter:=Pos(aText[Index],Letters)-1;
  if (Letter>=0) and ((Index=1) or (aText[Index-1]='/')) then begin
   Target:=(Letter+28+aSteps) mod 7;
   Delta:=Natural[Letter]+aShift-Natural[Target];
   if (Index<length(aText)) and CharInSet(aText[Index+1],['#','b']) then begin
    inc(Index);
    inc(Delta,1-(2*ord(aText[Index]='b')));
   end;

   // The signed accidental selects the spelling nearest the target letter.
   Delta:=((Delta+54) mod 12)-6;
   if abs(Delta)>2 then begin
    result:=aText;
    exit;
   end;
   result:=result+Letters[Target+1];
   if Delta<0 then begin
    result:=result+StringOfChar('b',-Delta);
   end else begin
    result:=result+StringOfChar('#',Delta);
   end;
  end else begin
   result:=result+aText[Index];
  end;
  inc(Index);
 end;
end;

// A bar line restores the key signature in both accidental tables.
procedure ResetBar(const aKey:TPasLLMFlashKey;out aRead,aWrite:TPasLLMFlashBar);
var Index,Octave:TPasLLMInt32;
begin
 for Index:=0 to 6 do begin
  for Octave:=-16 to 16 do begin
   aRead[Octave,Index]:=Accidental(aKey.Signature,Index);
   aWrite[Octave,Index]:=Accidental(aKey.Target,Index);
  end;
 end;
end;

// A voice identifier ends before the first optional attribute.
function VoiceID(const aLine:string):string;
var Index:TPasLLMInt32;
begin
 result:=Trim(copy(aLine,3,MaxInt));
 Index:=Pos(' ',result);
 if Index>0 then begin
  SetLength(result,Index-1);
 end;
end;

// A single pass preserves annotations and transposes pitches in the current voice.
function MoveMusic(const aText,aVocal:string;const aShift,aOctaves:TPasLLMInt32;
                   var aKey:TPasLLMFlashKey;var aVoice:string;
                   var aComplete,aNote:boolean):string;
var Index,Start,Pitch,Letter,Octave,Delta,Target,Height,Offset,Alter:TPasLLMInt32;
    ReadBar,WriteBar:TPasLLMFlashBar;
    Marker:char;
    Field,Prefix:string;
    Ignored:TPasLLMUTF8String;
begin

 ResetBar(aKey,ReadBar,WriteBar);

 // The scanner distinguishes note letters from markup and quoted annotations.
 result:='';
 Index:=1;
 while Index<=length(aText) do begin
  Start:=Index;
  Marker:=aText[Index];
  if Marker='%' then begin
   result:=result+copy(aText,Index,MaxInt);
   break;
  end;
  if (Marker='[') and ((Index+2)<=length(aText)) and (aText[Index+2]=':') then begin
   Marker:=']';
  end;
  if CharInSet(Marker,['"','!','+']) or ((Marker=']') and (aText[Index]='[')) then begin
   inc(Index);
   while (Index<=length(aText)) and (aText[Index]<>Marker) do begin
    inc(Index);
   end;
   Field:=copy(aText,Start+1,Index-Start-1);
   if (Marker='"') and (aShift<>0) then begin
    Field:=MoveChord(Field,aShift,aKey.Steps);
   end else if Marker=']' then begin
    if Pos('V:',Field)=1 then begin
     aVoice:=VoiceID(Field);
    end else if Pos('K:',Field)=1 then begin
     Field:='K:'+MoveKey(copy(Field,3,MaxInt),aShift,aKey,Ignored);
     ResetBar(aKey,ReadBar,WriteBar);
    end;
   end;
   result:=result+aText[Start]+Field;
   if Index<=length(aText) then begin
    result:=result+Marker;
   end;
   inc(Index);
   continue;
  end;

  // A bar line clears accidentals before the next note.
  if Marker='|' then begin
   aComplete:=aComplete or aNote;
   ResetBar(aKey,ReadBar,WriteBar);
  end else if CharInSet(Marker,['z','Z']) then begin
   aNote:=true;
  end;
  Delta:=0;
  while (Index<=length(aText)) and CharInSet(aText[Index],['^','_','=']) do begin
   inc(Delta,ord(aText[Index]='^')-ord(aText[Index]='_'));
   inc(Index);
  end;
  if (Index>length(aText)) or not CharInSet(aText[Index],['A'..'G','a'..'g']) then begin
   result:=result+copy(aText,Start,(Index-Start)+1);
   inc(Index);
   continue;
  end;
  aNote:=true;

  // The input octave and explicit accidental determine the sounding pitch.
  Letter:=Pos(UpCase(aText[Index]),Letters)-1;
  Octave:=ord(aText[Index]>='a');
  Prefix:=copy(aText,Start,Index-Start);
  inc(Index);
  while (Index<=length(aText)) and CharInSet(aText[Index],[',','''']) do begin
   inc(Octave,1-(2*ord(aText[Index]=',')));
   inc(Index);
  end;
  if (abs(Octave)>10) or (abs(Delta)>2) then begin
   raise EArgumentException.Create('Invalid ABC pitch');
  end;
  if Prefix<>'' then begin
   ReadBar[Octave,Letter]:=Delta;
  end;

  // The diatonic offset selects a note name while the semitone offset fixes the pitch.
  Pitch:=(Octave*12)+Natural[Letter]+ReadBar[Octave,Letter]+aShift;
  Offset:=(Octave*7)+Letter+aKey.Steps;
  Target:=(Offset+112) mod 7;
  Height:=(Offset-Target) div 7;
  Alter:=Pitch-(Height*12)-Natural[Target];
  if aShift<>0 then begin
   if abs(Alter)>2 then begin
    raise EArgumentException.Create('ABC transposition would require a triple accidental');
   end;
   Prefix:='';
   if WriteBar[Height,Target]<>Alter then begin
    Prefix:=Signs[Alter];
    WriteBar[Height,Target]:=Alter;
   end;
  end;

  // The vocal adjustment affects only the octave marks.
  if aVoice=aVocal then begin
   inc(Height,aOctaves);
  end;
  if Height>0 then begin
   result:=result+Prefix+LowerCase(Letters[Target+1])+StringOfChar('''',Height-1);
  end else begin
   result:=result+Prefix+Letters[Target+1]+StringOfChar(',',-Height);
  end;
 end;

end;

// The header identifies the vocal voice and the musical defaults for the plan.
function PasLLMFlashScore(const aText:TPasLLMUTF8String;const aSemitones,aOctaves:TPasLLMInt32;
                          out aInfo:TPasLLMFlashScoreInfo):TPasLLMUTF8String;
var Lines:TStringList;
    Index,Slash,Equals,Numerator,Denominator:TPasLLMInt32;
    Line,Value,Vocal,Voice:string;
    Tempo:TPasLLMDouble;
    Key:TPasLLMFlashKey;
    Body,Complete,Note:boolean;
begin

 // The permitted shifts keep all octave indices within the accidental tables.
 if (abs(aSemitones)>12) or (abs(aOctaves)>2) or (length(aText)>1048576) then begin
  raise EArgumentException.Create('Invalid Flash score length or transposition');
 end;
 aInfo.Tempo:='';
 aInfo.Key:='';
 aInfo.Meter:='';
 Lines:=TStringList.Create;
 try
  Lines.Text:=Trim(string(aText));

  // Voice declarations may name the vocal part after the first voice.
  Vocal:='';
  Voice:='';
  for Index:=0 to Lines.Count-1 do begin
   Line:=Trim(Lines[Index]);
   if Pos('V:',Line)=1 then begin
    if Voice='' then begin
     Voice:=VoiceID(Line);
    end;
    if (Vocal='') and (Pos('vocal',LowerCase(Line))>0) then begin
     Vocal:=VoiceID(Line);
    end;
   end;
  end;
  if Vocal='' then begin
   Vocal:=Voice;
  end;

  // The body starts at the key declaration and may switch voices between bars.
  Body:=false;
  Complete:=false;
  Note:=false;
  FillChar(Key,SizeOf(TPasLLMFlashKey),#0);
  result:='';
  for Index:=0 to Lines.Count-1 do begin
   Line:=Trim(Lines[Index]);
   if (length(Line)>=2) and (Line[2]=':') and CharInSet(Line[1],['A'..'Z','a'..'z']) then begin
    Value:=Trim(copy(Line,3,MaxInt));
    Slash:=Pos('/',Value);
    Equals:=Pos('=',Value);
    if Line[1]='K' then begin
     Line:='K:'+MoveKey(Value,aSemitones,Key,aInfo.Key);
     Body:=true;
    end else if (Line[1]='M') and (Slash>1) and not Body then begin
     aInfo.Meter:=TPasLLMUTF8String(copy(Value,1,Slash-1));
    end else if (Line[1]='Q') and (Slash>1) and (Equals>Slash) and not Body then begin
     Numerator:=StrToIntDef(copy(Value,1,Slash-1),0);
     Denominator:=StrToIntDef(copy(Value,Slash+1,Equals-Slash-1),0);
     if (Numerator>0) and (Denominator>0) and
        TryStrToFloat(copy(Value,Equals+1,MaxInt),Tempo,TFormatSettings.Invariant) then begin
      Tempo:=Tempo*4.0*Numerator/Denominator;
      if (Tempo>0) and (Tempo<=300) then begin
       aInfo.Tempo:=TPasLLMUTF8String(FormatFloat('0.#',Tempo,TFormatSettings.Invariant));
      end;
     end;
    end else if (Line[1]='V') and Body then begin
     Voice:=VoiceID(Line);
    end;
   end else if Body then begin
    Line:=MoveMusic(Line,Vocal,aSemitones,aOctaves,Key,Voice,Complete,Note);
   end;

   // Line boundaries and untouched notation survive the transformation.
   if Index>0 then begin
    result:=result+#10;
   end;
   if (aSemitones=0) and (aOctaves=0) then begin
    Line:=Lines[Index];
   end;
   result:=result+TPasLLMUTF8String(Line);
  end;

  // A supplied score must end outside the model's control syntax.
  if (not Complete) or (Pos('</abc>',string(result))>0) or (Pos('<|',string(result))>0) then begin
   raise EArgumentException.Create('Expected ABC with a key header and at least one complete bar');
  end;
 finally
  FreeAndNil(Lines);
 end;

end;

end.
