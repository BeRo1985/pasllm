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
unit PasLLM.Music.Score;
{$i PasLLM.inc}

interface

uses SysUtils,PasLLM.Types;

type EPasLLMMusicScore=class(EArgumentException);

     TPasLLMMusicVoice=(Vocal,Instrumental);

     TPasLLMMusicNote=record
      StartTick:TPasLLMInt64;
      DurationTicks:TPasLLMInt64;
      Pitch:TPasLLMInt32;
     end;
     PPasLLMMusicNote=^TPasLLMMusicNote;
     TPasLLMMusicNotes=array of TPasLLMMusicNote;

     TPasLLMMusicNoteTrack=record
      TicksPerQuarter:TPasLLMInt32;
      Notes:TPasLLMMusicNotes;
     end;

     TPasLLMMusicNoteTracks=record
      Melody:TPasLLMMusicNoteTrack;
      Chords:TPasLLMMusicNoteTrack;
      Drums:TPasLLMMusicNoteTrack;
     end;

     TPasLLMMusicChord=record
      StartTick:TPasLLMInt64;
      Symbol:TPasLLMUTF8String;
     end;
     TPasLLMMusicChords=array of TPasLLMMusicChord;

     TPasLLMMusicTempo=record
      StartTick:TPasLLMInt64;
      QuarterNotesPerMinute:TPasLLMInt32;
     end;
     TPasLLMMusicTempos=array of TPasLLMMusicTempo;

     TPasLLMMusicScore=record
      TicksPerQuarter:TPasLLMInt32;
      MeterNumerator:TPasLLMInt32;
      MeterDenominator:TPasLLMInt32;
      PickupTicks:TPasLLMInt64;
      LengthTicks:TPasLLMInt64;
      Key:TPasLLMUTF8String;
      Tempos:TPasLLMMusicTempos;
      Voices:array[TPasLLMMusicVoice] of TPasLLMMusicNotes;
      Chords:TPasLLMMusicChords;
      function IsEmpty:boolean;
     end;

function PasLLMYuE2ScoreABC(const aScore:TPasLLMMusicScore):TPasLLMUTF8String;

implementation

function TPasLLMMusicScore.IsEmpty:boolean;
begin

 result:=((TicksPerQuarter=0) and (MeterNumerator=0)) and (MeterDenominator=0);
 result:=result and (((PickupTicks=0) and (LengthTicks=0)) and (Key=''));
 result:=result and ((length(Tempos)=0) and (length(Chords)=0));
 result:=result and ((length(Voices[TPasLLMMusicVoice.Vocal])=0) and (length(Voices[TPasLLMMusicVoice.Instrumental])=0));

end;

// Reduce tick durations to exact multiples or fractions of a sixteenth note.
function NoteLength(const aTicks:TPasLLMInt64;const aPPQ:TPasLLMInt32):TPasLLMUTF8String;
var Numerator,Denominator,Left,Right,Remainder:TPasLLMInt64;
begin

 Numerator:=aTicks*4;
 Denominator:=aPPQ;
 Left:=Numerator;
 Right:=Denominator;

 while Right<>0 do begin
  Remainder:=Left mod Right;
  Left:=Right;
  Right:=Remainder;
 end;

 Numerator:=Numerator div Left;
 Denominator:=Denominator div Left;
 result:='';

 if (Numerator<>1) or (Denominator<>1) then begin
  result:=IntToStr(Numerator);
 end;

 if Denominator<>1 then begin
  result:=(result+'/')+IntToStr(Denominator);
 end;

end;

// Spell MIDI pitches absolutely, including cancellations in other keys or after accidentals.
function NotePitch(const aPitch:TPasLLMInt32;const aExplicitNatural:boolean):TPasLLMUTF8String;
const Names:AnsiString='CCDDEFFGGAAB';
var Degree,Octave:TPasLLMInt32;
    Letter:AnsiChar;
begin

 Degree:=aPitch mod 12;
 Octave:=(aPitch div 12)-1;
 Letter:=Names[Degree+1];

 if Octave>=5 then begin
  Letter:=AnsiChar(ord(Letter)+32);
 end;

 if Degree in [1,3,6,8,10] then begin
  result:='^'+Letter;
 end else if aExplicitNatural then begin
  result:='='+Letter;
 end else begin
  result:=Letter;
 end;

 if Octave<4 then begin
  result:=result+StringOfChar(',',4-Octave);
 end else if Octave>5 then begin
  result:=result+StringOfChar(#39,Octave-5);
 end;

end;

// Reject ambiguous keys and text that could escape an ABC chord annotation.
procedure CheckSymbols(const aScore:TPasLLMMusicScore);
var Index,Character,Suffix:TPasLLMInt32;
    Previous:TPasLLMInt64;
    Symbol:TPasLLMUTF8String;
begin

 if aScore.Key<>'' then begin
  if not (aScore.Key[1] in ['A'..'G']) then begin
   raise EPasLLMMusicScore.Create('Expected an ABC major or minor key');
  end;

  Suffix:=2;

  if (length(aScore.Key)>=2) and (aScore.Key[2] in ['b','#']) then begin
   inc(Suffix);
  end;

  Symbol:=copy(aScore.Key,Suffix,MaxInt);
  if ((Symbol<>'') and (Symbol<>'m')) and ((Symbol<>'maj') and (Symbol<>'min')) then begin
   raise EPasLLMMusicScore.Create('Expected an ABC major or minor key');
  end;
 end;

 Previous:=-1;

 for Index:=0 to length(aScore.Chords)-1 do begin
  if aScore.Chords[Index].StartTick<=Previous then begin
   raise EPasLLMMusicScore.Create('Chord positions must be nonnegative and strictly increasing');
  end;

  Previous:=aScore.Chords[Index].StartTick;
  Symbol:=aScore.Chords[Index].Symbol;

  if Trim(Symbol)='' then begin
   raise EPasLLMMusicScore.Create('Empty chord symbol');
  end;

  for Character:=1 to length(Symbol) do begin
   if (ord(Symbol[Character])<32) or (Symbol[Character] in ['"','\']) then begin
    raise EPasLLMMusicScore.Create('Invalid character in chord symbol');
   end;
  end;
 end;

end;

function PasLLMYuE2ScoreABC(const aScore:TPasLLMMusicScore):TPasLLMUTF8String;
const VoiceIDs:array[TPasLLMMusicVoice] of TPasLLMUTF8String=('Vocal','Ins');
var BarTicks,EndTick,Previous:TPasLLMInt64;
    Index:TPasLLMInt32;
    Voice,ChordVoice:TPasLLMMusicVoice;
    Note:PPasLLMMusicNote;
    Key:TPasLLMUTF8String;

 // Divide the timeline at notes, bars and chord changes. Tie any sustained note across a split.
 procedure AppendVoice(const aVoice:TPasLLMMusicVoice;var aText:TPasLLMUTF8String);
 var Cursor,Stop,BarEnd,NoteEnd:TPasLLMInt64;
     NoteIndex,ChordIndex:TPasLLMInt32;
     Current:PPasLLMMusicNote;
     HasAccidental:boolean;
 begin

  aText:=((aText+'V: ')+VoiceIDs[aVoice])+#10;
  Cursor:=0;
  BarEnd:=BarTicks;
  if aScore.PickupTicks>0 then begin
   BarEnd:=aScore.PickupTicks;
  end;

  NoteIndex:=0;
  ChordIndex:=0;
  HasAccidental:=false;

  while Cursor<EndTick do begin

   // Start with a bar or clip boundary and add any harmony at this tick.
   Stop:=BarEnd;
   if Stop>EndTick then begin
    Stop:=EndTick;
   end;

   if (aVoice=ChordVoice) and (ChordIndex<length(aScore.Chords)) then begin
    if aScore.Chords[ChordIndex].StartTick=Cursor then begin
     aText:=((aText+'"')+aScore.Chords[ChordIndex].Symbol)+'"';
     inc(ChordIndex);
    end;

    if (ChordIndex<length(aScore.Chords)) and (aScore.Chords[ChordIndex].StartTick<Stop) then begin
     Stop:=aScore.Chords[ChordIndex].StartTick;
    end;
   end;

   // Select the next onset or the sounding note's end.
   Current:=nil;
   NoteEnd:=0;
   if NoteIndex<length(aScore.Voices[aVoice]) then begin
    Current:=@aScore.Voices[aVoice][NoteIndex];
    if Current^.StartTick>Cursor then begin
     if Current^.StartTick<Stop then begin
      Stop:=Current^.StartTick;
     end;
     Current:=nil;
    end else begin
     NoteEnd:=Current^.StartTick+Current^.DurationTicks;
     if NoteEnd<Stop then begin
      Stop:=NoteEnd;
     end;
    end;
   end;

   if assigned(Current) then begin
    aText:=aText+NotePitch(Current^.Pitch,(Key<>'C') or HasAccidental);
    HasAccidental:=HasAccidental or ((Current^.Pitch mod 12) in [1,3,6,8,10]);
   end else begin
    aText:=aText+'z';
   end;
   aText:=aText+NoteLength(Stop-Cursor,aScore.TicksPerQuarter);

   if assigned(Current) then begin
    if Stop=NoteEnd then begin
     inc(NoteIndex);
    end else begin
     aText:=aText+'-';
    end;
   end;

   Cursor:=Stop;
   if (Cursor=BarEnd) or (Cursor=EndTick) then begin
    aText:=aText+'|';
    HasAccidental:=false;
    if (EndTick-Cursor)<BarTicks then begin
     BarEnd:=EndTick;
    end else begin
     BarEnd:=Cursor+BarTicks;
    end;
   end;

   // Even single-byte tokens cannot represent an unbounded score in the model context.
   if length(aText)>1048576 then begin
    raise EPasLLMMusicScore.Create('ABC score exceeds the YuE2 input capacity');
   end;

  end;

  aText:=aText+#10;

 end;

begin

 // Validate the musical time base and the constant tempo supported by this adapter.
 if ((aScore.TicksPerQuarter<=0) or (aScore.MeterNumerator<=0)) or
    ((aScore.MeterNumerator>64) or (not (aScore.MeterDenominator in [1,2,4,8,16,32,64]))) then begin
  raise EPasLLMMusicScore.Create('Invalid score resolution or time signature');
 end;

 BarTicks:=(TPasLLMInt64(aScore.TicksPerQuarter)*4)*aScore.MeterNumerator;
 if (BarTicks mod aScore.MeterDenominator)<>0 then begin
  raise EPasLLMMusicScore.Create('Bar length is fractional at this tick resolution');
 end;

 BarTicks:=BarTicks div aScore.MeterDenominator;
 if ((aScore.PickupTicks<0) or (aScore.PickupTicks>=BarTicks)) or (aScore.LengthTicks<0) then begin
  raise EPasLLMMusicScore.Create('Invalid pickup or clip length');
 end;

 if length(aScore.Tempos)>0 then begin
  if (length(aScore.Tempos)<>1) or ((aScore.Tempos[0].StartTick<>0) or (aScore.Tempos[0].QuarterNotesPerMinute<=0)) then begin
   raise EPasLLMMusicScore.Create('YuE2 expects one positive tempo at tick zero');
  end;
 end;
 CheckSymbols(aScore);

 // Validate each monophonic voice before serializing; a zero length follows the final note.
 EndTick:=aScore.LengthTicks;
 for Voice:=low(TPasLLMMusicVoice) to high(TPasLLMMusicVoice) do begin
  Previous:=0;
  for Index:=0 to length(aScore.Voices[Voice])-1 do begin
   Note:=@aScore.Voices[Voice][Index];
   if ((Note^.StartTick<Previous) or (Note^.DurationTicks<=0)) or
      (((Note^.Pitch<0) or (Note^.Pitch>127)) or (Note^.StartTick>(high(TPasLLMInt64)-Note^.DurationTicks))) then begin
    raise EPasLLMMusicScore.Create('Invalid or overlapping notes in score voice');
   end;

   Previous:=Note^.StartTick+Note^.DurationTicks;
   if (aScore.LengthTicks>0) and (Previous>aScore.LengthTicks) then begin
    raise EPasLLMMusicScore.Create('Note extends past clip length');
   end;
   if Previous>EndTick then begin
    EndTick:=Previous;
   end;
  end;
 end;

 if (EndTick<=0) or ((length(aScore.Chords)>0) and (aScore.Chords[length(aScore.Chords)-1].StartTick>=EndTick)) then begin
  raise EPasLLMMusicScore.Create('Score needs a positive length covering all chord changes');
 end;

 // Emit meter, tempo and key once and attach the harmony to one voice.
 Key:=aScore.Key;
 if Key='' then begin
  Key:='C';
 end;
 result:=((((('X:1'+#10)+'M:')+IntToStr(aScore.MeterNumerator))+'/')+IntToStr(aScore.MeterDenominator))+#10;
 result:=result+('L:1/16'+#10);

 if length(aScore.Tempos)>0 then begin
  result:=((result+'Q:1/4=')+IntToStr(aScore.Tempos[0].QuarterNotesPerMinute))+#10;
 end;

 ChordVoice:=TPasLLMMusicVoice.Vocal;
 if (length(aScore.Voices[ChordVoice])=0) and (length(aScore.Voices[TPasLLMMusicVoice.Instrumental])>0) then begin
  ChordVoice:=TPasLLMMusicVoice.Instrumental;
 end;

 for Voice:=low(TPasLLMMusicVoice) to high(TPasLLMMusicVoice) do begin
  if (Voice=ChordVoice) or (length(aScore.Voices[Voice])>0) then begin
   result:=(((result+'V: ')+VoiceIDs[Voice])+' clef=treble')+#10;
  end;
 end;
 result:=((result+'K:')+Key)+#10;

 for Voice:=low(TPasLLMMusicVoice) to high(TPasLLMMusicVoice) do begin
  if (Voice=ChordVoice) or (length(aScore.Voices[Voice])>0) then begin
   AppendVoice(Voice,result);
  end;
 end;

end;

end.
