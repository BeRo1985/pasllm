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
unit PasLLM.Arch.MuLaCover.Symbolic;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.Music.Score;

type TPasLLMMuLaCoverCondition=record
      Steps:TPasLLMInt32;
      PianoRoll:TPasLLMFloatDynamicArray;
      DrumPianoRoll:TPasLLMFloatDynamicArray;
      Chroma:TPasLLMFloatDynamicArray;
      ContextMask:TPasLLMUInt8DynamicArray;
     end;

function PasLLMMuLaCoverCondition(const aTicksPerQuarter:TPasLLMInt32;
                                  const aMelody,aChords,aDrums:TPasLLMMusicNotes):TPasLLMMuLaCoverCondition; overload;
function PasLLMMuLaCoverCondition(const aMelody,aChords,aDrums:TPasLLMMusicNoteTrack):TPasLLMMuLaCoverCondition; overload;

implementation

type TPasLLMMuLaCoverPart=(Melody,Chords,Drums);

function PasLLMMuLaCoverCondition(const aMelody,aChords,aDrums:TPasLLMMusicNoteTrack):TPasLLMMuLaCoverCondition;
const MaxSteps=5000;
var Condition:TPasLLMMuLaCoverCondition;

 function Quantize(const aTick:TPasLLMInt64;const aTicksPerQuarter:TPasLLMInt32):TPasLLMInt32;
 begin

  // Reject excessive positions before multiplying a possibly 64-bit DAW tick.
  if aTick>TPasLLMInt64(aTicksPerQuarter)*(MaxSteps+1) then begin
   raise EPasLLMMusicScore.Create('MuLaCover score exceeds 5000 sixteenth notes');
  end;

  result:=((aTick*8)+aTicksPerQuarter) div (TPasLLMInt64(aTicksPerQuarter)*2);

 end;

 procedure Process(const aTrack:TPasLLMMusicNoteTrack;const aPart:TPasLLMMuLaCoverPart;const aWrite:boolean);
 var Index,First,Stop,Step,Pitch:TPasLLMInt32;
     Note:PPasLLMMusicNote;
 begin

  if (length(aTrack.Notes)>0) and (aTrack.TicksPerQuarter<=0) then begin
   raise EPasLLMMusicScore.Create('MuLaCover needs positive PPQ');
  end;

  for Index:=0 to length(aTrack.Notes)-1 do begin

   Note:=@aTrack.Notes[Index];
   Pitch:=Note^.Pitch;
   if (Pitch<0) or (Pitch>127) or (Note^.StartTick<0) or (Note^.DurationTicks<0) then begin
    raise EPasLLMMusicScore.Create('Invalid MuLaCover note');
   end;

   if Note^.DurationTicks>High(TPasLLMInt64)-Note^.StartTick then begin
    raise EPasLLMMusicScore.Create('MuLaCover note end exceeds tick range');
   end;

   // Quantize both endpoints so a note crossing a grid boundary keeps its sustain.
   First:=Quantize(Note^.StartTick,aTrack.TicksPerQuarter);
   Stop:=Quantize(Note^.StartTick+Note^.DurationTicks,aTrack.TicksPerQuarter);
   if First=Stop then begin
    if aPart=TPasLLMMuLaCoverPart.Chords then begin
     continue;
    end;
    inc(Stop);
   end;

   if Stop>MaxSteps then begin
    raise EPasLLMMusicScore.Create('MuLaCover score exceeds 5000 sixteenth notes');
   end;

   if not aWrite then begin
    if Stop>Condition.Steps then begin
     Condition.Steps:=Stop;
    end;
    continue;
   end;

   // A retrigger and a sustained note of the same pitch can occupy the same step.
   case aPart of
    TPasLLMMuLaCoverPart.Melody:begin
     Condition.PianoRoll[(First*256)+(Pitch*2)]:=1.0;
     for Step:=First+1 to Stop-1 do begin
      Condition.PianoRoll[(Step*256)+(Pitch*2)+1]:=1.0;
     end;
    end;
    TPasLLMMuLaCoverPart.Chords:begin
     for Step:=First to Stop-1 do begin
      Condition.Chroma[(Step*12)+(Pitch mod 12)]:=1.0;
     end;
    end;
    TPasLLMMuLaCoverPart.Drums:begin
     for Step:=First to Stop-1 do begin
      Condition.DrumPianoRoll[(Step*128)+Pitch]:=1.0;
     end;
    end;
    else begin
    end;
   end;

  end;

 end;

begin

 if (aMelody.TicksPerQuarter<=0) or (length(aMelody.Notes)=0) then begin
  raise EPasLLMMusicScore.Create('MuLaCover needs positive PPQ and at least one melody note');
 end;

 // Measure all three tracks before allocating the common beat grid.
 Condition.Steps:=0;
 Process(aMelody,TPasLLMMuLaCoverPart.Melody,false);
 Process(aChords,TPasLLMMuLaCoverPart.Chords,false);
 Process(aDrums,TPasLLMMuLaCoverPart.Drums,false);

 SetLength(Condition.PianoRoll,Condition.Steps*256);
 SetLength(Condition.DrumPianoRoll,Condition.Steps*128);
 SetLength(Condition.Chroma,Condition.Steps*12);
 SetLength(Condition.ContextMask,Condition.Steps);

 Process(aMelody,TPasLLMMuLaCoverPart.Melody,true);
 Process(aChords,TPasLLMMuLaCoverPart.Chords,true);
 Process(aDrums,TPasLLMMuLaCoverPart.Drums,true);
 result:=Condition;

end;

function PasLLMMuLaCoverCondition(const aTicksPerQuarter:TPasLLMInt32;
                                  const aMelody,aChords,aDrums:TPasLLMMusicNotes):TPasLLMMuLaCoverCondition;
var Melody,Chords,Drums:TPasLLMMusicNoteTrack;
begin

 Melody.TicksPerQuarter:=aTicksPerQuarter;
 Melody.Notes:=aMelody;
 Chords.TicksPerQuarter:=aTicksPerQuarter;
 Chords.Notes:=aChords;
 Drums.TicksPerQuarter:=aTicksPerQuarter;
 Drums.Notes:=aDrums;

 result:=PasLLMMuLaCoverCondition(Melody,Chords,Drums);

end;

end.
