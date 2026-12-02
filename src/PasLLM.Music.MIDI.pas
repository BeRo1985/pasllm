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
unit PasLLM.Music.MIDI;
{$i PasLLM.inc}

interface

uses Classes,PasLLM.Types,PasLLM.Music.Score;

// Read a seekable Standard MIDI File, merging synchronous tracks in their own PPQ time base.
function PasLLMReadMIDINotes(const aStream:TStream;const aIncludeDrumChannel:boolean):TPasLLMMusicNoteTrack;

implementation

function PasLLMReadMIDINotes(const aStream:TStream;const aIncludeDrumChannel:boolean):TPasLLMMusicNoteTrack;
type TPasLLMMIDIActive=record
      First:TPasLLMSizeInt;
      Last:TPasLLMSizeInt;
     end;
     PPasLLMMIDIActive=^TPasLLMMIDIActive;
     TPasLLMMIDILinks=array of TPasLLMSizeInt;
var Limit,FileEnd,TrackEnd,Tick:TPasLLMInt64;
    Format,Tracks,Track,Channel,Pitch,Velocity,Status,Previous,Value:TPasLLMInt32;
    Chunk,Size:TPasLLMUInt32;
    Active:array[0..15,0..127] of TPasLLMMIDIActive;
    Queue:PPasLLMMIDIActive;
    Next:TPasLLMMIDILinks;
    Count,Index,Pending:TPasLLMSizeInt;
    Notes:TPasLLMMusicNotes;

 function Octet:TPasLLMUInt8;
 begin
  if aStream.Position>=Limit then begin
   raise EPasLLMMusicScore.Create('Truncated MIDI data');
  end;
  aStream.ReadBuffer(result,1);
 end;

 function BigEndian(const aBytes:TPasLLMInt32):TPasLLMUInt32;
 var ByteIndex:TPasLLMInt32;
 begin
  result:=0;
  for ByteIndex:=1 to aBytes do begin
   result:=(result shl 8) or Octet;
  end;
 end;

 function VariableLength:TPasLLMInt32;
 var ByteIndex,Part:TPasLLMInt32;
 begin

  result:=0;
  for ByteIndex:=1 to 4 do begin
   Part:=Octet;
   result:=(result shl 7) or (Part and 127);
   if Part<128 then begin
    exit;
   end;
  end;

  raise EPasLLMMusicScore.Create('Invalid MIDI variable-length quantity');

 end;

 function DataByte:TPasLLMUInt8;
 begin
  result:=Octet;
  if result>=128 then begin
   raise EPasLLMMusicScore.Create('Unexpected MIDI status inside channel message');
  end;
 end;

 procedure Skip(const aBytes:TPasLLMUInt32);
 begin
  if aBytes>Limit-aStream.Position then begin
   raise EPasLLMMusicScore.Create('Truncated MIDI payload');
  end;
  aStream.Seek(aBytes,soCurrent);
 end;

begin

 FileEnd:=aStream.Size;
 Limit:=FileEnd;
 if BigEndian(4)<>$4d546864 then begin
  raise EPasLLMMusicScore.Create('Missing MIDI header');
 end;

 Size:=BigEndian(4);
 if Size<6 then begin
  raise EPasLLMMusicScore.Create('Short MIDI header');
 end;
 Format:=BigEndian(2);
 Tracks:=BigEndian(2);
 result.TicksPerQuarter:=BigEndian(2);
 if (Format>1) or (Tracks=0) or ((Format=0) and (Tracks<>1)) or
    (result.TicksPerQuarter<=0) or (result.TicksPerQuarter>32767) then begin
  raise EPasLLMMusicScore.Create('Expected a format 0 or 1 MIDI file with positive PPQ');
 end;
 Skip(Size-6);

 Notes:=nil;
 Next:=nil;
 Count:=0;
 Track:=0;
 while Track<Tracks do begin

  Limit:=FileEnd;
  Chunk:=BigEndian(4);
  Size:=BigEndian(4);
  if Chunk<>$4d54726b then begin
   Skip(Size);
   continue;
  end;
  if Size>FileEnd-aStream.Position then begin
   raise EPasLLMMusicScore.Create('Truncated MIDI track');
  end;

  TrackEnd:=aStream.Position+Size;
  Limit:=TrackEnd;
  Tick:=0;
  Previous:=0;
  Pending:=0;
  FillChar(Active,SizeOf(Active),0);
  while aStream.Position<TrackEnd do begin

   Tick:=Tick+VariableLength;
   Value:=Octet;
   if Value>=128 then begin
    Status:=Value;
    if Status>=$f0 then begin

     if Status=$ff then begin
      DataByte;
     end else if (Status<>$f0) and (Status<>$f7) then begin
      raise EPasLLMMusicScore.Create('Invalid MIDI file system event');
     end;

     Previous:=0;
     Skip(VariableLength);
     continue;

    end;

    Previous:=Status;
    Value:=DataByte;
   end else begin
    Status:=Previous;
    if Status=0 then begin
     raise EPasLLMMusicScore.Create('MIDI running status without channel event');
    end;
   end;

   if ((Status shr 4)=$c) or ((Status shr 4)=$d) then begin
    continue;
   end;
   Pitch:=Value;
   Velocity:=DataByte;
   Channel:=Status and 15;
   if (((Status shr 4)<>8) and ((Status shr 4)<>9)) or
      ((Channel=9) and (not aIncludeDrumChannel)) then begin
    continue;
   end;

   // FIFO pairing preserves overlapping retriggers of a single channel and pitch.
   Queue:=@Active[Channel,Pitch];
   if ((Status shr 4)=9) and (Velocity>0) then begin

    if Count=length(Notes) then begin
     SetLength(Notes,Count+(Count div 2)+32);
     SetLength(Next,length(Notes));
    end;

    Notes[Count].StartTick:=Tick;
    Notes[Count].Pitch:=Pitch;
    if Queue^.First=0 then begin
     Queue^.First:=Count+1;
    end else begin
     Next[Queue^.Last-1]:=Count+1;
    end;

    inc(Count);
    Queue^.Last:=Count;
    inc(Pending);

   end else begin

    if Queue^.First=0 then begin
     raise EPasLLMMusicScore.Create('Unmatched MIDI note-off');
    end;
    Index:=Queue^.First-1;
    Notes[Index].DurationTicks:=Tick-Notes[Index].StartTick;
    Queue^.First:=Next[Index];
    dec(Pending);

   end;

  end;

  if Pending<>0 then begin
   raise EPasLLMMusicScore.Create('Unterminated MIDI note');
  end;
  inc(Track);

 end;

 SetLength(Notes,Count);
 result.Notes:=Notes;

end;

end.
