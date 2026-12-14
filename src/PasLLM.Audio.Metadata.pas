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
unit PasLLM.Audio.Metadata;
{$i PasLLM.inc}

// The chunks a WAV or AIFF file carries besides its samples, which other programs write and read as well:
//
// - "cue " with the places of the cue points, and in a "LIST" of the kind "adtl" their names ("labl") and the
//   stretches some of them begin ("ltxt", of which only the text counts here, where no label names the point);
// - "smpl", the chunk of a sampler: the key the sound is at with its fraction, and its loops, whose last frame lies
//   within them;
// - "acid", the loop chunk: the tempo, the beats, the meter and the root of the sound;
// - "bext", the broadcast extension, of which the time reference counts here;
// - "LIST" of the kind "INFO" with the tags (INAM, IART, IPRD, IGNR, ICRD, ICMT, ISFT).
//
// The chunks may stand before or behind "data", each padded to an even length; they are written behind "data",
// which a program that does not know them skips, and only the INFO list before it. An RF64 or BW64 file is read the
// same way, the size of its "data" taken from its "ds64" where 32 bits do not hold it.
//
// An AIFF or AIFF-C file is read into the same record, big endian: the markers of "MARK" become the cue points with
// their names, "INST" gives the key of a sampler (its base note and detune in cents) and its sustain loop, which runs
// from one marker up to the frame before the other, and NAME, AUTH and ANNO the title, artist and comment. They are
// written the same way; a loop end that no cue point marks gets markers of its own.

interface

uses SysUtils,
     PasLLM.Types,
     PasLLM.Audio;

type // A cue point: its place in frames of the samples, and its name, empty for none
     TPasLLMAudioCuePoint=record
      Position:TPasLLMInt64;
      Name:TPasLLMUTF8String;
     end;
     PPasLLMAudioCuePoint=^TPasLLMAudioCuePoint;

     TPasLLMAudioCuePoints=array of TPasLLMAudioCuePoint;

     // A loop of a sampler: its kind (0 forward, 1 forth and back, 2 backward) and its first and last frame, the last
     // within it
     TPasLLMAudioLoop=record
      Kind:TPasLLMUInt32;
      First:TPasLLMInt64;
      Last:TPasLLMInt64;
     end;
     PPasLLMAudioLoop=^TPasLLMAudioLoop;

     TPasLLMAudioLoops=array of TPasLLMAudioLoop;

     // What the chunks of a file hold. Sampler and Acid say whether the file has those chunks; the key of the sampler
     // with its fraction in 2^-32 of a semitone; the tempo of acid in beats per minute, its root a key number, valid
     // where the flags have the root flag; the time reference of bext in samples since midnight, -1 for none
     TPasLLMAudioMetadata=record
      CuePoints:TPasLLMAudioCuePoints;
      Sampler:boolean;
      UnityNote:TPasLLMUInt32;
      PitchFraction:TPasLLMUInt32;
      Loops:TPasLLMAudioLoops;
      Acid:boolean;
      AcidFlags:TPasLLMUInt32;
      AcidRoot:TPasLLMInt32;
      AcidBeats:TPasLLMInt64;
      AcidNumerator:TPasLLMInt32;
      AcidDenominator:TPasLLMInt32;
      AcidTempo:TPasLLMDouble;
      TimeReference:TPasLLMInt64;
      Tags:TPasLLMAudioTags;
     end;
     PPasLLMAudioMetadata=^TPasLLMAudioMetadata;

// The flags of acid: a one-shot, a root given, a loop to be stretched.
const PasLLMAudioAcidOneShotFlag=$01;

      PasLLMAudioAcidRootFlag=$02;

      PasLLMAudioAcidStretchFlag=$04;

// No chunks at all.
function PasLLMAudioMetadataNone:TPasLLMAudioMetadata;

// Whether there is anything to write besides the tags.
function PasLLMAudioMetadataPresent(const aMetadata:TPasLLMAudioMetadata):boolean;

// The chunks of the WAV or AIFF file at aData, before and behind its samples; false where it is neither.
function PasLLMAudioMetadataRead(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt;out aMetadata:TPasLLMAudioMetadata):boolean;

// The INFO list of the tags as a whole chunk, empty where every tag is empty.
function PasLLMAudioMetadataWAVInfo(const aTags:TPasLLMAudioTags):TPasLLMUInt8DynamicArray;

// The chunks of a WAV file behind its samples: cue, LIST adtl, smpl, acid and bext, each padded to an even length.
// aSampleRate goes into the sampler chunk.
function PasLLMAudioMetadataWAVChunks(const aMetadata:TPasLLMAudioMetadata;const aSampleRate:TPasLLMInt64):TPasLLMUInt8DynamicArray;

// The chunks of an AIFF file before its samples: NAME, AUTH and ANNO from the tags, MARK and INST.
function PasLLMAudioMetadataAIFFChunks(const aMetadata:TPasLLMAudioMetadata):TPasLLMUInt8DynamicArray;

// The first loop of the sampler of the kind aKind, -1 for none.
function PasLLMAudioMetadataLoopOf(const aMetadata:TPasLLMAudioMetadata;const aKind:TPasLLMUInt32):TPasLLMSizeInt;

// The key a number of sharps (negative for flats) in major or minor has as its root, from 60 (C) to 71 (B).
function PasLLMAudioRootOfKey(const aSharps:TPasLLMInt32;const aMinor:boolean):TPasLLMInt32;

implementation

uses Math;

type TPasLLMAudioFourCC=array[0..3] of AnsiChar;

     // A growing byte buffer for the writers
     TPasLLMAudioMetadataBuffer=record
      Bytes:TPasLLMUInt8DynamicArray;
      Size:TPasLLMSizeInt;
      procedure Initialize;
      procedure Room(const aCount:TPasLLMSizeInt);
      procedure PutByte(const aValue:TPasLLMUInt8);
      procedure PutBytes(const aData:TPasLLMPointer;const aCount:TPasLLMSizeInt);
      procedure PutZero(const aCount:TPasLLMSizeInt);
      procedure PutID(const aID:TPasLLMAudioFourCC);
      procedure Put16LE(const aValue:TPasLLMUInt32);
      procedure Put32LE(const aValue:TPasLLMUInt32);
      procedure Put16BE(const aValue:TPasLLMUInt32);
      procedure Put32BE(const aValue:TPasLLMUInt32);
      procedure Pad;
      function Finish:TPasLLMUInt8DynamicArray;
     end;

procedure TPasLLMAudioMetadataBuffer.Initialize;
begin
 Bytes:=nil;
 Size:=0;
end;

procedure TPasLLMAudioMetadataBuffer.Room(const aCount:TPasLLMSizeInt);
begin
 if (Size+aCount)>length(Bytes) then begin
  SetLength(Bytes,((Size+aCount)*2)+256);
 end;
end;

procedure TPasLLMAudioMetadataBuffer.PutByte(const aValue:TPasLLMUInt8);
begin
 Room(1);
 Bytes[Size]:=aValue;
 inc(Size);
end;

procedure TPasLLMAudioMetadataBuffer.PutBytes(const aData:TPasLLMPointer;const aCount:TPasLLMSizeInt);
begin
 if aCount>0 then begin
  Room(aCount);
  Move(aData^,Bytes[Size],aCount);
  inc(Size,aCount);
 end;
end;

procedure TPasLLMAudioMetadataBuffer.PutZero(const aCount:TPasLLMSizeInt);
begin
 if aCount>0 then begin
  Room(aCount);
  FillChar(Bytes[Size],aCount,#0);
  inc(Size,aCount);
 end;
end;

procedure TPasLLMAudioMetadataBuffer.PutID(const aID:TPasLLMAudioFourCC);
begin
 PutBytes(@aID[0],4);
end;

procedure TPasLLMAudioMetadataBuffer.Put16LE(const aValue:TPasLLMUInt32);
begin
 Room(2);
 PasLLMAudioWrite16LE(@Bytes[Size],TPasLLMUInt16(aValue and $ffff));
 inc(Size,2);
end;

procedure TPasLLMAudioMetadataBuffer.Put32LE(const aValue:TPasLLMUInt32);
begin
 Room(4);
 PasLLMAudioWrite32LE(@Bytes[Size],aValue);
 inc(Size,4);
end;

procedure TPasLLMAudioMetadataBuffer.Put16BE(const aValue:TPasLLMUInt32);
begin
 Room(2);
 PasLLMAudioWrite16BE(@Bytes[Size],TPasLLMUInt16(aValue and $ffff));
 inc(Size,2);
end;

procedure TPasLLMAudioMetadataBuffer.Put32BE(const aValue:TPasLLMUInt32);
begin
 Room(4);
 PasLLMAudioWrite32BE(@Bytes[Size],aValue);
 inc(Size,4);
end;

procedure TPasLLMAudioMetadataBuffer.Pad;
begin
 if (Size and 1)<>0 then begin
  PutByte(0);
 end;
end;

function TPasLLMAudioMetadataBuffer.Finish:TPasLLMUInt8DynamicArray;
begin
 SetLength(Bytes,Size);
 result:=Bytes;
end;

function PasLLMAudioMetadataNone:TPasLLMAudioMetadata;
begin
 result.CuePoints:=nil;
 result.Sampler:=false;
 result.UnityNote:=60;
 result.PitchFraction:=0;
 result.Loops:=nil;
 result.Acid:=false;
 result.AcidFlags:=0;
 result.AcidRoot:=60;
 result.AcidBeats:=0;
 result.AcidNumerator:=4;
 result.AcidDenominator:=4;
 result.AcidTempo:=0.0;
 result.TimeReference:=-1;
 result.Tags.Title:='';
 result.Tags.Artist:='';
 result.Tags.Album:='';
 result.Tags.Genre:='';
 result.Tags.Year:='';
 result.Tags.Comment:='';
 result.Tags.Software:='';
end;

function PasLLMAudioMetadataPresent(const aMetadata:TPasLLMAudioMetadata):boolean;
begin
 result:=(length(aMetadata.CuePoints)>0) or aMetadata.Sampler or (length(aMetadata.Loops)>0) or aMetadata.Acid or
         (aMetadata.TimeReference>=0);
end;

// Whether the four bytes at aData are aID.
function SameFourCC(const aData:PPasLLMUInt8Array;const aID:TPasLLMAudioFourCC):boolean;
begin
 result:=(AnsiChar(aData^[0])=aID[0]) and (AnsiChar(aData^[1])=aID[1]) and (AnsiChar(aData^[2])=aID[2]) and
         (AnsiChar(aData^[3])=aID[3]);
end;

// The text from aOffset up to its first zero byte or aUntil.
function GetText(const aData:PPasLLMUInt8Array;const aOffset,aUntil:TPasLLMSizeInt):TPasLLMUTF8String;
var Index:TPasLLMSizeInt;
begin
 Index:=aOffset;
 while (Index<aUntil) and (aData^[Index]<>0) do begin
  inc(Index);
 end;
 result:='';
 if Index>aOffset then begin
  SetLength(result,Index-aOffset);
  Move(aData^[aOffset],result[1],Index-aOffset);
 end;
end;

// A frame position as the chunks keep it, in 32 bits.
function Frame32(const aFrame:TPasLLMInt64):TPasLLMUInt32;
begin
 if aFrame<0 then begin
  result:=0;
 end else if aFrame>TPasLLMInt64($ffffffff) then begin
  result:=TPasLLMUInt32($ffffffff);
 end else begin
  result:=TPasLLMUInt32(aFrame);
 end;
end;

// The chunks of an AIFF or AIFF-C file: the markers of "MARK" as the cue points, "INST" as the key of a sampler and
// its sustain loop, and the texts.
procedure ReadAIFFMetadata(const aData:PPasLLMUInt8Array;const aSize:TPasLLMSizeInt;var aMetadata:TPasLLMAudioMetadata);
type TMarker=record
      ID:TPasLLMInt32;
      Position:TPasLLMInt64;
      Name:TPasLLMUTF8String;
     end;
     TMarkers=array of TMarker;
var Markers:TMarkers;
    Chunk:PPasLLMUInt8Array;
    ChunkSize:TPasLLMUInt32;
    Position,At,NameLength,BeginPosition,EndPosition,ChunkLength:TPasLLMInt64;
    Count,Index,MarkerCount:TPasLLMSizeInt;
    HasInstrument:boolean;
    BaseNote,Detune,PlayMode,BeginID,EndID:TPasLLMInt32;
    Root:TPasLLMDouble;

 // The frame of the marker with aID, -1 for none
 function PositionOf(const aID:TPasLLMInt32):TPasLLMInt64;
 var MarkerIndex:TPasLLMSizeInt;
 begin
  result:=-1;
  for MarkerIndex:=0 to MarkerCount-1 do begin
   if Markers[MarkerIndex].ID=aID then begin
    result:=Markers[MarkerIndex].Position;
    break;
   end;
  end;
 end;

 // A text chunk as a string
 function ChunkText:TPasLLMUTF8String;
 begin
  result:=GetText(Chunk,0,ChunkLength);
 end;

begin

 Markers:=nil;
 MarkerCount:=0;
 HasInstrument:=false;
 BaseNote:=60;
 Detune:=0;
 PlayMode:=0;
 BeginID:=0;
 EndID:=0;

 // The chunks one after the other, each padded to an even length
 Position:=12;
 while (Position+8)<=aSize do begin
  ChunkSize:=PasLLMAudioRead32BE(@aData^[Position+4]);
  Chunk:=@aData^[Position+8];
  ChunkLength:=Min(TPasLLMInt64(ChunkSize),aSize-(Position+8));

  // The markers: their numbers, frames and names, each name a counted string padded to an even length
  if SameFourCC(@aData^[Position],'MARK') and (ChunkLength>=2) and (MarkerCount=0) then begin
   Count:=PasLLMAudioRead16BE(@Chunk^[0]);
   At:=2;
   Index:=0;
   while (Index<Count) and ((At+7)<=ChunkLength) do begin
    NameLength:=Chunk^[At+6];
    if MarkerCount>=length(Markers) then begin
     SetLength(Markers,(MarkerCount*2)+16);
    end;
    Markers[MarkerCount].ID:=TPasLLMInt16(PasLLMAudioRead16BE(@Chunk^[At]));
    Markers[MarkerCount].Position:=PasLLMAudioRead32BE(@Chunk^[At+2]);
    Markers[MarkerCount].Name:='';
    if (NameLength>0) and ((At+7+NameLength)<=ChunkLength) then begin
     SetLength(Markers[MarkerCount].Name,NameLength);
     Move(Chunk^[At+7],Markers[MarkerCount].Name[1],NameLength);
    end;
    inc(MarkerCount);
    At:=(At+7)+NameLength;
    if ((NameLength+1) and 1)<>0 then begin
     inc(At);
    end;
    inc(Index);
   end;

  // The instrument: its base note, its detune in cents, and its sustain loop by its markers
  end else if SameFourCC(@aData^[Position],'INST') and (ChunkLength>=14) and (not HasInstrument) then begin
   HasInstrument:=true;
   BaseNote:=TPasLLMInt8(Chunk^[0]);
   Detune:=TPasLLMInt8(Chunk^[1]);
   PlayMode:=TPasLLMInt16(PasLLMAudioRead16BE(@Chunk^[8]));
   BeginID:=TPasLLMInt16(PasLLMAudioRead16BE(@Chunk^[10]));
   EndID:=TPasLLMInt16(PasLLMAudioRead16BE(@Chunk^[12]));

  // The texts
  end else if SameFourCC(@aData^[Position],'NAME') and (length(aMetadata.Tags.Title)=0) then begin
   aMetadata.Tags.Title:=ChunkText;
  end else if SameFourCC(@aData^[Position],'AUTH') and (length(aMetadata.Tags.Artist)=0) then begin
   aMetadata.Tags.Artist:=ChunkText;
  end else if SameFourCC(@aData^[Position],'ANNO') and (length(aMetadata.Tags.Comment)=0) then begin
   aMetadata.Tags.Comment:=ChunkText;
  end;

  Position:=((Position+8)+ChunkSize)+(ChunkSize and 1);
 end;

 // The markers as cue points
 SetLength(aMetadata.CuePoints,MarkerCount);
 for Index:=0 to MarkerCount-1 do begin
  aMetadata.CuePoints[Index].Position:=Markers[Index].Position;
  aMetadata.CuePoints[Index].Name:=Markers[Index].Name;
 end;

 // The key with its detune, and the sustain loop forward or forth and back, its end the frame before the second
 // marker
 if HasInstrument then begin
  Root:=BaseNote+(Detune/100.0);
  if (Root>=0.0) and (Root<128.0) then begin
   aMetadata.Sampler:=true;
   aMetadata.UnityNote:=trunc(Root);
   aMetadata.PitchFraction:=TPasLLMUInt32(Min(round(frac(Root)*4294967296.0),TPasLLMInt64($ffffffff)));
  end;
  BeginPosition:=PositionOf(BeginID);
  EndPosition:=PositionOf(EndID);
  if ((PlayMode=1) or (PlayMode=2)) and (BeginPosition>=0) and (EndPosition>BeginPosition) then begin
   aMetadata.Sampler:=true;
   SetLength(aMetadata.Loops,1);
   if PlayMode=1 then begin
    aMetadata.Loops[0].Kind:=0;
   end else begin
    aMetadata.Loops[0].Kind:=1;
   end;
   aMetadata.Loops[0].First:=BeginPosition;
   aMetadata.Loops[0].Last:=EndPosition-1;
  end;
 end;

end;

function PasLLMAudioMetadataRead(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt;out aMetadata:TPasLLMAudioMetadata):boolean;
type TCueID=record
      ID:TPasLLMUInt32;
      Name:TPasLLMUTF8String;
      HasLabel:boolean;
     end;
     TCueIDs=array of TCueID;
var Data,Chunk:PPasLLMUInt8Array;
    ChunkSize,Count,Index,ID:TPasLLMUInt32;
    Position,At,Finish,SubSize,DataSize64,ChunkLength:TPasLLMInt64;
    IDs:TCueIDs;
    CueIndex:TPasLLMSizeInt;
    Float:TPasLLMFloat;
    FloatBits:TPasLLMUInt32;

 // The place of the cue point with aID in IDs, -1 for none
 function IndexOfID(const aID:TPasLLMUInt32):TPasLLMSizeInt;
 var IDIndex:TPasLLMSizeInt;
 begin
  result:=-1;
  for IDIndex:=0 to length(IDs)-1 do begin
   if IDs[IDIndex].ID=aID then begin
    result:=IDIndex;
    break;
   end;
  end;
 end;

 // A name for the cue point with aID: a label wins over the text of a stretch
 procedure NameCue(const aID:TPasLLMUInt32;const aName:TPasLLMUTF8String;const aLabel:boolean);
 var IDIndex:TPasLLMSizeInt;
 begin
  IDIndex:=IndexOfID(aID);
  if IDIndex>=0 then begin
   if aLabel then begin
    IDs[IDIndex].Name:=aName;
    IDs[IDIndex].HasLabel:=true;
   end else if (not IDs[IDIndex].HasLabel) and (length(IDs[IDIndex].Name)=0) then begin
    IDs[IDIndex].Name:=aName;
   end;
  end;
 end;

 // A tag of the INFO list into its field, the first of each kind
 procedure TakeInfo(const aID:PPasLLMUInt8Array;const aText:TPasLLMUTF8String);
 begin
  if SameFourCC(aID,'INAM') and (length(aMetadata.Tags.Title)=0) then begin
   aMetadata.Tags.Title:=aText;
  end else if SameFourCC(aID,'IART') and (length(aMetadata.Tags.Artist)=0) then begin
   aMetadata.Tags.Artist:=aText;
  end else if SameFourCC(aID,'IPRD') and (length(aMetadata.Tags.Album)=0) then begin
   aMetadata.Tags.Album:=aText;
  end else if SameFourCC(aID,'IGNR') and (length(aMetadata.Tags.Genre)=0) then begin
   aMetadata.Tags.Genre:=aText;
  end else if SameFourCC(aID,'ICRD') and (length(aMetadata.Tags.Year)=0) then begin
   aMetadata.Tags.Year:=aText;
  end else if SameFourCC(aID,'ICMT') and (length(aMetadata.Tags.Comment)=0) then begin
   aMetadata.Tags.Comment:=aText;
  end else if SameFourCC(aID,'ISFT') and (length(aMetadata.Tags.Software)=0) then begin
   aMetadata.Tags.Software:=aText;
  end;
 end;

begin

 aMetadata:=PasLLMAudioMetadataNone;
 result:=false;
 IDs:=nil;
 Data:=aData;
 if (not assigned(Data)) or (aSize<12) then begin
  exit;
 end;

 // An AIFF or AIFF-C file has chunks of its own
 if SameFourCC(@Data^[0],'FORM') and (SameFourCC(@Data^[8],'AIFF') or SameFourCC(@Data^[8],'AIFC')) then begin
  ReadAIFFMetadata(Data,aSize,aMetadata);
  result:=true;
  exit;
 end;

 if not ((SameFourCC(@Data^[0],'RIFF') or SameFourCC(@Data^[0],'RF64') or SameFourCC(@Data^[0],'BW64')) and
         (SameFourCC(@Data^[8],'WAVE') or SameFourCC(@Data^[8],'wave'))) then begin
  exit;
 end;
 result:=true;
 DataSize64:=-1;

 // The chunks one after the other, each padded to an even length
 Position:=12;
 while (Position+8)<=aSize do begin
  ChunkSize:=PasLLMAudioRead32LE(@Data^[Position+4]);
  Chunk:=@Data^[Position+8];
  ChunkLength:=Min(TPasLLMInt64(ChunkSize),aSize-(Position+8));

  // The cue points: their numbers and places, of the samples within the data chunk. Of each chunk only the first
  // counts
  if SameFourCC(@Data^[Position],'cue ') and (ChunkLength>=4) and (length(IDs)=0) then begin
   Count:=PasLLMAudioRead32LE(@Chunk^[0]);
   Index:=0;
   while (Index<Count) and ((4+((TPasLLMInt64(Index)+1)*24))<=ChunkLength) do begin
    At:=4+(TPasLLMInt64(Index)*24);
    CueIndex:=length(IDs);
    SetLength(IDs,CueIndex+1);
    IDs[CueIndex].ID:=PasLLMAudioRead32LE(@Chunk^[At]);
    IDs[CueIndex].Name:='';
    IDs[CueIndex].HasLabel:=false;
    SetLength(aMetadata.CuePoints,CueIndex+1);
    aMetadata.CuePoints[CueIndex].Position:=PasLLMAudioRead32LE(@Chunk^[At+20]);
    if (aMetadata.CuePoints[CueIndex].Position=0) and (PasLLMAudioRead32LE(@Chunk^[At+4])<>0) then begin
     aMetadata.CuePoints[CueIndex].Position:=PasLLMAudioRead32LE(@Chunk^[At+4]);
    end;
    aMetadata.CuePoints[CueIndex].Name:='';
    inc(Index);
   end;

  // Their names and the texts of the stretches, or the tags
  end else if (SameFourCC(@Data^[Position],'LIST') or SameFourCC(@Data^[Position],'list')) and (ChunkLength>=4) and
              (SameFourCC(@Chunk^[0],'adtl') or SameFourCC(@Chunk^[0],'INFO')) then begin
   At:=4;
   while (At+8)<=ChunkLength do begin
    SubSize:=PasLLMAudioRead32LE(@Chunk^[At+4]);
    Finish:=Min((At+8)+SubSize,ChunkLength);
    if SameFourCC(@Chunk^[0],'INFO') then begin
     TakeInfo(@Chunk^[At],GetText(Chunk,At+8,Finish));
    end else if SameFourCC(@Chunk^[At],'labl') and ((At+12)<=Finish) then begin
     ID:=PasLLMAudioRead32LE(@Chunk^[At+8]);
     NameCue(ID,GetText(Chunk,At+12,Finish),true);
    end else if SameFourCC(@Chunk^[At],'ltxt') and ((At+28)<=Finish) then begin
     ID:=PasLLMAudioRead32LE(@Chunk^[At+8]);
     NameCue(ID,GetText(Chunk,At+28,Finish),false);
    end;
    At:=((At+8)+SubSize)+(SubSize and 1);
   end;

  // The sampler: its key and its loops
  end else if SameFourCC(@Data^[Position],'smpl') and (ChunkLength>=36) and (not aMetadata.Sampler) then begin
   aMetadata.Sampler:=true;
   aMetadata.UnityNote:=PasLLMAudioRead32LE(@Chunk^[12]);
   aMetadata.PitchFraction:=PasLLMAudioRead32LE(@Chunk^[16]);
   Count:=PasLLMAudioRead32LE(@Chunk^[28]);
   Index:=0;
   while (Index<Count) and ((36+((TPasLLMInt64(Index)+1)*24))<=ChunkLength) do begin
    At:=36+(TPasLLMInt64(Index)*24);
    SetLength(aMetadata.Loops,Index+1);
    aMetadata.Loops[Index].Kind:=PasLLMAudioRead32LE(@Chunk^[At+4]);
    aMetadata.Loops[Index].First:=PasLLMAudioRead32LE(@Chunk^[At+8]);
    aMetadata.Loops[Index].Last:=PasLLMAudioRead32LE(@Chunk^[At+12]);
    inc(Index);
   end;

  // The loop of acid
  end else if SameFourCC(@Data^[Position],'acid') and (ChunkLength>=24) and (not aMetadata.Acid) then begin
   aMetadata.Acid:=true;
   aMetadata.AcidFlags:=PasLLMAudioRead32LE(@Chunk^[0]);
   aMetadata.AcidRoot:=PasLLMAudioRead16LE(@Chunk^[4]);
   aMetadata.AcidBeats:=PasLLMAudioRead32LE(@Chunk^[12]);
   aMetadata.AcidDenominator:=PasLLMAudioRead16LE(@Chunk^[16]);
   aMetadata.AcidNumerator:=PasLLMAudioRead16LE(@Chunk^[18]);
   FloatBits:=PasLLMAudioRead32LE(@Chunk^[20]);
   Move(FloatBits,Float,SizeOf(TPasLLMFloat));
   aMetadata.AcidTempo:=Float;
   if IsNan(aMetadata.AcidTempo) or IsInfinite(aMetadata.AcidTempo) then begin
    aMetadata.AcidTempo:=0.0;
   end;

  // The time reference of the broadcast extension, behind its description, originator, reference, date and time
  // (256, 32, 32, 10 and 8 bytes)
  end else if SameFourCC(@Data^[Position],'bext') and (ChunkLength>=346) and (aMetadata.TimeReference<0) then begin
   aMetadata.TimeReference:=TPasLLMInt64(PasLLMAudioRead64LE(@Chunk^[338]));
   if aMetadata.TimeReference<0 then begin
    aMetadata.TimeReference:=-1;
   end;

  // The sizes of an RF64 file: that of its samples, for the data chunk whose 32 bits say all ones
  end else if SameFourCC(@Data^[Position],'ds64') and (ChunkLength>=16) then begin
   DataSize64:=TPasLLMInt64(PasLLMAudioRead64LE(@Chunk^[8]));
  end;

  if SameFourCC(@Data^[Position],'data') and (ChunkSize=TPasLLMUInt32($ffffffff)) and (DataSize64>=0) then begin
   Position:=((Position+8)+DataSize64)+(DataSize64 and 1);
  end else begin
   Position:=((Position+8)+ChunkSize)+(ChunkSize and 1);
  end;
 end;

 // The names to the cue points
 for CueIndex:=0 to length(IDs)-1 do begin
  aMetadata.CuePoints[CueIndex].Name:=IDs[CueIndex].Name;
 end;

end;

function PasLLMAudioMetadataWAVInfo(const aTags:TPasLLMAudioTags):TPasLLMUInt8DynamicArray;
var Buffer:TPasLLMAudioMetadataBuffer;

 // A text of INFO: its ID, its size with the closing zero, padded to an even length
 procedure PutInfo(const aID:TPasLLMAudioFourCC;const aText:TPasLLMUTF8String);
 begin
  if length(aText)>0 then begin
   Buffer.PutID(aID);
   Buffer.Put32LE(length(aText)+1);
   Buffer.PutBytes(@aText[1],length(aText));
   Buffer.PutByte(0);
   Buffer.Pad;
  end;
 end;

begin
 result:=nil;
 if (length(aTags.Title)=0) and (length(aTags.Artist)=0) and (length(aTags.Album)=0) and (length(aTags.Genre)=0) and
    (length(aTags.Year)=0) and (length(aTags.Comment)=0) and (length(aTags.Software)=0) then begin
  exit;
 end;
 Buffer.Initialize;
 Buffer.PutID('LIST');
 Buffer.Put32LE(0);
 Buffer.PutID('INFO');
 PutInfo('INAM',aTags.Title);
 PutInfo('IART',aTags.Artist);
 PutInfo('IPRD',aTags.Album);
 PutInfo('IGNR',aTags.Genre);
 PutInfo('ICRD',aTags.Year);
 PutInfo('ICMT',aTags.Comment);
 PutInfo('ISFT',aTags.Software);
 PasLLMAudioWrite32LE(@Buffer.Bytes[4],TPasLLMUInt32(Buffer.Size-8));
 result:=Buffer.Finish;
end;

function PasLLMAudioMetadataWAVChunks(const aMetadata:TPasLLMAudioMetadata;const aSampleRate:TPasLLMInt64):TPasLLMUInt8DynamicArray;
var Buffer:TPasLLMAudioMetadataBuffer;
    Index,Count,ListAt,TextSize:TPasLLMSizeInt;
    Float:TPasLLMFloat;
    FloatBits:TPasLLMUInt32;
    HasNames:boolean;
begin

 Buffer.Initialize;

 // The cue points, numbered from one, each at its place in the data chunk
 Count:=length(aMetadata.CuePoints);
 if Count>0 then begin
  Buffer.PutID('cue ');
  Buffer.Put32LE(4+(Count*24));
  Buffer.Put32LE(Count);
  for Index:=0 to Count-1 do begin
   Buffer.Put32LE(Index+1);
   Buffer.Put32LE(Frame32(aMetadata.CuePoints[Index].Position));
   Buffer.PutID('data');
   Buffer.Put32LE(0);
   Buffer.Put32LE(0);
   Buffer.Put32LE(Frame32(aMetadata.CuePoints[Index].Position));
  end;

  // Their names, only of those which have one
  HasNames:=false;
  for Index:=0 to Count-1 do begin
   if length(aMetadata.CuePoints[Index].Name)>0 then begin
    HasNames:=true;
    break;
   end;
  end;
  if HasNames then begin
   Buffer.PutID('LIST');
   ListAt:=Buffer.Size;
   Buffer.Put32LE(0);
   Buffer.PutID('adtl');
   for Index:=0 to Count-1 do begin
    if length(aMetadata.CuePoints[Index].Name)>0 then begin
     TextSize:=(4+length(aMetadata.CuePoints[Index].Name))+1;
     Buffer.PutID('labl');
     Buffer.Put32LE(TextSize);
     Buffer.Put32LE(Index+1);
     Buffer.PutBytes(@aMetadata.CuePoints[Index].Name[1],length(aMetadata.CuePoints[Index].Name));
     Buffer.PutByte(0);
     Buffer.Pad;
    end;
   end;
   PasLLMAudioWrite32LE(@Buffer.Bytes[ListAt],TPasLLMUInt32((Buffer.Size-ListAt)-4));
  end;
 end;

 // The sampler with its key and its loops, the period of a frame in nanoseconds
 if aMetadata.Sampler or (length(aMetadata.Loops)>0) then begin
  Count:=length(aMetadata.Loops);
  Buffer.PutID('smpl');
  Buffer.Put32LE(36+(Count*24));
  Buffer.Put32LE(0);
  Buffer.Put32LE(0);
  if aSampleRate>0 then begin
   Buffer.Put32LE(TPasLLMUInt32(round(1000000000.0/aSampleRate)));
  end else begin
   Buffer.Put32LE(0);
  end;
  Buffer.Put32LE(aMetadata.UnityNote);
  Buffer.Put32LE(aMetadata.PitchFraction);
  Buffer.Put32LE(0);
  Buffer.Put32LE(0);
  Buffer.Put32LE(Count);
  Buffer.Put32LE(0);
  for Index:=0 to Count-1 do begin
   Buffer.Put32LE(0);
   Buffer.Put32LE(aMetadata.Loops[Index].Kind);
   Buffer.Put32LE(Frame32(aMetadata.Loops[Index].First));
   Buffer.Put32LE(Frame32(aMetadata.Loops[Index].Last));
   Buffer.Put32LE(0);
   Buffer.Put32LE(0);
  end;
 end;

 // The loop of acid; the value after the root as other programs write it
 if aMetadata.Acid then begin
  Buffer.PutID('acid');
  Buffer.Put32LE(24);
  Buffer.Put32LE(aMetadata.AcidFlags);
  Buffer.Put16LE(TPasLLMUInt32(Min(Max(aMetadata.AcidRoot,0),127)));
  Buffer.Put16LE($8000);
  Buffer.Put32LE(0);
  Buffer.Put32LE(TPasLLMUInt32(Min(Max(aMetadata.AcidBeats,TPasLLMInt64(0)),TPasLLMInt64($ffffffff))));
  Buffer.Put16LE(TPasLLMUInt32(Min(Max(aMetadata.AcidDenominator,1),$ffff)));
  Buffer.Put16LE(TPasLLMUInt32(Min(Max(aMetadata.AcidNumerator,1),$ffff)));
  Float:=aMetadata.AcidTempo;
  Move(Float,FloatBits,SizeOf(TPasLLMUInt32));
  Buffer.Put32LE(FloatBits);
 end;

 // The time reference of the broadcast extension: version 1, nothing but the stamp
 if aMetadata.TimeReference>=0 then begin
  Buffer.PutID('bext');
  Buffer.Put32LE(602);
  Buffer.PutZero(338);
  Buffer.Put32LE(TPasLLMUInt32(aMetadata.TimeReference and TPasLLMInt64($ffffffff)));
  Buffer.Put32LE(TPasLLMUInt32(aMetadata.TimeReference shr 32));
  Buffer.Put16LE(1);
  Buffer.PutZero(602-348);
 end;

 result:=Buffer.Finish;

end;

function PasLLMAudioMetadataAIFFChunks(const aMetadata:TPasLLMAudioMetadata):TPasLLMUInt8DynamicArray;
type TMarker=record
      Position:TPasLLMInt64;
      Name:TPasLLMUTF8String;
     end;
     TMarkers=array of TMarker;
var Buffer:TPasLLMAudioMetadataBuffer;
    Markers:TMarkers;
    MarkerCount,Index,LoopIndex,BeginMarker,EndMarker,Length_,Detune,BaseNote,PlayMode:TPasLLMInt32;
    Name:TPasLLMUTF8String;
    Root:TPasLLMDouble;

 // A text chunk, only where the text is not empty
 procedure PutText(const aID:TPasLLMAudioFourCC;const aText:TPasLLMUTF8String);
 begin
  if length(aText)>0 then begin
   Buffer.PutID(aID);
   Buffer.Put32BE(length(aText));
   Buffer.PutBytes(@aText[1],length(aText));
   Buffer.Pad;
  end;
 end;

 // The number (from one) of the marker at aPosition, a new one named aName where none is there
 function MarkerAt(const aPosition:TPasLLMInt64;const aName:TPasLLMUTF8String):TPasLLMInt32;
 var MarkerIndex:TPasLLMInt32;
 begin
  for MarkerIndex:=0 to MarkerCount-1 do begin
   if Markers[MarkerIndex].Position=aPosition then begin
    result:=MarkerIndex+1;
    exit;
   end;
  end;
  if MarkerCount<65535 then begin
   SetLength(Markers,MarkerCount+1);
   Markers[MarkerCount].Position:=aPosition;
   Markers[MarkerCount].Name:=aName;
   inc(MarkerCount);
   result:=MarkerCount;
  end else begin
   result:=0;
  end;
 end;

begin

 Buffer.Initialize;

 // The texts
 PutText('NAME',aMetadata.Tags.Title);
 PutText('AUTH',aMetadata.Tags.Artist);
 PutText('ANNO',aMetadata.Tags.Comment);

 // The markers: the cue points, then the ends of the sustain loop where no cue point marks them
 MarkerCount:=Min(length(aMetadata.CuePoints),65535);
 Markers:=nil;
 SetLength(Markers,MarkerCount);
 for Index:=0 to MarkerCount-1 do begin
  Markers[Index].Position:=Frame32(aMetadata.CuePoints[Index].Position);
  Markers[Index].Name:=aMetadata.CuePoints[Index].Name;
 end;
 BeginMarker:=0;
 EndMarker:=0;
 PlayMode:=0;
 LoopIndex:=PasLLMAudioMetadataLoopOf(aMetadata,0);
 if LoopIndex<0 then begin
  LoopIndex:=PasLLMAudioMetadataLoopOf(aMetadata,1);
 end;
 if (LoopIndex>=0) and (aMetadata.Loops[LoopIndex].Last>=aMetadata.Loops[LoopIndex].First) then begin
  BeginMarker:=MarkerAt(Frame32(aMetadata.Loops[LoopIndex].First),'beg loop');
  EndMarker:=MarkerAt(Frame32(aMetadata.Loops[LoopIndex].Last+1),'end loop');
  if (BeginMarker>0) and (EndMarker>0) then begin
   if aMetadata.Loops[LoopIndex].Kind=0 then begin
    PlayMode:=1;
   end else begin
    PlayMode:=2;
   end;
  end;
 end;

 // Each name a counted string padded to an even length
 if MarkerCount>0 then begin
  Length_:=2;
  for Index:=0 to MarkerCount-1 do begin
   Name:=Copy(Markers[Index].Name,1,255);
   inc(Length_,((2+4)+(1+length(Name)))+((length(Name)+1) and 1));
  end;
  Buffer.PutID('MARK');
  Buffer.Put32BE(Length_);
  Buffer.Put16BE(MarkerCount);
  for Index:=0 to MarkerCount-1 do begin
   Name:=Copy(Markers[Index].Name,1,255);
   Buffer.Put16BE(Index+1);
   Buffer.Put32BE(Frame32(Markers[Index].Position));
   Buffer.PutByte(length(Name));
   Buffer.PutBytes(@Name[1],length(Name));
   if ((length(Name)+1) and 1)<>0 then begin
    Buffer.PutByte(0);
   end;
  end;
 end;

 // The instrument: the key as its base note and the detune in cents, the full range of notes and velocities, the
 // sustain loop, and a release loop without looping on the same markers (readers that look the markers of the release
 // loop up even where it does not loop find them so)
 if aMetadata.Sampler or (PlayMode<>0) then begin
  Root:=aMetadata.UnityNote+(aMetadata.PitchFraction/4294967296.0);
  BaseNote:=Min(Max(round(Root),0),127);
  Detune:=Min(Max(round((Root-BaseNote)*100.0),-50),50);
  Buffer.PutID('INST');
  Buffer.Put32BE(20);
  Buffer.PutByte(TPasLLMUInt8(BaseNote));
  Buffer.PutByte(TPasLLMUInt8(TPasLLMInt8(Detune)));
  Buffer.PutByte(0);
  Buffer.PutByte(127);
  Buffer.PutByte(1);
  Buffer.PutByte(127);
  Buffer.Put16BE(0);
  Buffer.Put16BE(PlayMode);
  Buffer.Put16BE(BeginMarker);
  Buffer.Put16BE(EndMarker);
  Buffer.Put16BE(0);
  Buffer.Put16BE(BeginMarker);
  Buffer.Put16BE(EndMarker);
 end;

 result:=Buffer.Finish;

end;

function PasLLMAudioMetadataLoopOf(const aMetadata:TPasLLMAudioMetadata;const aKind:TPasLLMUInt32):TPasLLMSizeInt;
var Index:TPasLLMSizeInt;
begin
 result:=-1;
 for Index:=0 to length(aMetadata.Loops)-1 do begin
  if aMetadata.Loops[Index].Kind=aKind then begin
   result:=Index;
   break;
  end;
 end;
end;

function PasLLMAudioRootOfKey(const aSharps:TPasLLMInt32;const aMinor:boolean):TPasLLMInt32;
var Root:TPasLLMInt32;
begin
 // Each sharp a fifth up from C; minor the sixth step of its major
 Root:=(aSharps*7) mod 12;
 if aMinor then begin
  Root:=Root+9;
 end;
 Root:=((Root mod 12)+12) mod 12;
 result:=60+Root;
end;

end.
