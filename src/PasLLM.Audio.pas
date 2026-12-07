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
unit PasLLM.Audio;
{$i PasLLM.inc}

interface

uses SysUtils,
     PasLLM.Types;

type EPasLLMAudio=class(Exception);

     // Audio as 32-bit floats, nominally within -1..1, stored channel by channel: all frames of the first channel,
     // then all of the second and so on, as the music API keeps them.
     TPasLLMAudioSamples=record
      SampleRate:TPasLLMInt32;
      Channels:TPasLLMInt32;
      Frames:TPasLLMSizeInt;
      Samples:TPasLLMFloatDynamicArray;
      // Raises EPasLLMAudio unless rate, channel count and buffer size fit together
      procedure Validate;
     end;
     PPasLLMAudioSamples=^TPasLLMAudioSamples;

     // What the encoders write into a file besides its sound, the same for every format: title, artist, album,
     // genre, year, comment and the program that wrote it, each in UTF-8 and empty for none
     TPasLLMAudioTags=record
      Title:TPasLLMUTF8String;
      Artist:TPasLLMUTF8String;
      Album:TPasLLMUTF8String;
      Genre:TPasLLMUTF8String;
      Year:TPasLLMUTF8String;
      Comment:TPasLLMUTF8String;
      Software:TPasLLMUTF8String;
     end;
     PPasLLMAudioTags=^TPasLLMAudioTags;

     // A comment as NAME=value: the field name in ASCII without "=", its value in UTF-8
     TPasLLMAudioTagComment=record
      Name:TPasLLMUTF8String;
      Value:TPasLLMUTF8String;
     end;
     PPasLLMAudioTagComment=^TPasLLMAudioTagComment;

     TPasLLMAudioTagComments=array of TPasLLMAudioTagComment;

     // The sample format of uncompressed output: integers of 8 to 32 bits or IEEE floats of 32 or 64 bits
     TPasLLMAudioSampleFormat=
      (
       PCM8,
       PCM16,
       PCM24,
       PCM32,
       Float32,
       Float64
      );
     PPasLLMAudioSampleFormat=^TPasLLMAudioSampleFormat;

// Largest channel count the codecs accept.
const PasLLMAudioMaximumChannels=255;

// Bits per stored sample of a sample format.
function PasLLMAudioSampleFormatBits(const aFormat:TPasLLMAudioSampleFormat):TPasLLMInt32;

// Whether a sample format stores floats.
function PasLLMAudioSampleFormatIsFloat(const aFormat:TPasLLMAudioSampleFormat):boolean;

// A sample as an integer of aBits bits: rounded on the scale 2^(aBits-1), held to -2^(aBits-1)..2^(aBits-1)-1, NaN as
// zero. aBits from 2 to 32.
function PasLLMAudioQuantize(const aValue:TPasLLMFloat;const aBits:TPasLLMInt32):TPasLLMInt32;

// The tags as comments of the kind Vorbis, Opus and FLAC use: TITLE, ARTIST, ALBUM, GENRE, DATE, COMMENT, ENCODER,
// the empty ones left out.
function PasLLMAudioTagsComments(const aTags:TPasLLMAudioTags):TPasLLMAudioTagComments;

// Arithmetic shift to the right of a 32-bit value, rounding towards minus infinity on every compiler.
function PasLLMAudioShiftRight32(const aValue,aShift:TPasLLMInt32):TPasLLMInt32; {$ifdef CAN_INLINE}inline;{$endif}

// Arithmetic shift to the right of a 64-bit value, rounding towards minus infinity on every compiler.
function PasLLMAudioShiftRight64(const aValue:TPasLLMInt64;const aShift:TPasLLMInt32):TPasLLMInt64; {$ifdef CAN_INLINE}inline;{$endif}

// Index of the highest set bit of a value, 0 for 1 and -1 for 0.
function PasLLMAudioHighestBit(const aValue:TPasLLMUInt32):TPasLLMInt32;

// Little- and big-endian reads from memory without alignment requirements.
function PasLLMAudioRead16LE(const aData:TPasLLMPointer):TPasLLMUInt16; {$ifdef CAN_INLINE}inline;{$endif}
function PasLLMAudioRead32LE(const aData:TPasLLMPointer):TPasLLMUInt32; {$ifdef CAN_INLINE}inline;{$endif}
function PasLLMAudioRead64LE(const aData:TPasLLMPointer):TPasLLMUInt64; {$ifdef CAN_INLINE}inline;{$endif}
function PasLLMAudioRead16BE(const aData:TPasLLMPointer):TPasLLMUInt16; {$ifdef CAN_INLINE}inline;{$endif}
function PasLLMAudioRead32BE(const aData:TPasLLMPointer):TPasLLMUInt32; {$ifdef CAN_INLINE}inline;{$endif}
function PasLLMAudioRead64BE(const aData:TPasLLMPointer):TPasLLMUInt64; {$ifdef CAN_INLINE}inline;{$endif}

// Little- and big-endian writes to memory without alignment requirements.
procedure PasLLMAudioWrite16LE(const aData:TPasLLMPointer;const aValue:TPasLLMUInt16); {$ifdef CAN_INLINE}inline;{$endif}
procedure PasLLMAudioWrite32LE(const aData:TPasLLMPointer;const aValue:TPasLLMUInt32); {$ifdef CAN_INLINE}inline;{$endif}
procedure PasLLMAudioWrite64LE(const aData:TPasLLMPointer;const aValue:TPasLLMUInt64); {$ifdef CAN_INLINE}inline;{$endif}
procedure PasLLMAudioWrite16BE(const aData:TPasLLMPointer;const aValue:TPasLLMUInt16); {$ifdef CAN_INLINE}inline;{$endif}
procedure PasLLMAudioWrite32BE(const aData:TPasLLMPointer;const aValue:TPasLLMUInt32); {$ifdef CAN_INLINE}inline;{$endif}
procedure PasLLMAudioWrite64BE(const aData:TPasLLMPointer;const aValue:TPasLLMUInt64); {$ifdef CAN_INLINE}inline;{$endif}

implementation

uses Math;

procedure TPasLLMAudioSamples.Validate;
begin
 if (SampleRate<=0) or (Channels<=0) or (Channels>PasLLMAudioMaximumChannels) or (Frames<0) then begin
  raise EPasLLMAudio.Create('Invalid audio rate, channel count or length');
 end;
 if Frames>(high(TPasLLMSizeInt) div (Channels*SizeOf(TPasLLMFloat))) then begin
  raise EPasLLMAudio.Create('Audio exceeds the addressable buffer size');
 end;
 if length(Samples)<>(Frames*Channels) then begin
  raise EPasLLMAudio.Create('Audio buffer does not match its channel count and length');
 end;
end;

function PasLLMAudioSampleFormatBits(const aFormat:TPasLLMAudioSampleFormat):TPasLLMInt32;
begin
 case aFormat of
  TPasLLMAudioSampleFormat.PCM8:begin
   result:=8;
  end;
  TPasLLMAudioSampleFormat.PCM16:begin
   result:=16;
  end;
  TPasLLMAudioSampleFormat.PCM24:begin
   result:=24;
  end;
  TPasLLMAudioSampleFormat.PCM32,TPasLLMAudioSampleFormat.Float32:begin
   result:=32;
  end;
  TPasLLMAudioSampleFormat.Float64:begin
   result:=64;
  end;
  else begin
   result:=16;
  end;
 end;
end;

function PasLLMAudioSampleFormatIsFloat(const aFormat:TPasLLMAudioSampleFormat):boolean;
begin
 result:=aFormat in [TPasLLMAudioSampleFormat.Float32,TPasLLMAudioSampleFormat.Float64];
end;

function PasLLMAudioQuantize(const aValue:TPasLLMFloat;const aBits:TPasLLMInt32):TPasLLMInt32;
var Limit,Value:TPasLLMInt64;
begin
 Limit:=TPasLLMInt64(1) shl (aBits-1);
 if IsNaN(aValue) then begin
  result:=0;
 end else if aValue>=1.0 then begin
  result:=TPasLLMInt32(Limit-1);
 end else if aValue<-1.0 then begin
  result:=TPasLLMInt32(-Limit);
 end else begin
  Value:=round(TPasLLMDouble(aValue)*Limit);
  if Value>=Limit then begin
   Value:=Limit-1;
  end else if Value<(-Limit) then begin
   Value:=-Limit;
  end;
  result:=TPasLLMInt32(Value);
 end;
end;

function PasLLMAudioTagsComments(const aTags:TPasLLMAudioTags):TPasLLMAudioTagComments;
var Count:TPasLLMInt32;

 procedure Add(const aName,aValue:TPasLLMUTF8String);
 begin
  if length(aValue)>0 then begin
   result[Count].Name:=aName;
   result[Count].Value:=aValue;
   inc(Count);
  end;
 end;

begin
 result:=nil;
 SetLength(result,7);
 Count:=0;
 Add('TITLE',aTags.Title);
 Add('ARTIST',aTags.Artist);
 Add('ALBUM',aTags.Album);
 Add('GENRE',aTags.Genre);
 Add('DATE',aTags.Year);
 Add('COMMENT',aTags.Comment);
 Add('ENCODER',aTags.Software);
 SetLength(result,Count);
end;

function PasLLMAudioShiftRight32(const aValue,aShift:TPasLLMInt32):TPasLLMInt32;
begin
 {$ifdef HasSAR}
 result:=SarLongint(aValue,aShift);
 {$else}
 if aValue<0 then begin
  result:=not ((not aValue) shr aShift);
 end else begin
  result:=aValue shr aShift;
 end;
 {$endif}
end;

function PasLLMAudioShiftRight64(const aValue:TPasLLMInt64;const aShift:TPasLLMInt32):TPasLLMInt64;
begin
 {$ifdef HasSAR}
 result:=SarInt64(aValue,aShift);
 {$else}
 if aValue<0 then begin
  result:=not ((not aValue) shr aShift);
 end else begin
  result:=aValue shr aShift;
 end;
 {$endif}
end;

function PasLLMAudioHighestBit(const aValue:TPasLLMUInt32):TPasLLMInt32;
var Value:TPasLLMUInt32;
begin
 if aValue=0 then begin
  result:=-1;
 end else begin

  // Binary search over the halves, quarters and so on of the word
  result:=0;
  Value:=aValue;
  if (Value and TPasLLMUInt32($ffff0000))<>0 then begin
   Value:=Value shr 16;
   inc(result,16);
  end;
  if (Value and $ff00)<>0 then begin
   Value:=Value shr 8;
   inc(result,8);
  end;
  if (Value and $f0)<>0 then begin
   Value:=Value shr 4;
   inc(result,4);
  end;
  if (Value and $c)<>0 then begin
   Value:=Value shr 2;
   inc(result,2);
  end;
  if (Value and 2)<>0 then begin
   inc(result);
  end;

 end;
end;

function PasLLMAudioRead16LE(const aData:TPasLLMPointer):TPasLLMUInt16;
begin
 result:=TPasLLMUInt16(PPasLLMUInt8Array(aData)^[0] or (TPasLLMUInt16(PPasLLMUInt8Array(aData)^[1]) shl 8));
end;

function PasLLMAudioRead32LE(const aData:TPasLLMPointer):TPasLLMUInt32;
begin
 result:=((TPasLLMUInt32(PPasLLMUInt8Array(aData)^[0]) or
           (TPasLLMUInt32(PPasLLMUInt8Array(aData)^[1]) shl 8)) or
          (TPasLLMUInt32(PPasLLMUInt8Array(aData)^[2]) shl 16)) or
         (TPasLLMUInt32(PPasLLMUInt8Array(aData)^[3]) shl 24);
end;

function PasLLMAudioRead64LE(const aData:TPasLLMPointer):TPasLLMUInt64;
begin
 result:=TPasLLMUInt64(PasLLMAudioRead32LE(aData)) or
         (TPasLLMUInt64(PasLLMAudioRead32LE(@PPasLLMUInt8Array(aData)^[4])) shl 32);
end;

function PasLLMAudioRead16BE(const aData:TPasLLMPointer):TPasLLMUInt16;
begin
 result:=TPasLLMUInt16((TPasLLMUInt16(PPasLLMUInt8Array(aData)^[0]) shl 8) or PPasLLMUInt8Array(aData)^[1]);
end;

function PasLLMAudioRead32BE(const aData:TPasLLMPointer):TPasLLMUInt32;
begin
 result:=(((TPasLLMUInt32(PPasLLMUInt8Array(aData)^[0]) shl 24) or
           (TPasLLMUInt32(PPasLLMUInt8Array(aData)^[1]) shl 16)) or
          (TPasLLMUInt32(PPasLLMUInt8Array(aData)^[2]) shl 8)) or
         TPasLLMUInt32(PPasLLMUInt8Array(aData)^[3]);
end;

function PasLLMAudioRead64BE(const aData:TPasLLMPointer):TPasLLMUInt64;
begin
 result:=(TPasLLMUInt64(PasLLMAudioRead32BE(aData)) shl 32) or
         TPasLLMUInt64(PasLLMAudioRead32BE(@PPasLLMUInt8Array(aData)^[4]));
end;

procedure PasLLMAudioWrite16LE(const aData:TPasLLMPointer;const aValue:TPasLLMUInt16);
begin
 PPasLLMUInt8Array(aData)^[0]:=TPasLLMUInt8(aValue and $ff);
 PPasLLMUInt8Array(aData)^[1]:=TPasLLMUInt8(aValue shr 8);
end;

procedure PasLLMAudioWrite32LE(const aData:TPasLLMPointer;const aValue:TPasLLMUInt32);
begin
 PPasLLMUInt8Array(aData)^[0]:=TPasLLMUInt8(aValue and $ff);
 PPasLLMUInt8Array(aData)^[1]:=TPasLLMUInt8((aValue shr 8) and $ff);
 PPasLLMUInt8Array(aData)^[2]:=TPasLLMUInt8((aValue shr 16) and $ff);
 PPasLLMUInt8Array(aData)^[3]:=TPasLLMUInt8(aValue shr 24);
end;

procedure PasLLMAudioWrite64LE(const aData:TPasLLMPointer;const aValue:TPasLLMUInt64);
begin
 PasLLMAudioWrite32LE(aData,TPasLLMUInt32(aValue and TPasLLMUInt64($ffffffff)));
 PasLLMAudioWrite32LE(@PPasLLMUInt8Array(aData)^[4],TPasLLMUInt32(aValue shr 32));
end;

procedure PasLLMAudioWrite16BE(const aData:TPasLLMPointer;const aValue:TPasLLMUInt16);
begin
 PPasLLMUInt8Array(aData)^[0]:=TPasLLMUInt8(aValue shr 8);
 PPasLLMUInt8Array(aData)^[1]:=TPasLLMUInt8(aValue and $ff);
end;

procedure PasLLMAudioWrite32BE(const aData:TPasLLMPointer;const aValue:TPasLLMUInt32);
begin
 PPasLLMUInt8Array(aData)^[0]:=TPasLLMUInt8(aValue shr 24);
 PPasLLMUInt8Array(aData)^[1]:=TPasLLMUInt8((aValue shr 16) and $ff);
 PPasLLMUInt8Array(aData)^[2]:=TPasLLMUInt8((aValue shr 8) and $ff);
 PPasLLMUInt8Array(aData)^[3]:=TPasLLMUInt8(aValue and $ff);
end;

procedure PasLLMAudioWrite64BE(const aData:TPasLLMPointer;const aValue:TPasLLMUInt64);
begin
 PasLLMAudioWrite32BE(aData,TPasLLMUInt32(aValue shr 32));
 PasLLMAudioWrite32BE(@PPasLLMUInt8Array(aData)^[4],TPasLLMUInt32(aValue and TPasLLMUInt64($ffffffff)));
end;

end.
