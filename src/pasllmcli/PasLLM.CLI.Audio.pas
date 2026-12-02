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
unit PasLLM.CLI.Audio;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.Arch.Language;

function PasLLMReadWAV(const aFile:string):TPasLLMLanguageAudio;

implementation

uses Classes,SysUtils,Math;

function PasLLMReadWAV(const aFile:string):TPasLLMLanguageAudio;
const SubtypeTail:array[0..13] of TPasLLMUInt8=($00,$00,$00,$00,$10,$00,$80,$00,$00,$aa,$00,$38,$9b,$71);
var Stream:TFileStream;
    Chunk:array[0..3] of AnsiChar;
    Header:array[0..15] of TPasLLMUInt8;
    Extension:array[0..23] of TPasLLMUInt8;
    Buffer:TPasLLMUInt8DynamicArray;
    DataOffset,DataSize,RiffEnd,Next:TPasLLMInt64;
    ChunkSize:TPasLLMUInt32;
    Channels,FormatID,Bits,Stride,Frames,ChunkFrames,Frame,Channel,Offset,Count,Bytes:TPasLLMInt32;
    Sum:TPasLLMDouble;
    WordValue:TPasLLMUInt32;
    FloatValue:TPasLLMFloat;

 function LE32(const aData:PPasLLMUInt8):TPasLLMUInt32;
 begin
  result:=((TPasLLMUInt32(PPasLLMUInt8Array(aData)^[3]) shl 24) or (TPasLLMUInt32(PPasLLMUInt8Array(aData)^[2]) shl 16)) or
          ((TPasLLMUInt32(PPasLLMUInt8Array(aData)^[1]) shl 8) or aData^);
 end;

begin

 result:=Default(TPasLLMLanguageAudio);
 Stream:=TFileStream.Create(aFile,fmOpenRead or fmShareDenyWrite);
 try
  Stream.ReadBuffer(Chunk,4);
  if Chunk<>'RIFF' then begin
   raise EReadError.Create('Expected a RIFF WAVE file');
  end;
  Stream.ReadBuffer(Header,4);
  RiffEnd:=TPasLLMInt64(LE32(@Header[0]))+8;
  Stream.ReadBuffer(Chunk,4);
  if (Chunk<>'WAVE') or (RiffEnd>Stream.Size) then begin
   raise EReadError.Create('Invalid WAVE header');
  end;

  // Locate the format and the sample data even when ancillary chunks precede them.
  DataOffset:=0;
  DataSize:=0;
  Stride:=0;
  Channels:=0;
  FormatID:=0;
  Bits:=0;
  while Stream.Position<=(RiffEnd-8) do begin
   Stream.ReadBuffer(Chunk,4);
   Stream.ReadBuffer(Header,4);
   ChunkSize:=LE32(@Header[0]);
   Next:=Stream.Position+ChunkSize;
   if Next>RiffEnd then begin
    raise EReadError.Create('Truncated WAVE chunk');
   end;
   if (Chunk='fmt ') and (ChunkSize>=16) then begin
    Stream.ReadBuffer(Header,16);
    FormatID:=(TPasLLMInt32(Header[1]) shl 8) or Header[0];
    Channels:=(TPasLLMInt32(Header[3]) shl 8) or Header[2];
    result.SampleRate:=LE32(@Header[4]);
    Stride:=(TPasLLMInt32(Header[13]) shl 8) or Header[12];
    Bits:=(TPasLLMInt32(Header[15]) shl 8) or Header[14];

    // DAW exports can carry the PCM or float subtype in a WAVEFORMATEXTENSIBLE header.
    if FormatID=$fffe then begin
     if ChunkSize<40 then begin
      raise EReadError.Create('Incomplete extensible WAVE format');
     end;
     Stream.ReadBuffer(Extension,SizeOf(Extension));
     if ((Extension[0] or (TPasLLMUInt32(Extension[1]) shl 8))<22) or
        ((Extension[2] or (TPasLLMUInt32(Extension[3]) shl 8))>TPasLLMUInt32(Bits)) or
        (not CompareMem(@Extension[10],@SubtypeTail[0],SizeOf(SubtypeTail))) then begin
      raise EReadError.Create('Invalid extensible WAVE subtype');
     end;
     FormatID:=Extension[8] or (TPasLLMInt32(Extension[9]) shl 8);
    end;
   end else if (Chunk='data') and (DataOffset=0) then begin
    DataOffset:=Stream.Position;
    DataSize:=ChunkSize;
   end;
   Stream.Position:=Next+(ChunkSize and 1);
  end;

  Bytes:=Bits div 8;
  if (DataOffset=0) or (DataSize=0) or (Channels<1) or (result.SampleRate<1) or (result.SampleRate>768000) or
     (not (((FormatID=1) and (Bits in [8,16,24,32])) or ((FormatID=3) and (Bits=32)))) or
     (Stride<>(Bytes*Channels)) or ((DataSize mod Stride)<>0) then begin
   raise EReadError.Create('Expected PCM or IEEE float WAVE with complete audio frames');
  end;

  // One Gemma audio input covers up to thirty seconds. Read and mix only its time window.
  Frames:=min(DataSize div Stride,TPasLLMInt64(result.SampleRate)*30);
  SetLength(result.Samples,Frames);
  ChunkFrames:=max(1,65536 div Stride);
  SetLength(Buffer,ChunkFrames*Stride);
  Stream.Position:=DataOffset;
  Frame:=0;
  while Frame<Frames do begin
   Count:=min(ChunkFrames,Frames-Frame);
   Stream.ReadBuffer(Buffer[0],Count*Stride);
   Offset:=0;
   while Offset<(Count*Stride) do begin
    Sum:=0;
    for Channel:=0 to Channels-1 do begin
     case Bits of
      8:begin
       FloatValue:=(TPasLLMInt32(Buffer[Offset])-128)/128.0;
      end;
      16:begin
       WordValue:=Buffer[Offset] or (TPasLLMUInt32(Buffer[Offset+1]) shl 8);
       FloatValue:=TPasLLMInt16(WordValue)/32768.0;
      end;
      24:begin
       WordValue:=(TPasLLMUInt32(Buffer[Offset]) shl 8) or (TPasLLMUInt32(Buffer[Offset+1]) shl 16) or
                  (TPasLLMUInt32(Buffer[Offset+2]) shl 24);
       FloatValue:=TPasLLMInt32(WordValue)/2147483648.0;
      end;
      else begin
       WordValue:=LE32(@Buffer[Offset]);
       if FormatID=3 then begin
        Move(WordValue,FloatValue,SizeOf(FloatValue));
       end else begin
        FloatValue:=TPasLLMInt32(WordValue)/2147483648.0;
       end;
      end;
     end;
     Sum:=Sum+FloatValue;
     inc(Offset,Bytes);
    end;

    if IsNan(Sum) or IsInfinite(Sum) then begin
     raise EReadError.Create('Non-finite WAVE sample');
    end;
    result.Samples[Frame]:=Sum/Channels;
    inc(Frame);
   end;
  end;

 finally
  FreeAndNil(Stream);
 end;

end;

end.
