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
unit PasLLM.Audio.AIFF;
{$i PasLLM.inc}

// AIFF (version 1.3) and AIFF-C files, big endian throughout.
//
// Read: "COMM" with the channels, the frames, the bits and the rate as an 80-bit extended number (in AIFF-C also the
// kind of compression), "SSND" with the samples behind its offset. Integers of 1 to 32 bits big endian ("NONE",
// "twos") or little endian ("sowt") in as many bytes as they need, left-justified, 8-bit unsigned ("raw "), floats of
// 32 and 64 bits ("fl32", "fl64"), A-law and mu-law, and IMA ADPCM in packets of 34 bytes per channel with 64 frames
// each ("ima4"). An SSND chunk that claims more than the file holds, or a size of zero, counts up to the end of the
// file.
//
// Write: AIFF for integers of 8, 16, 24 and 32 bits, AIFF-C with "FVER" for floats of 32 and 64 bits ("fl32",
// "fl64"); the title, artist and comment as NAME, AUTH and ANNO, the cue points as MARK and the key and sustain loop
// of a sampler as INST, all before the samples. All sizes are of 32 bits, so a file ends at 4 GiB.

interface

uses SysUtils,
     PasLLM.Types,
     PasLLM.Audio,
     PasLLM.Audio.Metadata;

// Whether aData starts like an AIFF or AIFF-C file.
function PasLLMIsAIFF(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt):boolean;

// Decodes an AIFF or AIFF-C file; aBitsPerSample and aFloat describe the stored samples (16 for G.711 and IMA ADPCM).
// False for anything that is not a decodable AIFF file.
function PasLLMDecodeAIFF(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt;out aAudio:TPasLLMAudioSamples;
                          out aBitsPerSample:TPasLLMInt32;out aFloat:boolean):boolean;

// Encodes an AIFF or AIFF-C file in aFormat with the tags and, where aMetadata is assigned, its markers and
// instrument. False where the samples do not fit into 32-bit sizes.
function PasLLMEncodeAIFF(const aAudio:TPasLLMAudioSamples;const aFormat:TPasLLMAudioSampleFormat;const aTags:TPasLLMAudioTags;
                          const aMetadata:PPasLLMAudioMetadata;out aData:TPasLLMUInt8DynamicArray):boolean;

implementation

uses Math,
     PasLLM.Audio.WAV;

type TPasLLMAudioAIFFFourCC=array[0..3] of AnsiChar;

     TPasLLMAudioAIFFExtended=array[0..9] of TPasLLMUInt8;

function SameFourCC(const aData:PPasLLMUInt8Array;const aID:TPasLLMAudioAIFFFourCC):boolean;
begin
 result:=(AnsiChar(aData^[0])=aID[0]) and (AnsiChar(aData^[1])=aID[1]) and (AnsiChar(aData^[2])=aID[2]) and
         (AnsiChar(aData^[3])=aID[3]);
end;

// An 80-bit extended number, big endian, as a double.
function ExtendedToDouble(const aValue:PPasLLMUInt8Array):TPasLLMDouble;
var Exponent,Index:TPasLLMInt32;
    Mantissa:TPasLLMUInt64;
begin
 Exponent:=((TPasLLMInt32(aValue^[0]) and $7f) shl 8) or aValue^[1];
 Mantissa:=0;
 for Index:=2 to 9 do begin
  Mantissa:=(Mantissa shl 8) or aValue^[Index];
 end;
 if Mantissa=0 then begin
  result:=0.0;
 end else begin
  result:=Ldexp(TPasLLMInt64(Mantissa shr 11),(Exponent-16383-63)+11);
 end;
 if (aValue^[0] and $80)<>0 then begin
  result:=-result;
 end;
end;

// A positive number as an IEEE 754 extended of 80 bits: sign and a biased exponent of 15 bits, a mantissa of 64 bits
// with its leading one.
function DoubleToExtended(const aValue:TPasLLMDouble):TPasLLMAudioAIFFExtended;
var Mantissa:TPasLLMUInt64;
    Exponent,Index:TPasLLMInt32;
    Fraction:TPasLLMDouble;
begin
 FillChar(result,SizeOf(TPasLLMAudioAIFFExtended),#0);
 if aValue>0.0 then begin
  Frexp(aValue,Fraction,Exponent);
  // aValue = Fraction*2^Exponent with 0.5<=Fraction<1: the mantissa is Fraction*2^64, the exponent one less
  Mantissa:=TPasLLMUInt64(Trunc(Fraction*4294967296.0)) shl 32;
  Mantissa:=Mantissa or TPasLLMUInt64(Trunc(((Fraction*4294967296.0)-Trunc(Fraction*4294967296.0))*4294967296.0));
  Exponent:=(Exponent-1)+16383;
  result[0]:=TPasLLMUInt8(Exponent shr 8) and $7f;
  result[1]:=TPasLLMUInt8(Exponent and $ff);
  for Index:=0 to 7 do begin
   result[2+Index]:=TPasLLMUInt8((Mantissa shr (56-(Index*8))) and $ff);
  end;
 end;
end;

function PasLLMIsAIFF(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt):boolean;
var Data:PPasLLMUInt8Array;
begin
 Data:=aData;
 result:=assigned(Data) and (aSize>=12) and SameFourCC(@Data^[0],'FORM') and
         (SameFourCC(@Data^[8],'AIFF') or SameFourCC(@Data^[8],'AIFC'));
end;

function PasLLMDecodeAIFF(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt;out aAudio:TPasLLMAudioSamples;
                          out aBitsPerSample:TPasLLMInt32;out aFloat:boolean):boolean;
type TIMAState=record
      Predictor:TPasLLMInt32;
      StepIndex:TPasLLMInt32;
     end;
     TIMAStates=array of TIMAState;
var Data,Sound,Sample:PPasLLMUInt8Array;
    Compression:TPasLLMAudioAIFFFourCC;
    States:TIMAStates;
    ChunkSize,FrameCount,SoundOffset:TPasLLMUInt32;
    Position,SoundStart,SoundBytes,Frames,Packets,At:TPasLLMInt64;
    FrameIndex,PacketIndex:TPasLLMSizeInt;
    Channels,Bits,BytesPerSample,ChannelIndex,ByteIndex,Nibble,Code,Predictor,StepIndex:TPasLLMInt32;
    Rate:TPasLLMDouble;
    Raw32:TPasLLMUInt32;
    Raw64:TPasLLMUInt64;
    Float32Value:TPasLLMFloat;
    Float64Value:TPasLLMDouble;
    HasCommon,HasSound,LittleEndian:boolean;
    Output:PPasLLMFloatArray;

 // The frame count of the samples there are, at most what COMM says
 function FramesOf(const aBytesPerFrame:TPasLLMInt64):TPasLLMInt64;
 begin
  result:=Min(TPasLLMInt64(FrameCount),SoundBytes div aBytesPerFrame);
 end;

 procedure Allocate(const aFrames:TPasLLMInt64);
 begin
  if aFrames>(high(TPasLLMSizeInt) div (Channels*SizeOf(TPasLLMFloat))) then begin
   raise EPasLLMAudio.Create('AIFF samples exceed the addressable size');
  end;
  Frames:=aFrames;
  aAudio.Frames:=Frames;
  SetLength(aAudio.Samples,Frames*Channels);
  if Frames>0 then begin
   Output:=@aAudio.Samples[0];
  end else begin
   Output:=nil;
  end;
 end;

begin

 result:=false;
 aAudio.SampleRate:=0;
 aAudio.Channels:=0;
 aAudio.Frames:=0;
 aAudio.Samples:=nil;
 aBitsPerSample:=0;
 aFloat:=false;
 if not PasLLMIsAIFF(aData,aSize) then begin
  exit;
 end;
 Data:=aData;

 try

  HasCommon:=false;
  HasSound:=false;
  Channels:=0;
  Bits:=0;
  FrameCount:=0;
  Rate:=0.0;
  Compression:='NONE';
  SoundStart:=0;
  SoundBytes:=0;

  // The chunks one after the other, each padded to an even length
  Position:=12;
  while (Position+8)<=aSize do begin
   ChunkSize:=PasLLMAudioRead32BE(@Data^[Position+4]);
   if SameFourCC(@Data^[Position],'COMM') and (ChunkSize>=18) and ((Position+8+18)<=aSize) then begin
    Channels:=PasLLMAudioRead16BE(@Data^[Position+8]);
    FrameCount:=PasLLMAudioRead32BE(@Data^[Position+10]);
    Bits:=PasLLMAudioRead16BE(@Data^[Position+14]);
    Rate:=ExtendedToDouble(@Data^[Position+16]);
    if (ChunkSize>=22) and ((Position+8+22)<=aSize) then begin
     Move(Data^[Position+26],Compression[0],4);
    end;
    HasCommon:=true;
   end else if SameFourCC(@Data^[Position],'SSND') and ((Position+16)<=aSize) and (not HasSound) then begin
    SoundOffset:=PasLLMAudioRead32BE(@Data^[Position+8]);
    SoundStart:=(Position+16)+SoundOffset;
    if (ChunkSize=0) or (((Position+8)+TPasLLMInt64(ChunkSize))>aSize) then begin
     SoundBytes:=aSize-SoundStart;
    end else begin
     SoundBytes:=(TPasLLMInt64(ChunkSize)-8)-SoundOffset;
    end;
    SoundBytes:=Max(0,Min(SoundBytes,aSize-SoundStart));
    HasSound:=true;
   end;
   Position:=((Position+8)+ChunkSize)+(ChunkSize and 1);
  end;
  if (not (HasCommon and HasSound)) or (Channels<1) or (Rate<1.0) or (Rate>high(TPasLLMInt32)) then begin
   exit;
  end;
  if SoundBytes>0 then begin
   Sound:=@Data^[SoundStart];
  end else begin
   Sound:=nil;
  end;
  aAudio.SampleRate:=round(Rate);
  aAudio.Channels:=Channels;

  // IMA ADPCM: packets of 34 bytes per channel, a header with the top nine bits of the predictor and the step index,
  // then 64 codes of four bits, the low half of a byte first. The state of a channel goes on from packet to packet;
  // the header takes its place only where its index differs or its predictor lies further than 127 from the one
  // reached, as the decoders of QuickTime do
  if SameFourCC(@Compression[0],'ima4') then begin
   aBitsPerSample:=16;
   Packets:=SoundBytes div (34*Channels);
   Frames:=Packets*64;
   if (FrameCount>Packets) and (FrameCount<Frames) then begin
    Frames:=FrameCount;
   end;
   Allocate(Frames);
   States:=nil;
   SetLength(States,Channels);
   for ChannelIndex:=0 to Channels-1 do begin
    States[ChannelIndex].Predictor:=0;
    States[ChannelIndex].StepIndex:=0;
   end;
   for PacketIndex:=0 to Packets-1 do begin
    for ChannelIndex:=0 to Channels-1 do begin
     At:=((PacketIndex*Channels)+ChannelIndex)*34;
     Predictor:=TPasLLMInt16(TPasLLMUInt16((TPasLLMUInt16(Sound^[At]) shl 8) or (Sound^[At+1] and $80)));
     StepIndex:=Min(Max(Sound^[At+1] and $7f,0),88);
     if (StepIndex=States[ChannelIndex].StepIndex) and (abs(Predictor-States[ChannelIndex].Predictor)<=$7f) then begin
      Predictor:=States[ChannelIndex].Predictor;
     end;
     for ByteIndex:=0 to 31 do begin
      for Nibble:=0 to 1 do begin
       FrameIndex:=(PacketIndex*64)+((ByteIndex*2)+Nibble);
       Code:=(Sound^[(At+2)+ByteIndex] shr (Nibble*4)) and $f;
       PasLLMAudioIMADecodeNibble(Code,Predictor,StepIndex);
       if FrameIndex<Frames then begin
        Output^[(ChannelIndex*Frames)+FrameIndex]:=Predictor*(1.0/32768.0);
       end;
      end;
     end;
     States[ChannelIndex].Predictor:=Predictor;
     States[ChannelIndex].StepIndex:=StepIndex;
    end;
   end;
   States:=nil;

  // A-law and mu-law, a byte each
  end else if SameFourCC(@Compression[0],'alaw') or SameFourCC(@Compression[0],'ALAW') or
              SameFourCC(@Compression[0],'ulaw') or SameFourCC(@Compression[0],'ULAW') then begin
   aBitsPerSample:=16;
   Allocate(FramesOf(Channels));
   for FrameIndex:=0 to Frames-1 do begin
    for ChannelIndex:=0 to Channels-1 do begin
     At:=(FrameIndex*Channels)+ChannelIndex;
     if SameFourCC(@Compression[0],'alaw') or SameFourCC(@Compression[0],'ALAW') then begin
      Output^[(ChannelIndex*Frames)+FrameIndex]:=PasLLMAudioALawToLinear(Sound^[At])*(1.0/32768.0);
     end else begin
      Output^[(ChannelIndex*Frames)+FrameIndex]:=PasLLMAudioMuLawToLinear(Sound^[At])*(1.0/32768.0);
     end;
    end;
   end;

  // Floats of 32 and 64 bits, big endian
  end else if SameFourCC(@Compression[0],'fl32') or SameFourCC(@Compression[0],'FL32') or
              SameFourCC(@Compression[0],'fl64') or SameFourCC(@Compression[0],'FL64') then begin
   if SameFourCC(@Compression[0],'fl32') or SameFourCC(@Compression[0],'FL32') then begin
    BytesPerSample:=4;
   end else begin
    BytesPerSample:=8;
   end;
   aBitsPerSample:=BytesPerSample*8;
   aFloat:=true;
   Allocate(FramesOf(Channels*BytesPerSample));
   for FrameIndex:=0 to Frames-1 do begin
    for ChannelIndex:=0 to Channels-1 do begin
     Sample:=@Sound^[((FrameIndex*Channels)+ChannelIndex)*BytesPerSample];
     if BytesPerSample=4 then begin
      Raw32:=PasLLMAudioRead32BE(Sample);
      Move(Raw32,Float32Value,SizeOf(TPasLLMFloat));
      Output^[(ChannelIndex*Frames)+FrameIndex]:=Float32Value;
     end else begin
      Raw64:=PasLLMAudioRead64BE(Sample);
      Move(Raw64,Float64Value,SizeOf(TPasLLMDouble));
      Output^[(ChannelIndex*Frames)+FrameIndex]:=Float64Value;
     end;
    end;
   end;

  // Integers of 1 to 32 bits in as many bytes as they need, big or little endian, or 8-bit unsigned
  end else if SameFourCC(@Compression[0],'NONE') or SameFourCC(@Compression[0],'twos') or
              SameFourCC(@Compression[0],'sowt') or SameFourCC(@Compression[0],'raw ') then begin
   if SameFourCC(@Compression[0],'raw ') then begin
    BytesPerSample:=1;
    aBitsPerSample:=8;
   end else begin
    if (Bits<1) or (Bits>32) then begin
     exit;
    end;
    BytesPerSample:=(Bits+7) shr 3;
    aBitsPerSample:=Bits;
   end;
   LittleEndian:=SameFourCC(@Compression[0],'sowt');
   Allocate(FramesOf(Channels*BytesPerSample));
   for FrameIndex:=0 to Frames-1 do begin
    for ChannelIndex:=0 to Channels-1 do begin
     Sample:=@Sound^[((FrameIndex*Channels)+ChannelIndex)*BytesPerSample];
     if SameFourCC(@Compression[0],'raw ') then begin
      Output^[(ChannelIndex*Frames)+FrameIndex]:=(TPasLLMInt32(Sample^[0])-128)*(1.0/128.0);
     end else begin
      Raw32:=0;
      if LittleEndian then begin
       for ByteIndex:=BytesPerSample-1 downto 0 do begin
        Raw32:=(Raw32 shl 8) or Sample^[ByteIndex];
       end;
      end else begin
       for ByteIndex:=0 to BytesPerSample-1 do begin
        Raw32:=(Raw32 shl 8) or Sample^[ByteIndex];
       end;
      end;
      Raw32:=Raw32 shl (32-(BytesPerSample*8));
      Output^[(ChannelIndex*Frames)+FrameIndex]:=TPasLLMInt32(Raw32)*(1.0/2147483648.0);
     end;
    end;
   end;

  end else begin
   exit;
  end;

  result:=true;

 except
  aAudio.Samples:=nil;
  aAudio.Frames:=0;
  result:=false;
 end;

end;

function PasLLMEncodeAIFF(const aAudio:TPasLLMAudioSamples;const aFormat:TPasLLMAudioSampleFormat;const aTags:TPasLLMAudioTags;
                          const aMetadata:PPasLLMAudioMetadata;out aData:TPasLLMUInt8DynamicArray):boolean;
var Chunks:TPasLLMUInt8DynamicArray;
    Metadata:TPasLLMAudioMetadata;
    Bits,BytesPerSample,Channels,ChannelIndex,CommonSize,At:TPasLLMInt32;
    Float:boolean;
    SoundBytes,FileBytes,Offset:TPasLLMInt64;
    FrameIndex:TPasLLMSizeInt;
    Rate:TPasLLMAudioAIFFExtended;
    Value:TPasLLMInt32;
    Sample:TPasLLMFloat;
    SampleDouble:TPasLLMDouble;
    Float32Bits:TPasLLMUInt32;
    Float64Bits:TPasLLMUInt64;
    Target:PPasLLMUInt8Array;

 procedure PutID(const aID:TPasLLMAudioAIFFFourCC);
 begin
  Move(aID[0],aData[At],4);
  inc(At,4);
 end;

 procedure Put16(const aValue:TPasLLMUInt32);
 begin
  PasLLMAudioWrite16BE(@aData[At],TPasLLMUInt16(aValue and $ffff));
  inc(At,2);
 end;

 procedure Put32(const aValue:TPasLLMUInt32);
 begin
  PasLLMAudioWrite32BE(@aData[At],aValue);
  inc(At,4);
 end;

 procedure PutText(const aText:TPasLLMRawByteString);
 begin
  Move(aText[1],aData[At],length(aText));
  inc(At,length(aText));
 end;

begin

 result:=false;
 aData:=nil;
 aAudio.Validate;
 Channels:=aAudio.Channels;
 if Channels>$ffff then begin
  exit;
 end;
 Bits:=PasLLMAudioSampleFormatBits(aFormat);
 Float:=PasLLMAudioSampleFormatIsFloat(aFormat);
 BytesPerSample:=Bits shr 3;

 // The texts, markers and instrument; the tags given win over those of the metadata
 if assigned(aMetadata) then begin
  Metadata:=aMetadata^;
 end else begin
  Metadata:=PasLLMAudioMetadataNone;
 end;
 Metadata.Tags:=aTags;
 Chunks:=PasLLMAudioMetadataAIFFChunks(Metadata);

 // The sizes: FORM, FVER for AIFF-C, COMM (18 bytes, with the compression and its name in AIFF-C), the chunks, SSND
 SoundBytes:=(TPasLLMInt64(aAudio.Frames)*Channels)*BytesPerSample;
 if Float then begin
  CommonSize:=18+4+22;
 end else begin
  CommonSize:=18;
 end;
 FileBytes:=12+(8+CommonSize)+length(Chunks)+(16+SoundBytes)+(SoundBytes and 1);
 if Float then begin
  inc(FileBytes,12);
 end;
 {$if sizeof(pointer)<8}
 if FileBytes>high(TPasLLMSizeInt) then begin
  exit;
 end;
 {$else}
 if ((FileBytes-8)>TPasLLMInt64($ffffffff)) or (aAudio.Frames>TPasLLMInt64($ffffffff)) then begin
  exit;
 end;
 {$ifend}
 SetLength(aData,FileBytes);
 At:=0;
 PutID('FORM');
 Put32(TPasLLMUInt32(FileBytes-8));
 if Float then begin
  PutID('AIFC');
  PutID('FVER');
  Put32(4);
  Put32(TPasLLMUInt32($a2805140));
 end else begin
  PutID('AIFF');
 end;

 // The common chunk: of 18 bytes in AIFF, with the kind of the samples behind it in AIFF-C
 PutID('COMM');
 Put32(CommonSize);
 Put16(Channels);
 Put32(TPasLLMUInt32(aAudio.Frames));
 Put16(Bits);
 Rate:=DoubleToExtended(aAudio.SampleRate);
 Move(Rate[0],aData[At],10);
 inc(At,10);
 if Float then begin
  if aFormat=TPasLLMAudioSampleFormat.Float64 then begin
   PutText('fl64'#21'64-bit floating point');
  end else begin
   PutText('fl32'#21'32-bit floating point');
  end;
 end;

 // The texts, markers and instrument
 if length(Chunks)>0 then begin
  Move(Chunks[0],aData[At],length(Chunks));
  inc(At,length(Chunks));
 end;

 // The sound: no offset, no blocks
 PutID('SSND');
 Put32(TPasLLMUInt32(8+SoundBytes));
 Put32(0);
 Put32(0);
 Target:=@aData[At];
 for FrameIndex:=0 to aAudio.Frames-1 do begin
  for ChannelIndex:=0 to Channels-1 do begin
   Offset:=((FrameIndex*Channels)+ChannelIndex)*BytesPerSample;
   Sample:=aAudio.Samples[(ChannelIndex*aAudio.Frames)+FrameIndex];
   case aFormat of
    TPasLLMAudioSampleFormat.PCM8:begin
     Target^[Offset]:=TPasLLMUInt8(TPasLLMInt8(PasLLMAudioQuantize(Sample,8)));
    end;
    TPasLLMAudioSampleFormat.PCM16:begin
     PasLLMAudioWrite16BE(@Target^[Offset],TPasLLMUInt16(TPasLLMInt16(PasLLMAudioQuantize(Sample,16))));
    end;
    TPasLLMAudioSampleFormat.PCM24:begin
     Value:=PasLLMAudioQuantize(Sample,24);
     Target^[Offset]:=TPasLLMUInt8((Value shr 16) and $ff);
     Target^[Offset+1]:=TPasLLMUInt8((Value shr 8) and $ff);
     Target^[Offset+2]:=TPasLLMUInt8(Value and $ff);
    end;
    TPasLLMAudioSampleFormat.PCM32:begin
     PasLLMAudioWrite32BE(@Target^[Offset],TPasLLMUInt32(PasLLMAudioQuantize(Sample,32)));
    end;
    TPasLLMAudioSampleFormat.Float32:begin
     Move(Sample,Float32Bits,SizeOf(TPasLLMUInt32));
     PasLLMAudioWrite32BE(@Target^[Offset],Float32Bits);
    end;
    TPasLLMAudioSampleFormat.Float64:begin
     SampleDouble:=Sample;
     Move(SampleDouble,Float64Bits,SizeOf(TPasLLMUInt64));
     PasLLMAudioWrite64BE(@Target^[Offset],Float64Bits);
    end;
    else begin
    end;
   end;
  end;
 end;
 if (SoundBytes and 1)<>0 then begin
  aData[At+SoundBytes]:=0;
 end;
 result:=true;

end;

end.
