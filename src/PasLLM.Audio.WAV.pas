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
unit PasLLM.Audio.WAV;
{$i PasLLM.inc}

// WAV files (RIFF WAVE, and RF64/BW64 with their ds64 chunk for sizes beyond 32 bits).
//
// Read: integer PCM of 8 bits (unsigned) and of 9 to 64 bits (signed, left-justified in containers of 2, 3, 4 or 8
// bytes), IEEE floats of 32 and 64 bits, WAVE_FORMAT_EXTENSIBLE with the PCM and float subformats, A-law and mu-law
// (G.711) and IMA ADPCM (DVI, blocks of BlockAlign bytes with a header per channel and groups of four bytes per
// channel, as in format tag 0011h). A "pcm " chunk beside a "fmt " chunk of another format gives the format of the
// samples. A data chunk that claims more than the file holds, or whose size is unset (zero or all ones without ds64,
// as left by interrupted writers), counts up to the end of the file, in whole frames; a PCM or float data chunk whose
// declared size is not a whole number of frames is refused.
//
// Write: integer PCM of 8, 16, 24 and 32 bits, IEEE floats of 32 and 64 bits; WAVE_FORMAT_EXTENSIBLE for more than two
// channels and for integers of more than 16 bits, with the usual speaker masks; a fact chunk for floats; the tags as
// a LIST INFO before the samples; the metadata chunks behind them. A JUNK chunk reserves the room of ds64, which
// replaces it where the file grows beyond 4 GiB (RF64).
//
// Samples come and go as floats with full scale at 1.0: integers scaled by 2^-(Bits-1) of their container.

interface

uses SysUtils,
     PasLLM.Types,
     PasLLM.Audio,
     PasLLM.Audio.Metadata;

// Whether aData starts like a WAV file.
function PasLLMIsWAV(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt):boolean;

// Decodes a WAV file; aBitsPerSample and aFloat describe the stored samples (16 for G.711 and IMA ADPCM). False for
// anything that is not a decodable WAV file.
function PasLLMDecodeWAV(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt;out aAudio:TPasLLMAudioSamples;
                         out aBitsPerSample:TPasLLMInt32;out aFloat:boolean):boolean;

// Encodes a WAV file in aFormat with the tags and, where aMetadata is assigned, its chunks.
function PasLLMEncodeWAV(const aAudio:TPasLLMAudioSamples;const aFormat:TPasLLMAudioSampleFormat;const aTags:TPasLLMAudioTags;
                         const aMetadata:PPasLLMAudioMetadata;out aData:TPasLLMUInt8DynamicArray):boolean;

// The linear value of a G.711 A-law or mu-law byte, on the scale of 16-bit integers.
function PasLLMAudioALawToLinear(const aValue:TPasLLMUInt8):TPasLLMInt32;
function PasLLMAudioMuLawToLinear(const aValue:TPasLLMUInt8):TPasLLMInt32;

// The IMA ADPCM step table and index table.
const PasLLMAudioIMAStepTable:array[0..88] of TPasLLMInt32=
       (
        7,8,9,10,11,12,13,14,16,17,19,21,23,25,28,31,34,37,41,45,50,55,60,66,73,80,88,97,107,118,130,143,157,173,190,209,
        230,253,279,307,337,371,408,449,494,544,598,658,724,796,876,963,1060,1166,1282,1411,1552,1707,1878,2066,2272,2499,
        2749,3024,3327,3660,4026,4428,4871,5358,5894,6484,7132,7845,8630,9493,10442,11487,12635,13899,15289,16818,18500,
        20350,22385,24623,27086,29794,32767
       );

      PasLLMAudioIMAIndexTable:array[0..7] of TPasLLMInt32=(-1,-1,-1,-1,2,4,6,8);

// One IMA ADPCM code applied to a predictor and step index.
procedure PasLLMAudioIMADecodeNibble(const aCode:TPasLLMInt32;var aPredictor,aStepIndex:TPasLLMInt32);

implementation

uses Math;

type TPasLLMAudioWAVFourCC=array[0..3] of AnsiChar;

     TPasLLMAudioWAVGUID=array[0..15] of TPasLLMUInt8;

// The subformats of WAVE_FORMAT_EXTENSIBLE.
const WAVSubFormatPCM:TPasLLMAudioWAVGUID=(1,0,0,0,0,0,16,0,128,0,0,170,0,56,155,113);

      WAVSubFormatFloat:TPasLLMAudioWAVGUID=(3,0,0,0,0,0,16,0,128,0,0,170,0,56,155,113);

      WAVFormatPCM=$0001;

      WAVFormatFloat=$0003;

      WAVFormatALaw=$0006;

      WAVFormatMuLaw=$0007;

      WAVFormatIMAADPCM=$0011;

      WAVFormatExtensible=$fffe;

type // What a "fmt " or "pcm " chunk says
     TPasLLMAudioWAVFormat=record
      Present:boolean;
      FormatTag:TPasLLMUInt32;
      Channels:TPasLLMInt32;
      SampleRate:TPasLLMUInt32;
      BlockAlign:TPasLLMInt32;
      BitsPerSample:TPasLLMInt32;
      SamplesPerBlock:TPasLLMInt32;
     end;

function SameFourCC(const aData:PPasLLMUInt8Array;const aID:TPasLLMAudioWAVFourCC):boolean;
begin
 result:=(AnsiChar(aData^[0])=aID[0]) and (AnsiChar(aData^[1])=aID[1]) and (AnsiChar(aData^[2])=aID[2]) and
         (AnsiChar(aData^[3])=aID[3]);
end;

function PasLLMAudioALawToLinear(const aValue:TPasLLMUInt8):TPasLLMInt32;
var Value,Segment:TPasLLMInt32;
begin
 Value:=aValue xor $55;
 result:=(Value and $0f) shl 4;
 Segment:=(Value and $70) shr 4;
 case Segment of
  0:begin
   inc(result,8);
  end;
  1:begin
   inc(result,$108);
  end;
  else begin
   result:=(result+$108) shl (Segment-1);
  end;
 end;
 if (Value and $80)=0 then begin
  result:=-result;
 end;
end;

function PasLLMAudioMuLawToLinear(const aValue:TPasLLMUInt8):TPasLLMInt32;
var Value:TPasLLMInt32;
begin
 Value:=(not aValue) and $ff;
 result:=((((Value and $0f) shl 3)+$84) shl ((Value and $70) shr 4))-$84;
 if (Value and $80)<>0 then begin
  result:=-result;
 end;
end;

procedure PasLLMAudioIMADecodeNibble(const aCode:TPasLLMInt32;var aPredictor,aStepIndex:TPasLLMInt32);
var Step,Difference:TPasLLMInt32;
begin
 Step:=PasLLMAudioIMAStepTable[aStepIndex];
 Difference:=Step shr 3;
 if (aCode and 4)<>0 then begin
  inc(Difference,Step);
 end;
 if (aCode and 2)<>0 then begin
  inc(Difference,Step shr 1);
 end;
 if (aCode and 1)<>0 then begin
  inc(Difference,Step shr 2);
 end;
 if (aCode and 8)<>0 then begin
  aPredictor:=Max(aPredictor-Difference,-32768);
 end else begin
  aPredictor:=Min(aPredictor+Difference,32767);
 end;
 aStepIndex:=Min(Max(aStepIndex+PasLLMAudioIMAIndexTable[aCode and 7],0),88);
end;

function PasLLMIsWAV(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt):boolean;
var Data:PPasLLMUInt8Array;
begin
 Data:=aData;
 result:=assigned(Data) and (aSize>=12) and
         (SameFourCC(@Data^[0],'RIFF') or SameFourCC(@Data^[0],'RF64') or SameFourCC(@Data^[0],'BW64')) and
         (SameFourCC(@Data^[8],'WAVE') or SameFourCC(@Data^[8],'wave'));
end;

// The format of a "fmt " or "pcm " chunk of aLength bytes at aChunk; an extensible format takes its subformat.
function ReadFormat(const aChunk:PPasLLMUInt8Array;const aLength:TPasLLMInt64):TPasLLMAudioWAVFormat;
var GUID:TPasLLMAudioWAVGUID;
begin
 FillChar(result,SizeOf(TPasLLMAudioWAVFormat),#0);
 if aLength<16 then begin
  exit;
 end;
 result.Present:=true;
 result.FormatTag:=PasLLMAudioRead16LE(@aChunk^[0]);
 result.Channels:=PasLLMAudioRead16LE(@aChunk^[2]);
 result.SampleRate:=PasLLMAudioRead32LE(@aChunk^[4]);
 result.BlockAlign:=PasLLMAudioRead16LE(@aChunk^[12]);
 result.BitsPerSample:=PasLLMAudioRead16LE(@aChunk^[14]);
 if (result.FormatTag=WAVFormatIMAADPCM) and (aLength>=20) then begin
  result.SamplesPerBlock:=PasLLMAudioRead16LE(@aChunk^[18]);
 end;
 if (result.FormatTag=WAVFormatExtensible) and (aLength>=40) then begin
  Move(aChunk^[24],GUID[0],SizeOf(TPasLLMAudioWAVGUID));
  if CompareMem(@GUID[0],@WAVSubFormatPCM[0],SizeOf(TPasLLMAudioWAVGUID)) then begin
   result.FormatTag:=WAVFormatPCM;
  end else if CompareMem(@GUID[0],@WAVSubFormatFloat[0],SizeOf(TPasLLMAudioWAVGUID)) then begin
   result.FormatTag:=WAVFormatFloat;
  end else begin
   // Other subformats share their first two bytes with the format tag they stand for
   result.FormatTag:=PasLLMAudioRead16LE(@GUID[0]);
  end;
 end;
end;

function PasLLMDecodeWAV(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt;out aAudio:TPasLLMAudioSamples;
                         out aBitsPerSample:TPasLLMInt32;out aFloat:boolean):boolean;
var Data,Chunk,Samples:PPasLLMUInt8Array;
    Position,ChunkLength,DataStart,DataSize,DS64DataSize,Frames,Blocks,BlockStart,
    BlockBytes,FrameInBlock,Groups,FactFrames,Remaining,ChunkStart,ChunkBytes,DeclaredDataSize:TPasLLMInt64;
    FrameIndex,BlockIndex,GroupIndex:TPasLLMSizeInt;
    ChunkSize,RIFFSize:TPasLLMUInt32;
    Format,PCMFormat:TPasLLMAudioWAVFormat;
    HasData,SizesUnset:boolean;
    Channels,ChannelIndex,ContainerBytes,ByteIndex,Nibble,Code:TPasLLMInt32;
    Predictors,StepIndices:TPasLLMInt32DynamicArray;
    Raw:TPasLLMUInt64;
    Float32Bits:TPasLLMUInt32;
    Float32Value:TPasLLMFloat;
    Float64Value:TPasLLMDouble;
    Output:PPasLLMFloatArray;
begin

 result:=false;
 aAudio.SampleRate:=0;
 aAudio.Channels:=0;
 aAudio.Frames:=0;
 aAudio.Samples:=nil;
 aBitsPerSample:=0;
 aFloat:=false;
 if not PasLLMIsWAV(aData,aSize) then begin
  exit;
 end;
 Data:=aData;

 try

  // The chunks one after the other, each padded to an even length
  FillChar(Format,SizeOf(TPasLLMAudioWAVFormat),#0);
  FillChar(PCMFormat,SizeOf(TPasLLMAudioWAVFormat),#0);
  HasData:=false;
  DataStart:=0;
  DataSize:=0;
  DeclaredDataSize:=0;
  DS64DataSize:=-1;
  FactFrames:=-1;
  RIFFSize:=PasLLMAudioRead32LE(@Data^[4]);
  SizesUnset:=(RIFFSize=0) or ((RIFFSize=TPasLLMUInt32($ffffffff)) and SameFourCC(@Data^[0],'RIFF'));
  Position:=12;
  while (Position+8)<=aSize do begin
   ChunkSize:=PasLLMAudioRead32LE(@Data^[Position+4]);
   Chunk:=@Data^[Position+8];
   ChunkLength:=Min(TPasLLMInt64(ChunkSize),aSize-(Position+8));
   if SameFourCC(@Data^[Position],'ds64') then begin
    if ChunkLength>=24 then begin
     DS64DataSize:=TPasLLMInt64(PasLLMAudioRead64LE(@Chunk^[8]));
    end;
   end else if SameFourCC(@Data^[Position],'fmt ') or SameFourCC(@Data^[Position],'fmt'#0) then begin
    if not Format.Present then begin
     Format:=ReadFormat(Chunk,ChunkLength);
    end;
   end else if SameFourCC(@Data^[Position],'pcm ') or SameFourCC(@Data^[Position],'pcm'#0) then begin
    if not PCMFormat.Present then begin
     PCMFormat:=ReadFormat(Chunk,ChunkLength);
    end;
   end else if SameFourCC(@Data^[Position],'fact') then begin
    if (FactFrames<0) and (ChunkLength>=4) then begin
     FactFrames:=PasLLMAudioRead32LE(@Chunk^[0]);
    end;
   end else if SameFourCC(@Data^[Position],'data') then begin
    // The size from ds64, or up to the end of the file where it is unset in an unfinished file or too large
    ChunkStart:=Position+8;
    if (ChunkSize=TPasLLMUInt32($ffffffff)) and (DS64DataSize>=0) then begin
     ChunkBytes:=DS64DataSize;
    end else if SizesUnset and ((ChunkSize=0) or (ChunkSize=TPasLLMUInt32($ffffffff))) then begin
     ChunkBytes:=aSize-ChunkStart;
    end else begin
     ChunkBytes:=ChunkSize;
    end;
    if not HasData then begin
     DeclaredDataSize:=ChunkBytes;
    end;
    if ChunkBytes>(aSize-ChunkStart) then begin
     ChunkBytes:=aSize-ChunkStart;
    end;
    if not HasData then begin
     HasData:=true;
     DataStart:=ChunkStart;
     DataSize:=ChunkBytes;
    end;
    // Behind the samples: samples that run up to the end of the file end the walk
    if (ChunkStart+ChunkBytes)>=aSize then begin
     break;
    end;
    Position:=(ChunkStart+ChunkBytes)+(ChunkBytes and 1);
    continue;
   end;
   Position:=((Position+8)+ChunkSize)+(ChunkSize and 1);
  end;

  // A "pcm " chunk names the samples where the "fmt " chunk has another kind
  if Format.Present and PCMFormat.Present and (Format.FormatTag<>WAVFormatPCM) and (Format.FormatTag<>WAVFormatFloat) then begin
   Format:=PCMFormat;
  end;
  if (not Format.Present) or (not HasData) or (Format.Channels<1) or (Format.Channels>PasLLMAudioMaximumChannels) or
     (Format.SampleRate<1) or (Format.SampleRate>TPasLLMUInt32(high(TPasLLMInt32))) then begin
   exit;
  end;
  Channels:=Format.Channels;
  Samples:=@Data^[DataStart];
  aAudio.SampleRate:=Format.SampleRate;
  aAudio.Channels:=Channels;

  case Format.FormatTag of

   // Integers and floats in containers of whole bytes
   WAVFormatPCM,WAVFormatFloat:begin
    if (Format.BitsPerSample<1) or (Format.BitsPerSample>64) then begin
     exit;
    end;
    ContainerBytes:=(Format.BitsPerSample+7) shr 3;
    if (Format.BlockAlign>=(ContainerBytes*Channels)) and ((Format.BlockAlign mod Channels)=0) and
       ((Format.BlockAlign div Channels)<=8) then begin
     ContainerBytes:=Format.BlockAlign div Channels;
    end;
    aFloat:=Format.FormatTag=WAVFormatFloat;
    if aFloat and (ContainerBytes<>4) and (ContainerBytes<>8) then begin
     exit;
    end;
    if (not aFloat) and ((ContainerBytes=5) or (ContainerBytes=6) or (ContainerBytes=7)) then begin
     exit;
    end;
    // A header that declares a part of a frame is malformed; a file that ends before the declared size gives its
    // whole frames
    if (DeclaredDataSize mod (ContainerBytes*Channels))<>0 then begin
     exit;
    end;
    aBitsPerSample:=Format.BitsPerSample;
    Frames:=DataSize div (ContainerBytes*Channels);
    if Frames>(high(TPasLLMSizeInt) div (Channels*SizeOf(TPasLLMFloat))) then begin
     exit;
    end;
    aAudio.Frames:=Frames;
    SetLength(aAudio.Samples,Frames*Channels);
    Output:=@aAudio.Samples[0];
    for FrameIndex:=0 to Frames-1 do begin
     for ChannelIndex:=0 to Channels-1 do begin
      Chunk:=@Samples^[((FrameIndex*Channels)+ChannelIndex)*ContainerBytes];
      if aFloat then begin
       if ContainerBytes=4 then begin
        Float32Bits:=PasLLMAudioRead32LE(Chunk);
        Move(Float32Bits,Float32Value,SizeOf(TPasLLMFloat));
        Output^[(ChannelIndex*Frames)+FrameIndex]:=Float32Value;
       end else begin
        Raw:=PasLLMAudioRead64LE(Chunk);
        Move(Raw,Float64Value,SizeOf(TPasLLMDouble));
        Output^[(ChannelIndex*Frames)+FrameIndex]:=Float64Value;
       end;
      end else if ContainerBytes=1 then begin
       Output^[(ChannelIndex*Frames)+FrameIndex]:=(TPasLLMInt32(Chunk^[0])-128)*(1.0/128.0);
      end else begin
       // Left-justified into 64 bits, then signed
       Raw:=0;
       for ByteIndex:=ContainerBytes-1 downto 0 do begin
        Raw:=(Raw shl 8) or Chunk^[ByteIndex];
       end;
       Raw:=Raw shl (64-(ContainerBytes*8));
       Output^[(ChannelIndex*Frames)+FrameIndex]:=(TPasLLMInt64(Raw)*(1.0/9223372036854775808.0));
      end;
     end;
    end;
   end;

   // G.711, a byte per sample
   WAVFormatALaw,WAVFormatMuLaw:begin
    if Format.BitsPerSample<>8 then begin
     exit;
    end;
    aBitsPerSample:=16;
    Frames:=DataSize div Channels;
    if Frames>(high(TPasLLMSizeInt) div (Channels*SizeOf(TPasLLMFloat))) then begin
     exit;
    end;
    aAudio.Frames:=Frames;
    SetLength(aAudio.Samples,Frames*Channels);
    Output:=@aAudio.Samples[0];
    for FrameIndex:=0 to Frames-1 do begin
     for ChannelIndex:=0 to Channels-1 do begin
      if Format.FormatTag=WAVFormatALaw then begin
       Output^[(ChannelIndex*Frames)+FrameIndex]:=PasLLMAudioALawToLinear(Samples^[(FrameIndex*Channels)+ChannelIndex])*(1.0/32768.0);
      end else begin
       Output^[(ChannelIndex*Frames)+FrameIndex]:=PasLLMAudioMuLawToLinear(Samples^[(FrameIndex*Channels)+ChannelIndex])*(1.0/32768.0);
      end;
     end;
    end;
   end;

   // IMA ADPCM: blocks of BlockAlign bytes; per channel a header with the first sample and the step index, then
   // groups of four bytes (eight codes, low nibble first) per channel in turn
   WAVFormatIMAADPCM:begin
    if (Format.BitsPerSample<>4) or (Format.BlockAlign<(4*Channels)) then begin
     exit;
    end;
    aBitsPerSample:=16;
    BlockBytes:=Format.BlockAlign;
    Blocks:=(DataSize+(BlockBytes-1)) div BlockBytes;
    Frames:=0;
    Remaining:=DataSize;
    for BlockIndex:=0 to Blocks-1 do begin
     if Remaining>=(4*Channels) then begin
      Groups:=(Min(Remaining,BlockBytes)-(4*Channels)) div (4*Channels);
      inc(Frames,1+(Groups*8));
     end;
     dec(Remaining,BlockBytes);
    end;
    if (FactFrames>=0) and (FactFrames<Frames) then begin
     Frames:=FactFrames;
    end;
    if Frames>(high(TPasLLMSizeInt) div (Channels*SizeOf(TPasLLMFloat))) then begin
     exit;
    end;
    aAudio.Frames:=Frames;
    SetLength(aAudio.Samples,Frames*Channels);
    Output:=@aAudio.Samples[0];
    Predictors:=nil;
    StepIndices:=nil;
    SetLength(Predictors,Channels);
    SetLength(StepIndices,Channels);
    FrameIndex:=0;
    BlockStart:=0;
    while (FrameIndex<Frames) and ((BlockStart+(4*Channels))<=DataSize) do begin
     Groups:=(Min(DataSize-BlockStart,BlockBytes)-(4*Channels)) div (4*Channels);
     for ChannelIndex:=0 to Channels-1 do begin
      Predictors[ChannelIndex]:=TPasLLMInt16(PasLLMAudioRead16LE(@Samples^[BlockStart+(ChannelIndex*4)]));
      StepIndices[ChannelIndex]:=Min(TPasLLMInt32(Samples^[BlockStart+(ChannelIndex*4)+2]),88);
      Output^[(ChannelIndex*Frames)+FrameIndex]:=Predictors[ChannelIndex]*(1.0/32768.0);
     end;
     inc(FrameIndex);
     for GroupIndex:=0 to Groups-1 do begin
      for ChannelIndex:=0 to Channels-1 do begin
       Chunk:=@Samples^[(BlockStart+(4*Channels))+(((GroupIndex*Channels)+ChannelIndex)*4)];
       for ByteIndex:=0 to 3 do begin
        for Nibble:=0 to 1 do begin
         Code:=(Chunk^[ByteIndex] shr (Nibble*4)) and $f;
         PasLLMAudioIMADecodeNibble(Code,Predictors[ChannelIndex],StepIndices[ChannelIndex]);
         FrameInBlock:=FrameIndex+((ByteIndex*2)+Nibble);
         if FrameInBlock<Frames then begin
          Output^[(ChannelIndex*Frames)+FrameInBlock]:=Predictors[ChannelIndex]*(1.0/32768.0);
         end;
        end;
       end;
      end;
      inc(FrameIndex,8);
     end;
     inc(BlockStart,BlockBytes);
    end;
   end;

   else begin
    exit;
   end;

  end;

  result:=true;

 except
  aAudio.Samples:=nil;
  aAudio.Frames:=0;
  result:=false;
 end;

end;

function PasLLMEncodeWAV(const aAudio:TPasLLMAudioSamples;const aFormat:TPasLLMAudioSampleFormat;const aTags:TPasLLMAudioTags;
                         const aMetadata:PPasLLMAudioMetadata;out aData:TPasLLMUInt8DynamicArray):boolean;
var Info,Chunks:TPasLLMUInt8DynamicArray;
    Bits,BytesPerSample,FrameBytes,Channels,ChannelIndex,HeaderSize,At:TPasLLMInt32;
    Float,Extensible,Large:boolean;
    DataBytes,FileBytes,Offset:TPasLLMInt64;
    FrameIndex:TPasLLMSizeInt;
    Mask:TPasLLMUInt32;
    Value:TPasLLMInt32;
    Sample:TPasLLMFloat;
    SampleDouble:TPasLLMDouble;
    Float32Bits:TPasLLMUInt32;
    Float64Bits:TPasLLMUInt64;
    Target:PPasLLMUInt8Array;

 procedure PutID(const aID:TPasLLMAudioWAVFourCC);
 begin
  Move(aID[0],aData[At],4);
  inc(At,4);
 end;

 procedure Put16(const aValue:TPasLLMUInt32);
 begin
  PasLLMAudioWrite16LE(@aData[At],TPasLLMUInt16(aValue and $ffff));
  inc(At,2);
 end;

 procedure Put32(const aValue:TPasLLMUInt32);
 begin
  PasLLMAudioWrite32LE(@aData[At],aValue);
  inc(At,4);
 end;

 procedure Put64(const aValue:TPasLLMUInt64);
 begin
  PasLLMAudioWrite64LE(@aData[At],aValue);
  inc(At,8);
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
 FrameBytes:=BytesPerSample*Channels;
 Extensible:=(Channels>2) or ((not Float) and (Bits>16));

 // The tags before the samples, the metadata behind them
 Info:=PasLLMAudioMetadataWAVInfo(aTags);
 if assigned(aMetadata) then begin
  Chunks:=PasLLMAudioMetadataWAVChunks(aMetadata^,aAudio.SampleRate);
 end else begin
  Chunks:=nil;
 end;

 // The head: RIFF or RF64, ds64 or the JUNK that reserves its room, fmt, fact for floats, the tags, data
 HeaderSize:=12+(8+28);
 if Extensible then begin
  inc(HeaderSize,8+40);
 end else if Float then begin
  inc(HeaderSize,8+18);
 end else begin
  inc(HeaderSize,8+16);
 end;
 if Float then begin
  inc(HeaderSize,8+4);
 end;
 inc(HeaderSize,length(Info)+8);
 DataBytes:=TPasLLMInt64(aAudio.Frames)*FrameBytes;
 FileBytes:=((HeaderSize+DataBytes)+(DataBytes and 1))+length(Chunks);
 Large:=(FileBytes-8)>TPasLLMInt64($ffffffff);
 {$if sizeof(pointer)<8}
 if FileBytes>high(TPasLLMSizeInt) then begin
  exit;
 end;
 {$ifend}
 SetLength(aData,FileBytes);
 At:=0;
 if Large then begin
  PutID('RF64');
  Put32(TPasLLMUInt32($ffffffff));
  PutID('WAVE');
  PutID('ds64');
  Put32(28);
  Put64(TPasLLMUInt64(FileBytes-8));
  Put64(TPasLLMUInt64(DataBytes));
  Put64(TPasLLMUInt64(aAudio.Frames));
  Put32(0);
 end else begin
  PutID('RIFF');
  Put32(TPasLLMUInt32(FileBytes-8));
  PutID('WAVE');
  PutID('JUNK');
  Put32(28);
  FillChar(aData[At],28,#0);
  inc(At,28);
 end;

 // The format: floats (3, with a count of extra bytes of zero) or integers (1), or extensible with the size of the
 // container, the valid bits, the speakers of the usual layouts and the kind as its subformat
 PutID('fmt ');
 if Extensible then begin
  Put32(40);
  Put16(WAVFormatExtensible);
 end else if Float then begin
  Put32(18);
  Put16(WAVFormatFloat);
 end else begin
  Put32(16);
  Put16(WAVFormatPCM);
 end;
 Put16(Channels);
 Put32(aAudio.SampleRate);
 Put32(TPasLLMUInt32(TPasLLMInt64(aAudio.SampleRate)*FrameBytes));
 Put16(FrameBytes);
 Put16(Bits);
 if Float and (not Extensible) then begin
  Put16(0);
 end;
 if Extensible then begin
  Put16(22);
  Put16(Bits);
  case Channels of
   1:begin
    Mask:=$4;
   end;
   2:begin
    Mask:=$3;
   end;
   3:begin
    Mask:=$7;
   end;
   4:begin
    Mask:=$33;
   end;
   5:begin
    Mask:=$37;
   end;
   6:begin
    Mask:=$3f;
   end;
   7:begin
    Mask:=$13f;
   end;
   8:begin
    Mask:=$63f;
   end;
   else begin
    Mask:=0;
   end;
  end;
  Put32(Mask);
  if Float then begin
   Move(WAVSubFormatFloat[0],aData[At],16);
  end else begin
   Move(WAVSubFormatPCM[0],aData[At],16);
  end;
  inc(At,16);
 end;

 // The count of frames, which a format of floats wants
 if Float then begin
  PutID('fact');
  Put32(4);
  Put32(TPasLLMUInt32(Min(aAudio.Frames,TPasLLMInt64($ffffffff))));
 end;

 // The tags, then the samples
 if length(Info)>0 then begin
  Move(Info[0],aData[At],length(Info));
  inc(At,length(Info));
 end;
 PutID('data');
 if Large then begin
  Put32(TPasLLMUInt32($ffffffff));
 end else begin
  Put32(TPasLLMUInt32(DataBytes));
 end;
 Target:=@aData[At];
 for FrameIndex:=0 to aAudio.Frames-1 do begin
  for ChannelIndex:=0 to Channels-1 do begin
   Offset:=((FrameIndex*Channels)+ChannelIndex)*BytesPerSample;
   Sample:=aAudio.Samples[(ChannelIndex*aAudio.Frames)+FrameIndex];
   case aFormat of
    TPasLLMAudioSampleFormat.PCM8:begin
     Target^[Offset]:=TPasLLMUInt8(PasLLMAudioQuantize(Sample,8)+128);
    end;
    TPasLLMAudioSampleFormat.PCM16:begin
     PasLLMAudioWrite16LE(@Target^[Offset],TPasLLMUInt16(TPasLLMInt16(PasLLMAudioQuantize(Sample,16))));
    end;
    TPasLLMAudioSampleFormat.PCM24:begin
     Value:=PasLLMAudioQuantize(Sample,24);
     Target^[Offset]:=TPasLLMUInt8(Value and $ff);
     Target^[Offset+1]:=TPasLLMUInt8((Value shr 8) and $ff);
     Target^[Offset+2]:=TPasLLMUInt8((Value shr 16) and $ff);
    end;
    TPasLLMAudioSampleFormat.PCM32:begin
     PasLLMAudioWrite32LE(@Target^[Offset],TPasLLMUInt32(PasLLMAudioQuantize(Sample,32)));
    end;
    TPasLLMAudioSampleFormat.Float32:begin
     Move(Sample,Float32Bits,SizeOf(TPasLLMUInt32));
     PasLLMAudioWrite32LE(@Target^[Offset],Float32Bits);
    end;
    TPasLLMAudioSampleFormat.Float64:begin
     SampleDouble:=Sample;
     Move(SampleDouble,Float64Bits,SizeOf(TPasLLMUInt64));
     PasLLMAudioWrite64LE(@Target^[Offset],Float64Bits);
    end;
    else begin
    end;
   end;
  end;
 end;

 // The pad of the samples and the metadata
 Offset:=At+DataBytes;
 if (DataBytes and 1)<>0 then begin
  aData[Offset]:=0;
  inc(Offset);
 end;
 if length(Chunks)>0 then begin
  Move(Chunks[0],aData[Offset],length(Chunks));
 end;
 result:=true;

end;

end.
